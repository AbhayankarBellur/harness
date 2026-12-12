"""Deterministic and optional model-assisted memory extraction for P6."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from db import MemoryCategory, MemoryScope
from gateway import (
    BudgetExceededError,
    GatewayError,
    ModelGateway,
    classify_provider_exception,
    redact_gateway_secrets,
)
from gateway.routing import _extract_json_object

from .repository import normalize_canonical_key
from .types import (
    CATEGORY_MIN_CONFIDENCE,
    MemoryCandidate,
    ModelExtractionResponseSchema,
    SignalClassification,
)

_MODEL_EXTRACTOR_PROMPT = """You extract durable persistent memories from a completed assistant turn.
Only extract durable knowledge explicitly stated or confirmed by the USER (durable facts, user preferences, explicitly confirmed decisions, ongoing project goals, verified technical constraints, workflow state).
NEVER store:
- assistant suggestions, proposals, or speculative recommendations unless explicitly confirmed by the user;
- one-off arithmetic queries, greetings, or ephemeral chatter.

Return ONLY valid JSON matching:
{
  "memories": [
    {
      "category": "durable_fact" | "user_preference" | "decision" | "goal_project" | "technical_knowledge" | "workflow_state",
      "signal_type": "user_assertion" | "user_confirmed_decision",
      "canonical_key": "short_normalized_slot_key",
      "content": "concise factual standalone statement",
      "confidence": 0.85,
      "workspace_scoped": false
    }
  ]
}"""

_SPLIT_SENTENCES_RE = re.compile(r"(?<=[.!;\n])\s+")
_QUESTION_PREFIX_RE = re.compile(
    r"^(?:what|why|how|when|where|who|which|can|could|would|should|is|are|do|does|did|calculate|compute|list|show|tell)\b",
    re.IGNORECASE,
)
_ASSISTANT_SUGGESTION_RE = re.compile(
    r"\b(?:i suggest|you could|you might want|maybe consider|optionally|as a suggestion|i recommend trying)\b",
    re.IGNORECASE,
)

# Deterministic pattern table: (regex, category, signal_type, default_confidence, key_prefix, ttl_days)
_EXPLICIT_WORKSPACE_PREFIX_RE = re.compile(
    r"^workspace\s+(?:rule|fact|preference|convention|note)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_EXPLICIT_REMEMBER_RE = re.compile(
    r"^(?:please\s+)?(?:remember(?:\s+that)?|for\s+future\s+reference[,:\s]+|note(?:\s+that)?[,:\s]+)\s*(.+)$",
    re.IGNORECASE,
)
_PREFERENCE_RE = re.compile(
    r"^(?:i\s+prefer|my\s+preference\s+is(?:\s+to)?|always\s+|never\s+|keep\s+responses?\s+|default\s+(?:currency|unit|format|language)\s+is\s+)(.+)$",
    re.IGNORECASE,
)
_USER_CONFIRMED_DECISION_RE = re.compile(
    r"^(?:(?:yes|agreed|confirmed|approved)[,:\s]+)?(?:we\s+decided\s+to|we\s+switched|switch|set|confirmed\s+decision\s*:|approved\s*:|let'?s\s+(?:go\s+with|use|standardize\s+on))\s+(.+)$",
    re.IGNORECASE,
)
_SWITCH_FROM_TO_RE = re.compile(
    r"(?:switch(?:ed)?|chang(?:e|ed)|updat(?:e|ed))\s+([A-Za-z0-9_.\- ]{2,50}?)\s+(?:from\s+.+?\s+)?to\s+(.+)$",
    re.IGNORECASE,
)
_UNIT_PRICE_RE = re.compile(
    r"(?:standard\s+)?(?:unit\s+price\s+(?:of|for)\s+([A-Za-z0-9_.\- ]{2,50})|([A-Za-z0-9_.\-]{2,40})\s+unit\s+price)\s+(?:is|=)\s+([0-9]+(?:\.[0-9]+)?(?:\s*[A-Za-z$]+)?)",
    re.IGNORECASE,
)
_KEY_VALUE_FACT_RE = re.compile(
    r"^(?:standard|default|primary|deployment|base|max|target)\s+([A-Za-z0-9_.\- ]{2,50}?)\s+(?:is|uses|=)\s+(.+)$",
    re.IGNORECASE,
)
_TECH_KNOWLEDGE_RE = re.compile(
    r"^(?:tech(?:nical)?\s+note\s*:\s*|vllm\b.+|(?:sqlite|postgres(?:ql)?|alembic|fastapi|langgraph)\b.+(?:requires|uses|enforces|supports|needs).+)$",
    re.IGNORECASE,
)
_GOAL_RE = re.compile(
    r"^(?:our\s+goal\s+is|project\s+goal\s*:|milestone\s+target\s*:)\s*(.+)$",
    re.IGNORECASE,
)
_WORKFLOW_RE = re.compile(
    r"^(?:workflow\s+state\s*:|currently\s+blocked\s+on|next\s+step\s+is)\s*(.+)$",
    re.IGNORECASE,
)
_USER_ACCEPTS_PROPOSAL_RE = re.compile(
    r"^(?:yes|ok|okay|agreed|approved|confirmed|sounds\s+good)(?:[,.\s!]+(?:yes|ok|okay|agreed|approved|confirmed|sounds\s+good))*[,.\s!]*(?:go\s+ahead|use\s+that|let'?s\s+use\s+that|let'?s\s+go\s+with\s+(?:that|your\s+suggestion)|accept(?:ed)?|apply\s+that|do\s+that)?[!.]*$",
    re.IGNORECASE,
)
_PROPOSAL_BODY_RE = re.compile(
    r"(?:i\s+suggest|you\s+could|i\s+recommend|we\s+should|proposed\s*:\s*)(.+)",
    re.IGNORECASE,
)
_SAVE_TOOL_RESULT_RE = re.compile(
    r"\b(?:remember|save|store|record|keep)\b.+\b(?:total|result|calculation|output|cost|value)\b",
    re.IGNORECASE,
)


def is_assistant_suggestion(text: str) -> bool:
    """Return True when text looks like an unconfirmed assistant suggestion."""
    return bool(_ASSISTANT_SUGGESTION_RE.search(text.strip()))


def _slug_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned[:48] or "item"


def _infer_preference_key(sentence: str) -> str:
    lowered = sentence.lower()
    if any(tok in lowered for tok in ("currency", "usd", "inr", "eur")):
        return "preference:currency"
    if any(tok in lowered for tok in ("round", "decimal", "precision")):
        return "preference:numeric_formatting"
    if any(tok in lowered for tok in ("concise", "brief", "short", "verbose", "bullet", "format")):
        return "preference:response_style"
    if "tax" in lowered:
        return "preference:tax_display"
    return f"preference:{_slug_key(sentence[:40])}"


class DeterministicMemoryExtractor:
    """Zero-LLM rule-based extractor isolating durable user assertions from noise."""

    def _extract_accepted_proposal(
        self,
        *,
        user_content: str,
        prior_assistant_content: str,
    ) -> MemoryCandidate | None:
        clean_user = user_content.strip()
        if not prior_assistant_content or not _USER_ACCEPTS_PROPOSAL_RE.match(clean_user):
            return None
        match = _PROPOSAL_BODY_RE.search(prior_assistant_content.strip())
        if not match:
            return None
        raw_proposal = redact_gateway_secrets(match.group(1).strip().split("\n")[0].rstrip("."))
        if len(raw_proposal) < 6:
            return None
        return MemoryCandidate(
            category=MemoryCategory.DECISION,
            content=f"Accepted proposal: {raw_proposal}.",
            canonical_key=f"decision:{_slug_key(raw_proposal[:40])}",
            confidence=0.85,
            signal_type=SignalClassification.USER_CONFIRMED_DECISION,
            metadata={"accepted_from_assistant_proposal": True},
        )

    def _extract_tool_verified(
        self,
        *,
        user_content: str,
        tool_results: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    ) -> list[MemoryCandidate]:
        if not tool_results or not _SAVE_TOOL_RESULT_RE.search(user_content):
            return []
        out: list[MemoryCandidate] = []
        for entry in tool_results:
            tool_name = str(entry.get("name") or "tool").strip()
            raw_result = redact_gateway_secrets(str(entry.get("content") or "").strip())
            if not raw_result:
                continue
            text_body = f"Tool {tool_name} verified result for '{redact_gateway_secrets(user_content.strip())}': {raw_result}."
            out.append(
                MemoryCandidate(
                    category=MemoryCategory.DURABLE_FACT,
                    content=text_body,
                    canonical_key=f"tool_fact:{_slug_key(tool_name)}:{_slug_key(user_content[:30])}",
                    confidence=0.90,
                    signal_type=SignalClassification.TOOL_VERIFIED_FACT,
                    metadata={"tool_name": tool_name},
                )
            )
        return out

    def extract(
        self,
        *,
        user_content: str,
        assistant_content: str = "",
        prior_assistant_content: str = "",
        tool_results: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    ) -> list[MemoryCandidate]:
        """Extract durable candidates strictly from explicit user assertions/decisions or accepted proposals."""
        # Deliberately never persist unconfirmed assistant_content suggestions automatically.
        _ = assistant_content
        candidates: list[MemoryCandidate] = []
        seen_keys: set[str] = set()

        accepted = self._extract_accepted_proposal(
            user_content=user_content,
            prior_assistant_content=prior_assistant_content,
        )
        if accepted is not None:
            seen_keys.add(accepted.canonical_key)
            candidates.append(accepted)

        for tool_cand in self._extract_tool_verified(
            user_content=user_content,
            tool_results=tool_results,
        ):
            if tool_cand.canonical_key not in seen_keys:
                seen_keys.add(tool_cand.canonical_key)
                candidates.append(tool_cand)

        for raw_segment in _SPLIT_SENTENCES_RE.split(user_content.strip()):
            sentence = redact_gateway_secrets(raw_segment.strip().rstrip("."))
            if len(sentence) < 8:
                continue

            explicit_scope: MemoryScope | None = None
            ws_match = _EXPLICIT_WORKSPACE_PREFIX_RE.match(sentence)
            if ws_match:
                explicit_scope = MemoryScope.WORKSPACE
                sentence = ws_match.group(1).strip().rstrip(".")
                if len(sentence) < 6:
                    continue

            if sentence.endswith("?") or (
                _QUESTION_PREFIX_RE.match(sentence)
                and not _USER_CONFIRMED_DECISION_RE.match(sentence)
                and not _PREFERENCE_RE.match(sentence)
            ):
                continue

            cand = self._classify_sentence(sentence, explicit_scope=explicit_scope)
            if cand is None:
                continue
            min_conf = CATEGORY_MIN_CONFIDENCE[cand.category]
            if cand.confidence < min_conf:
                continue
            if cand.canonical_key in seen_keys:
                continue
            seen_keys.add(cand.canonical_key)
            candidates.append(cand)

        return candidates

    def _classify_sentence(
        self,
        sentence: str,
        *,
        explicit_scope: MemoryScope | None,
    ) -> MemoryCandidate | None:
        # 1. Explicit "Remember that ..." / "For future reference, ..."
        rem_match = _EXPLICIT_REMEMBER_RE.match(sentence)
        body = rem_match.group(1).strip() if rem_match else sentence

        # Check specific unit-price fact pattern first for clean canonical_key slot matching
        price_match = _UNIT_PRICE_RE.search(body)
        if price_match:
            item = (price_match.group(1) or price_match.group(2) or "").strip()
            return MemoryCandidate(
                category=MemoryCategory.DURABLE_FACT,
                content=f"{body}.",
                canonical_key=f"fact:unit_price:{_slug_key(item)}",
                confidence=0.90 if rem_match else 0.85,
                signal_type=SignalClassification.USER_ASSERTION,
                scope=explicit_scope,
            )

        # 2. Decisions / updates ("We decided to...", "Switch X from A to B", "Approved: ...")
        switch_match = _SWITCH_FROM_TO_RE.search(body)
        if _USER_CONFIRMED_DECISION_RE.match(body) or switch_match:
            if switch_match:
                subject = _slug_key(switch_match.group(1))
                key = f"decision:{subject}"
            else:
                key = f"decision:{_slug_key(body[:40])}"
            return MemoryCandidate(
                category=MemoryCategory.DECISION,
                content=f"{body}.",
                canonical_key=key,
                confidence=0.85,
                signal_type=SignalClassification.USER_CONFIRMED_DECISION,
                scope=explicit_scope,
            )

        # 3. User preferences ("I prefer...", "Always...", "Default currency is...")
        if _PREFERENCE_RE.match(body):
            return MemoryCandidate(
                category=MemoryCategory.USER_PREFERENCE,
                content=f"{body}.",
                canonical_key=_infer_preference_key(body),
                confidence=0.88 if rem_match else 0.85,
                signal_type=SignalClassification.USER_ASSERTION,
                scope=explicit_scope,
            )

        # 4. Technical knowledge
        if _TECH_KNOWLEDGE_RE.match(body):
            return MemoryCandidate(
                category=MemoryCategory.TECHNICAL_KNOWLEDGE,
                content=f"{body}.",
                canonical_key=f"tech:{_slug_key(body[:36])}",
                confidence=0.82,
                signal_type=SignalClassification.USER_ASSERTION,
                scope=explicit_scope,
            )

        # 5. Structured key-value durable fact ("Deployment target uses...", "Standard ... is ...")
        kv_match = _KEY_VALUE_FACT_RE.match(body)
        if kv_match:
            subj = _slug_key(kv_match.group(1))
            return MemoryCandidate(
                category=MemoryCategory.DURABLE_FACT,
                content=f"{body}.",
                canonical_key=f"fact:{subj}",
                confidence=0.85,
                signal_type=SignalClassification.USER_ASSERTION,
                scope=explicit_scope,
            )

        # 6. Goals & Workflow state
        if _GOAL_RE.match(body):
            return MemoryCandidate(
                category=MemoryCategory.GOAL_PROJECT,
                content=f"{body}.",
                canonical_key=f"goal:{_slug_key(body[:40])}",
                confidence=0.80,
                signal_type=SignalClassification.USER_ASSERTION,
                scope=explicit_scope,
                ttl_days=90,
            )

        if _WORKFLOW_RE.match(body):
            return MemoryCandidate(
                category=MemoryCategory.WORKFLOW_STATE,
                content=f"{body}.",
                canonical_key=f"workflow:{_slug_key(body[:40])}",
                confidence=0.75,
                signal_type=SignalClassification.USER_ASSERTION,
                scope=explicit_scope,
                ttl_days=14,
            )

        # 7. Catch-all when user explicitly started with "Remember that..." or "Workspace rule:..."
        if rem_match or explicit_scope == MemoryScope.WORKSPACE:
            return MemoryCandidate(
                category=MemoryCategory.DURABLE_FACT,
                content=f"{body}.",
                canonical_key=normalize_canonical_key("", category="durable_fact", content=body),
                confidence=0.85,
                signal_type=SignalClassification.USER_ASSERTION,
                scope=explicit_scope,
            )

        return None


class ModelAssistedMemoryExtractor:
    """Optional structured-JSON extractor running behind explicit gateway budget & timeout."""

    def __init__(
        self,
        *,
        gateway: ModelGateway | None = None,
        model: BaseChatModel | None = None,
        model_key: str | None = "local-vllm/qwen2.5-1.5b-awq",
        timeout_seconds: float = 10.0,
    ) -> None:
        self.gateway = gateway
        self.model = model
        self.model_key = model_key
        self.timeout_seconds = timeout_seconds

    def _invoke_raw(self, prompt_text: str) -> str:
        if self.model is not None:
            response = self.model.invoke(
                [
                    SystemMessage(content=_MODEL_EXTRACTOR_PROMPT),
                    HumanMessage(content=prompt_text),
                ]
            )
            return str(getattr(response, "content", ""))

        if self.gateway is not None:
            combined_prompt = (
                f"{_MODEL_EXTRACTOR_PROMPT}\n\nAnalyze this completed interaction:\n{prompt_text}"
            )
            raw_msg, _ = self.gateway.invoke_direct(
                combined_prompt,
                model_key=self.model_key,
                timeout=self.timeout_seconds,
            )
            return str(getattr(raw_msg, "content", ""))

        raise RuntimeError("ModelAssistedMemoryExtractor requires a gateway or chat model.")

    def extract(
        self,
        *,
        user_content: str,
        assistant_content: str = "",
    ) -> list[MemoryCandidate]:
        prompt_body = (
            f"USER MESSAGE:\n{redact_gateway_secrets(user_content.strip())}\n\n"
            f"ASSISTANT MESSAGE (do NOT treat unconfirmed assistant suggestions as confirmed facts):\n"
            f"{redact_gateway_secrets(assistant_content.strip()[:1200])}"
        )
        raw_text = self._invoke_raw(prompt_body)
        candidate_json = _extract_json_object(raw_text)
        try:
            parsed = ModelExtractionResponseSchema.model_validate(json.loads(candidate_json))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Model memory extractor returned invalid JSON/schema: {exc}") from exc

        results: list[MemoryCandidate] = []
        for item in parsed.memories:
            if item.signal_type in ("assistant_suggestion", "assistant_conclusion"):
                continue
            cat = MemoryCategory(item.category)
            if float(item.confidence) < CATEGORY_MIN_CONFIDENCE[cat]:
                continue
            cleaned = redact_gateway_secrets(item.content.strip())
            if not cleaned or is_assistant_suggestion(cleaned):
                continue
            # Never assign global scope automatically from model output
            scope = MemoryScope.WORKSPACE if item.workspace_scoped else None
            results.append(
                MemoryCandidate(
                    category=cat,
                    content=cleaned,
                    canonical_key=normalize_canonical_key(
                        item.canonical_key, category=cat.value, content=cleaned
                    ),
                    confidence=float(item.confidence),
                    signal_type=SignalClassification(item.signal_type),
                    scope=scope,
                )
            )
        return results


def safe_classify_extraction_error(exc: BaseException) -> tuple[str, str]:
    """Normalize extractor exceptions without leaking secrets."""
    if isinstance(exc, BudgetExceededError):
        return exc.category.value, redact_gateway_secrets(str(exc))
    if isinstance(exc, GatewayError):
        return exc.category.value, redact_gateway_secrets(str(exc))
    if isinstance(exc, TimeoutError):
        return "timeout", f"Memory extraction timed out: {exc}"
    if isinstance(exc, ValueError):
        return "validation", redact_gateway_secrets(str(exc))
    classified = classify_provider_exception(exc)
    return classified.category.value, redact_gateway_secrets(str(classified))
