"""Deterministic, semantic, and hybrid routing strategies for Model Gateway."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from .errors import (
    BudgetExceededError,
    ClassificationError,
    RoutingError,
    classify_provider_exception,
)
from .registry import HealthStatus, ModelRegistry, ModelSpec, ToolCallingStatus


class RoutingStrategy(str, Enum):
    """Supported Model Gateway routing modes."""

    DETERMINISTIC = "deterministic"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


@dataclass(frozen=True)
class TaskRequirements:
    """Explicit hard constraints and task preferences used during routing."""

    task_category: str | None = None
    required_capabilities: frozenset[str] = frozenset()
    requires_tools: bool = False
    require_verified_tools: bool = False
    estimated_input_tokens: int = 0
    min_context_window: int = 0
    max_latency_ms: float | None = None
    max_cost_per_1m_usd: float | None = None
    allowed_providers: frozenset[str] | None = None
    preferred_provider: str | None = None
    prefer_local: bool = False

    @property
    def effective_min_context(self) -> int:
        return max(self.min_context_window, self.estimated_input_tokens, 0)


class SemanticClassification(BaseModel):
    """Structured routing recommendation returned by the semantic classifier."""

    task_category: Literal[
        "calculation",
        "coding",
        "reasoning",
        "general_qa",
        "summarization",
        "tool_workflow",
    ]
    complexity: Literal["low", "medium", "high"]
    reasoning_required: bool
    tools_required: bool
    estimated_context_tokens: int = Field(ge=0)
    preferred_capability: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


@dataclass(frozen=True)
class RoutingDecision:
    """Explainable output produced by a routing strategy."""

    strategy: RoutingStrategy
    selected_model: ModelSpec
    rationale: list[str]
    rejected_models: dict[str, list[str]] = field(default_factory=dict)
    semantic_classification: SemanticClassification | None = None
    fallback_used: bool = False
    score_breakdown: dict[str, float] = field(default_factory=dict)


def evaluate_eligibility(
    spec: ModelSpec,
    requirements: TaskRequirements,
) -> list[str]:
    """Return a list of hard-constraint rejection reasons (empty if eligible)."""
    reasons: list[str] = []

    if not spec.available:
        reasons.append("model marked unavailable")
    if spec.health_status == HealthStatus.UNHEALTHY:
        reasons.append(f"health_status={spec.health_status.value}")

    if (
        requirements.allowed_providers is not None
        and spec.provider not in requirements.allowed_providers
    ):
        reasons.append(
            f"provider={spec.provider!r} not in allowed_providers={sorted(requirements.allowed_providers)}"
        )

    if requirements.requires_tools:
        if not spec.supports_tools or spec.tool_calling_status == ToolCallingStatus.UNSUPPORTED:
            reasons.append("tool calling required but unsupported")
        elif (
            requirements.require_verified_tools
            and spec.tool_calling_status != ToolCallingStatus.VERIFIED
        ):
            reasons.append(
                f"verified tool calling required (status={spec.tool_calling_status.value})"
            )

    missing_caps = requirements.required_capabilities - spec.capabilities
    if missing_caps:
        reasons.append(f"missing required capabilities: {sorted(missing_caps)}")

    needed_ctx = requirements.effective_min_context
    if spec.context_window < needed_ctx:
        reasons.append(
            f"context_window={spec.context_window} < required={needed_ctx}"
        )

    if (
        requirements.max_latency_ms is not None
        and spec.estimated_latency_ms is not None
        and spec.estimated_latency_ms > requirements.max_latency_ms
    ):
        reasons.append(
            f"estimated_latency_ms={spec.estimated_latency_ms} > budget={requirements.max_latency_ms}"
        )

    if requirements.max_cost_per_1m_usd is not None:
        max_price = spec.pricing.max_per_1m_usd
        if max_price is None:
            reasons.append("pricing unknown under strict cost constraint")
        elif max_price > requirements.max_cost_per_1m_usd:
            reasons.append(
                f"max_per_1m_usd={max_price} > budget={requirements.max_cost_per_1m_usd}"
            )

    return reasons


def _score_deterministic(
    spec: ModelSpec,
    requirements: TaskRequirements,
) -> tuple[float, list[str]]:
    score = 0.0
    notes: list[str] = []

    if spec.health_status == HealthStatus.HEALTHY:
        score += 20.0
        notes.append("+20 healthy")
    elif spec.health_status == HealthStatus.DEGRADED:
        score += 5.0
        notes.append("+5 degraded")

    if requirements.preferred_provider and spec.provider == requirements.preferred_provider:
        score += 25.0
        notes.append(f"+25 preferred_provider={spec.provider}")

    if requirements.prefer_local and spec.provider == "local_vllm":
        score += 20.0
        notes.append("+20 prefer_local")

    if requirements.task_category and requirements.task_category in spec.capabilities:
        score += 15.0
        notes.append(f"+15 task_category_match={requirements.task_category}")

    if requirements.requires_tools and spec.tool_calling_status == ToolCallingStatus.VERIFIED:
        score += 15.0
        notes.append("+15 verified_tool_calling")

    max_price = spec.pricing.max_per_1m_usd
    if max_price is not None:
        if max_price == 0.0:
            score += 10.0
            notes.append("+10 zero_cost")
        else:
            penalty = min(max_price, 10.0)
            score -= penalty
            notes.append(f"-{penalty:.2f} token_cost")

    if spec.estimated_latency_ms is not None:
        latency_bonus = max(0.0, 10.0 - (spec.estimated_latency_ms / 1000.0))
        score += latency_bonus
        notes.append(f"+{latency_bonus:.2f} latency_score")

    return round(score, 4), notes


class DeterministicRouter:
    """Rule-based router enforcing measurable constraints and reproducible scoring."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def route(
        self,
        requirements: TaskRequirements | None = None,
        *,
        extra_scores: dict[str, tuple[float, list[str]]] | None = None,
    ) -> RoutingDecision:
        reqs = requirements or TaskRequirements()
        eligible: list[tuple[ModelSpec, float, list[str]]] = []
        rejected: dict[str, list[str]] = {}

        for spec in self.registry.list_models():
            reasons = evaluate_eligibility(spec, reqs)
            if reasons:
                rejected[spec.model_key] = reasons
                continue

            base_score, notes = _score_deterministic(spec, reqs)
            if extra_scores and spec.model_key in extra_scores:
                bonus, extra_notes = extra_scores[spec.model_key]
                base_score = round(base_score + bonus, 4)
                notes.extend(extra_notes)
            eligible.append((spec, base_score, notes))

        if not eligible:
            summary = "; ".join(
                f"{key}: [{', '.join(rs)}]" for key, rs in sorted(rejected.items())
            )
            raise RoutingError(
                f"No eligible model satisfies requirements ({summary}).",
                rejected_models=rejected,
            )

        eligible.sort(key=lambda item: (-item[1], item[0].model_key))
        winner, winner_score, winner_notes = eligible[0]
        score_breakdown = {spec.model_key: sc for spec, sc, _ in eligible}
        rationale = [
            f"Evaluated {len(self.registry.list_models())} models; "
            f"{len(eligible)} eligible, {len(rejected)} rejected.",
            f"Selected {winner.model_key} (score={winner_score}): {', '.join(winner_notes)}.",
        ]
        return RoutingDecision(
            strategy=RoutingStrategy.DETERMINISTIC,
            selected_model=winner,
            rationale=rationale,
            rejected_models=rejected,
            score_breakdown=score_breakdown,
        )


_CLASSIFIER_SYSTEM_PROMPT = """You are a routing classifier for an AI agent gateway.
Analyze the user's request and respond with ONLY a single valid JSON object (no markdown prose) matching this exact schema:
{
  "task_category": "calculation" | "coding" | "reasoning" | "general_qa" | "summarization" | "tool_workflow",
  "complexity": "low" | "medium" | "high",
  "reasoning_required": true | false,
  "tools_required": true | false,
  "estimated_context_tokens": <non-negative integer>,
  "preferred_capability": "<string capability name such as calculation, coding, reasoning, tool_calling, fast, general>",
  "confidence": <float between 0.0 and 1.0>,
  "rationale": "<concise 1-sentence reason>"
}"""


def _extract_json_object(raw: str) -> str:
    stripped = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    brace_match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if brace_match:
        return brace_match.group(0)
    return stripped


class SemanticClassifier:
    """Lightweight LLM-backed classifier producing validated ``SemanticClassification``."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        provider_name: str | None = None,
        model_id: str | None = None,
        budget: Any = None,
    ) -> None:
        self.model = model
        self.provider_name = provider_name
        self.model_id = model_id or getattr(model, "model_name", None) or getattr(
            model, "model", None
        )
        self.budget = budget

    def classify(self, task: str) -> SemanticClassification:
        if not task or not task.strip():
            raise ClassificationError("Task prompt must be non-empty for classification.")

        if self.budget is not None:
            self.budget.consume(
                purpose="semantic_classification",
                provider=self.provider_name,
                model_id=self.model_id,
            )

        try:
            response = self.model.invoke(
                [
                    SystemMessage(content=_CLASSIFIER_SYSTEM_PROMPT),
                    HumanMessage(content=task),
                ]
            )
        except BudgetExceededError:
            raise
        except Exception as exc:
            classified = classify_provider_exception(
                exc, provider=self.provider_name, model_id=self.model_id
            )
            raise ClassificationError(
                f"Semantic classifier request failed ({classified.category.value}): {classified}",
                provider=self.provider_name,
                model_id=self.model_id,
            ) from None

        raw_content = getattr(response, "content", "")
        if isinstance(raw_content, list):
            raw_text = "\n".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in raw_content
            )
        else:
            raw_text = str(raw_content)

        candidate_json = _extract_json_object(raw_text)
        try:
            parsed = json.loads(candidate_json)
            return SemanticClassification.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ClassificationError(
                f"Semantic classifier returned invalid schema/JSON: {exc}",
                raw_output=raw_text,
                provider=self.provider_name,
                model_id=self.model_id,
            ) from None


def _score_semantic_alignment(
    spec: ModelSpec,
    classification: SemanticClassification,
) -> tuple[float, list[str]]:
    score = 0.0
    notes: list[str] = []

    if classification.preferred_capability in spec.capabilities:
        bonus = round(25.0 * classification.confidence, 2)
        score += bonus
        notes.append(
            f"+{bonus} semantic_capability={classification.preferred_capability}"
        )

    if classification.task_category in spec.capabilities:
        score += 10.0
        notes.append(f"+10 semantic_category={classification.task_category}")

    if classification.reasoning_required and "reasoning" in spec.capabilities:
        score += 15.0
        notes.append("+15 semantic_reasoning")

    if classification.complexity == "high" and spec.context_window >= 32768:
        score += 10.0
        notes.append("+10 high_complexity_context")
    elif classification.complexity == "low" and "fast" in spec.capabilities:
        score += 10.0
        notes.append("+10 low_complexity_fast")

    if classification.tools_required and spec.supports_tools:
        score += 10.0
        notes.append("+10 semantic_tools_supported")

    return round(score, 4), notes


class SemanticRouter:
    """Advisory semantic router recommending a model from classifier output."""

    def __init__(
        self,
        registry: ModelRegistry,
        classifier: SemanticClassifier,
    ) -> None:
        self.registry = registry
        self.classifier = classifier

    def route(self, task: str) -> RoutingDecision:
        classification = self.classifier.classify(task)
        models = self.registry.list_models()
        if not models:
            raise RoutingError("Model registry contains no models.")

        scored: list[tuple[ModelSpec, float, list[str]]] = []
        for spec in models:
            s_score, notes = _score_semantic_alignment(spec, classification)
            scored.append((spec, s_score, notes))

        scored.sort(key=lambda item: (-item[1], item[0].model_key))
        winner, winner_score, winner_notes = scored[0]
        rationale = [
            f"Semantic classification: category={classification.task_category}, "
            f"complexity={classification.complexity}, reasoning={classification.reasoning_required}, "
            f"tools={classification.tools_required}, est_ctx={classification.estimated_context_tokens}, "
            f"preferred_capability={classification.preferred_capability!r}, "
            f"confidence={classification.confidence:.2f}.",
            f"Advisory recommendation: {winner.model_key} (semantic_score={winner_score}: "
            f"{', '.join(winner_notes) or 'baseline match'}).",
        ]
        return RoutingDecision(
            strategy=RoutingStrategy.SEMANTIC,
            selected_model=winner,
            rationale=rationale,
            semantic_classification=classification,
            score_breakdown={spec.model_key: sc for spec, sc, _ in scored},
        )


class HybridRouter:
    """Combines semantic recommendations with strict deterministic hard constraints."""

    def __init__(
        self,
        registry: ModelRegistry,
        classifier: SemanticClassifier,
        *,
        allow_deterministic_fallback: bool = False,
    ) -> None:
        self.registry = registry
        self.classifier = classifier
        self.allow_deterministic_fallback = allow_deterministic_fallback
        self._deterministic = DeterministicRouter(registry)

    def route(
        self,
        task: str,
        requirements: TaskRequirements | None = None,
    ) -> RoutingDecision:
        hard = requirements or TaskRequirements()
        classification: SemanticClassification | None = None
        fallback_used = False
        rationale: list[str] = []

        try:
            classification = self.classifier.classify(task)
            rationale.append(
                f"Semantic classification succeeded: category={classification.task_category}, "
                f"complexity={classification.complexity}, tools_required={classification.tools_required}, "
                f"est_ctx={classification.estimated_context_tokens}, "
                f"preferred_capability={classification.preferred_capability!r}, "
                f"confidence={classification.confidence:.2f}."
            )
        except ClassificationError as exc:
            if not self.allow_deterministic_fallback:
                raise
            fallback_used = True
            rationale.append(
                f"Semantic classifier failed ({exc}); using explicit deterministic fallback policy."
            )

        if classification is not None:
            effective = TaskRequirements(
                task_category=hard.task_category or classification.task_category,
                required_capabilities=hard.required_capabilities,
                requires_tools=hard.requires_tools or classification.tools_required,
                require_verified_tools=hard.require_verified_tools,
                estimated_input_tokens=max(
                    hard.estimated_input_tokens,
                    classification.estimated_context_tokens,
                ),
                min_context_window=hard.min_context_window,
                max_latency_ms=hard.max_latency_ms,
                max_cost_per_1m_usd=hard.max_cost_per_1m_usd,
                allowed_providers=hard.allowed_providers,
                preferred_provider=hard.preferred_provider,
                prefer_local=hard.prefer_local,
            )
            extra_scores = {
                spec.model_key: _score_semantic_alignment(spec, classification)
                for spec in self.registry.list_models()
            }
        else:
            effective = hard
            extra_scores = None

        det_decision = self._deterministic.route(effective, extra_scores=extra_scores)
        rationale.extend(det_decision.rationale)
        rationale.append(
            "Hard operational constraints (availability, health, tool support, "
            "context window, cost, latency) enforced prior to final selection."
        )

        return RoutingDecision(
            strategy=RoutingStrategy.HYBRID,
            selected_model=det_decision.selected_model,
            rationale=rationale,
            rejected_models=det_decision.rejected_models,
            semantic_classification=classification,
            fallback_used=fallback_used,
            score_breakdown=det_decision.score_breakdown,
        )
