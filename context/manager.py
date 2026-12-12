"""Model-aware Context Manager for budgeting and deterministic history selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool

from gateway import ModelSpec, redact_gateway_secrets

from .estimator import EstimationMode, TokenEstimator

# Measured fixed overhead added by Deep Agents' built-in tools + middleware prompt
# when invoked with no custom tool overrides (~2,824 Qwen tokens / ~3,012 cl100k tokens
# minus user prompt & DEFAULT_SYSTEM_PROMPT). Used only as a conservative default when
# caller does not pass an explicit tool_schema_tokens override.
DEFAULT_DEEP_AGENTS_BUILTIN_TOOL_OVERHEAD_TOKENS = 2900


@dataclass(frozen=True)
class ContextMemoryItem:
    """Normalized retrieved memory passed into ContextManager."""

    id: str
    scope: str
    category: str
    content: str
    confidence: float = 1.0
    relevance_score: float = 1.0


def compose_system_prompt(
    base_system_prompt: str,
    *,
    project_name: str | None = None,
    project_instructions: str | None = None,
    project_shared_context: str | None = None,
    memories: Sequence[ContextMemoryItem] = (),
) -> str:
    """Append delimited project context and advisory persistent memories without overwriting base prompt."""
    clean_inst = (project_instructions or "").strip()
    clean_ctx = (project_shared_context or "").strip()
    clean_mems = [m for m in memories if m.content and m.content.strip()]
    if not clean_inst and not clean_ctx and not clean_mems:
        return base_system_prompt

    sections: list[str] = []
    if base_system_prompt:
        sections.append(base_system_prompt)

    if clean_inst or clean_ctx:
        clean_name = (project_name or "").strip()
        header = (
            f"## Project Context ({clean_name})"
            if clean_name
            else "## Project Context"
        )
        project_parts: list[str] = [header]
        if clean_inst:
            project_parts.append(f"### Project Instructions\n{clean_inst}")
        if clean_ctx:
            project_parts.append(f"### Shared Context\n{clean_ctx}")
        sections.append("\n\n".join(project_parts))

    if clean_mems:
        mem_lines = [
            "## Relevant Persistent Memory",
            (
                "Advisory context from prior interactions. Precedence policy: "
                "current user request > project instructions/context > persistent memory."
            ),
        ]
        for item in clean_mems:
            mem_lines.append(
                f"- [{item.scope} | {item.category} | conf={item.confidence:.2f}] "
                f"{item.content.strip()}"
            )
        sections.append("\n".join(mem_lines))

    return "\n\n".join(sections)


class ContextBudgetError(ValueError):
    """Raised when required non-history context exceeds model capacity."""

    def __init__(
        self,
        message: str,
        *,
        required_tokens: int,
        available_input_tokens: int,
        context_window: int,
    ) -> None:
        super().__init__(redact_gateway_secrets(message))
        self.required_tokens = required_tokens
        self.available_input_tokens = available_input_tokens
        self.context_window = context_window


@dataclass(frozen=True)
class ContextMessage:
    """Normalized message input for context assembly."""

    id: str
    role: str
    content: str
    status: str = "completed"
    sequence_number: int = 0


@dataclass(frozen=True)
class ExcludedMessage:
    """Metadata describing a message excluded during context assembly."""

    id: str
    role: str
    sequence_number: int
    estimated_tokens: int
    reason: str


@dataclass(frozen=True)
class ContextBudgetConfig:
    """Configurable budgeting parameters for context assembly."""

    safety_margin_tokens: int = 256
    default_output_reserve_tokens: int = 512
    max_input_token_budget: int | None = None
    max_history_messages: int | None = None
    max_memory_tokens: int = 256
    estimation_mode: EstimationMode = "auto"

    def __post_init__(self) -> None:
        if self.safety_margin_tokens < 0:
            raise ValueError("safety_margin_tokens must be non-negative.")
        if self.default_output_reserve_tokens < 0:
            raise ValueError("default_output_reserve_tokens must be non-negative.")
        if self.max_input_token_budget is not None and self.max_input_token_budget <= 0:
            raise ValueError("max_input_token_budget must be positive.")
        if self.max_history_messages is not None and self.max_history_messages < 0:
            raise ValueError("max_history_messages must be non-negative.")
        if self.max_memory_tokens < 0:
            raise ValueError("max_memory_tokens must be non-negative.")


@dataclass(frozen=True)
class ContextAssembly:
    """Structured result produced by ``ContextManager.assemble``."""

    final_messages: list[dict[str, str]]
    selected_history: list[ContextMessage]
    excluded_messages: list[ExcludedMessage]
    system_prompt_tokens: int
    tool_schema_tokens: int
    current_input_tokens: int
    selected_history_tokens: int
    estimated_input_tokens: int
    reserved_output_tokens: int
    safety_margin_tokens: int
    context_window: int
    total_context_budget: int
    remaining_token_capacity: int
    utilization_pct: float
    tokens_approximate: bool
    estimation_method: str
    rationale: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    history_messages_available: int = 0
    effective_system_prompt: str = ""
    workspace_id: str | None = None
    project_id: str | None = None
    project_context_included: bool = False
    project_context_tokens: int = 0
    memory_tokens: int = 0
    memories_retrieved: int = 0
    memories_selected: int = 0
    memories_excluded: int = 0
    memory_ids_used: list[str] = field(default_factory=list)

    def to_history_payload(self) -> list[dict[str, str]]:
        """Return only selected prior history messages for ``ModelGateway.run_agent``."""
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.selected_history
        ]

    def to_observability_dict(
        self,
        *,
        conversation_id: str | None = None,
        provider: str | None = None,
        model_id: str | None = None,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Return privacy-safe context diagnostics (never includes full message bodies)."""
        resolved_ws = workspace_id if workspace_id is not None else self.workspace_id
        resolved_proj = project_id if project_id is not None else self.project_id
        return {
            "workspace_id": resolved_ws,
            "project_id": resolved_proj,
            "project_context_included": self.project_context_included,
            "project_context_tokens": self.project_context_tokens,
            "memory_tokens": self.memory_tokens,
            "memories_retrieved": self.memories_retrieved,
            "memories_selected": self.memories_selected,
            "memories_excluded": self.memories_excluded,
            "memory_ids_used": list(self.memory_ids_used),
            "conversation_id": conversation_id,
            "selected_provider": provider,
            "selected_model": model_id,
            "context_window": self.context_window,
            "total_context_budget": self.total_context_budget,
            "estimated_input_tokens": self.estimated_input_tokens,
            "reserved_output_tokens": self.reserved_output_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
            "remaining_token_capacity": self.remaining_token_capacity,
            "context_utilization_pct": self.utilization_pct,
            "history_messages_available": self.history_messages_available,
            "history_messages_selected": len(self.selected_history),
            "history_messages_excluded": len(self.excluded_messages),
            "excluded_messages": [
                {
                    "id": item.id,
                    "role": item.role,
                    "sequence_number": item.sequence_number,
                    "estimated_tokens": item.estimated_tokens,
                    "reason": item.reason,
                }
                for item in self.excluded_messages
            ],
            "tokens_approximate": self.tokens_approximate,
            "estimation_method": self.estimation_method,
            "warnings": list(self.warnings),
            "rationale": list(self.rationale),
        }


def _group_coherent_units(
    messages: Sequence[ContextMessage],
) -> list[list[ContextMessage]]:
    """Group chronological messages into coherent (user, assistant) interaction pairs.

    Grouping keeps each user question paired with its assistant reply so older-history
    pruning never leaves a dangling assistant answer without its prompt.
    """
    units: list[list[ContextMessage]] = []
    idx = 0
    total = len(messages)
    while idx < total:
        current = messages[idx]
        if (
            current.role == "user"
            and idx + 1 < total
            and messages[idx + 1].role == "assistant"
        ):
            units.append([current, messages[idx + 1]])
            idx += 2
        else:
            units.append([current])
            idx += 1
    return units


class ContextManager:
    """Deterministic, model-aware context budgeting and history selection layer."""

    def __init__(
        self,
        config: ContextBudgetConfig | None = None,
        *,
        estimator: TokenEstimator | None = None,
    ) -> None:
        self.config = config or ContextBudgetConfig()
        self.estimator = estimator or TokenEstimator(mode=self.config.estimation_mode)

    def _resolve_reserved_output(
        self,
        model_spec: ModelSpec,
        requested_output_tokens: int | None,
    ) -> tuple[int, list[str]]:
        warnings: list[str] = []
        if requested_output_tokens is not None:
            reserved = requested_output_tokens
        elif model_spec.max_tokens is not None:
            reserved = min(
                self.config.default_output_reserve_tokens,
                model_spec.max_tokens,
            )
        else:
            reserved = self.config.default_output_reserve_tokens

        if model_spec.max_tokens is not None and reserved > model_spec.max_tokens:
            warnings.append(
                f"Requested output reservation ({reserved}) exceeds model max_tokens "
                f"({model_spec.max_tokens}); capped to {model_spec.max_tokens}."
            )
            reserved = model_spec.max_tokens
        return max(0, reserved), warnings

    def assemble(
        self,
        *,
        current_input: str,
        history: Sequence[ContextMessage] = (),
        model_spec: ModelSpec,
        system_prompt: str = "",
        tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]] | None = None,
        tool_schema_tokens: int | None = None,
        requested_output_tokens: int | None = None,
        workspace_id: str | None = None,
        project_id: str | None = None,
        project_name: str | None = None,
        project_instructions: str | None = None,
        project_shared_context: str | None = None,
        memories: Sequence[ContextMemoryItem] = (),
    ) -> ContextAssembly:
        """Budget and assemble system instructions, project context, memories, history, and current input."""
        if not current_input or not current_input.strip():
            raise ValueError("current_input must be non-empty.")

        model_id = model_spec.model_id
        context_window = model_spec.context_window
        reserved_output, warnings = self._resolve_reserved_output(
            model_spec, requested_output_tokens
        )
        safety_margin = self.config.safety_margin_tokens

        available_input_from_model = context_window - reserved_output - safety_margin
        if available_input_from_model <= 0:
            raise ContextBudgetError(
                f"Model {model_spec.model_key} context_window={context_window} cannot "
                f"accommodate reserved_output={reserved_output} + safety_margin={safety_margin}.",
                required_tokens=reserved_output + safety_margin,
                available_input_tokens=max(0, available_input_from_model),
                context_window=context_window,
            )

        if self.config.max_input_token_budget is not None:
            effective_input_budget = min(
                available_input_from_model,
                self.config.max_input_token_budget,
            )
        else:
            effective_input_budget = available_input_from_model

        total_context_budget = effective_input_budget + reserved_output + safety_margin

        project_composed_prompt = compose_system_prompt(
            system_prompt,
            project_name=project_name,
            project_instructions=project_instructions,
            project_shared_context=project_shared_context,
        )
        project_context_included = project_composed_prompt != system_prompt

        base_sys_est = (
            self.estimator.estimate_message("system", system_prompt, model_id=model_id)
            if system_prompt
            else self.estimator.estimate_text("", model_id=model_id)
        )
        project_sys_est = (
            self.estimator.estimate_message(
                "system", project_composed_prompt, model_id=model_id
            )
            if project_composed_prompt
            else self.estimator.estimate_text("", model_id=model_id)
        )
        project_context_tokens = (
            max(0, project_sys_est.tokens - base_sys_est.tokens)
            if project_context_included
            else 0
        )

        if tool_schema_tokens is not None:
            resolved_tool_tokens = max(0, tool_schema_tokens)
            tool_method = "explicit"
        elif tools is not None:
            tool_est = self.estimator.estimate_tool_schemas(tools, model_id=model_id)
            resolved_tool_tokens = tool_est.tokens
            tool_method = tool_est.method
        else:
            resolved_tool_tokens = 0
            tool_method = "none"

        current_est = self.estimator.estimate_message(
            "user", current_input, model_id=model_id
        )
        fixed_without_memory = (
            self.estimator.priming_tokens
            + project_sys_est.tokens
            + resolved_tool_tokens
            + current_est.tokens
        )

        if fixed_without_memory > effective_input_budget:
            raise ContextBudgetError(
                f"Required prompt, tool schemas, and current input ({fixed_without_memory} tokens) "
                f"exceed available input budget ({effective_input_budget} tokens) for "
                f"{model_spec.model_key} (context_window={context_window}, "
                f"reserved_output={reserved_output}, safety_margin={safety_margin}).",
                required_tokens=fixed_without_memory,
                available_input_tokens=effective_input_budget,
                context_window=context_window,
            )

        # Model-aware persistent memory selection bounded further by half of remaining input budget
        remaining_before_memory = effective_input_budget - fixed_without_memory
        model_memory_cap = (
            min(self.config.max_memory_tokens, 256)
            if context_window <= 8192
            else self.config.max_memory_tokens
        )
        memory_budget = min(model_memory_cap, remaining_before_memory // 2)

        selected_memories: list[ContextMemoryItem] = []
        memories_list = [m for m in memories if m.content and m.content.strip()]
        if memories_list and memory_budget > 0:
            for item in memories_list:
                trial_selected = [*selected_memories, item]
                trial_prompt = compose_system_prompt(
                    system_prompt,
                    project_name=project_name,
                    project_instructions=project_instructions,
                    project_shared_context=project_shared_context,
                    memories=trial_selected,
                )
                trial_tokens = self.estimator.estimate_message(
                    "system", trial_prompt, model_id=model_id
                ).tokens
                if (trial_tokens - project_sys_est.tokens) <= memory_budget:
                    selected_memories = trial_selected

        memories_excluded = max(0, len(memories_list) - len(selected_memories))
        if memories_excluded > 0:
            warnings.append(
                f"Excluded {memories_excluded} retrieved memory item(s) to respect memory token budget ({memory_budget} tok)."
            )

        effective_system_prompt = compose_system_prompt(
            system_prompt,
            project_name=project_name,
            project_instructions=project_instructions,
            project_shared_context=project_shared_context,
            memories=selected_memories,
        )
        sys_est = (
            self.estimator.estimate_message(
                "system", effective_system_prompt, model_id=model_id
            )
            if effective_system_prompt
            else self.estimator.estimate_text("", model_id=model_id)
        )
        memory_tokens = (
            max(0, sys_est.tokens - project_sys_est.tokens)
            if selected_memories
            else 0
        )

        fixed_required_tokens = (
            self.estimator.priming_tokens
            + sys_est.tokens
            + resolved_tool_tokens
            + current_est.tokens
        )
        if fixed_required_tokens > effective_input_budget:
            raise ContextBudgetError(
                f"Required prompt, memories, tool schemas, and current input ({fixed_required_tokens} tokens) "
                f"exceed available input budget ({effective_input_budget} tokens) for "
                f"{model_spec.model_key}.",
                required_tokens=fixed_required_tokens,
                available_input_tokens=effective_input_budget,
                context_window=context_window,
            )

        remaining_for_history = effective_input_budget - fixed_required_tokens

        # Sort raw history chronologically before filtering and pairing
        ordered_history = sorted(history, key=lambda m: m.sequence_number)
        eligible_messages: list[ContextMessage] = []
        excluded: list[ExcludedMessage] = []

        for msg in ordered_history:
            msg_tokens = self.estimator.estimate_message(
                msg.role, msg.content, model_id=model_id
            ).tokens
            if msg.status != "completed" or not msg.content.strip():
                excluded.append(
                    ExcludedMessage(
                        id=msg.id,
                        role=msg.role,
                        sequence_number=msg.sequence_number,
                        estimated_tokens=msg_tokens,
                        reason="incomplete_or_failed_status",
                    )
                )
                continue
            if msg.role not in ("user", "assistant"):
                excluded.append(
                    ExcludedMessage(
                        id=msg.id,
                        role=msg.role,
                        sequence_number=msg.sequence_number,
                        estimated_tokens=msg_tokens,
                        reason=f"unsupported_role:{msg.role}",
                    )
                )
                continue
            eligible_messages.append(msg)

        units = _group_coherent_units(eligible_messages)
        unit_tokens = [
            sum(
                self.estimator.estimate_message(m.role, m.content, model_id=model_id).tokens
                for m in unit
            )
            for unit in units
        ]

        selected_units: list[list[ContextMessage]] = []
        excluded_from_budget: list[ExcludedMessage] = []
        used_history_tokens = 0
        used_history_count = 0
        cutoff_reached = False
        max_hist_msgs = self.config.max_history_messages

        # Select contiguous most recent coherent units that fit within budget and message cap
        for unit, u_tokens in zip(reversed(units), reversed(unit_tokens)):
            reason: str | None = None
            if cutoff_reached:
                reason = "older_than_budget_cutoff"
            elif max_hist_msgs is not None and (used_history_count + len(unit)) > max_hist_msgs:
                reason = "exceeds_max_history_messages"
                cutoff_reached = True
            elif (used_history_tokens + u_tokens) > remaining_for_history:
                reason = "exceeds_token_budget"
                cutoff_reached = True

            if reason is None:
                selected_units.append(unit)
                used_history_tokens += u_tokens
                used_history_count += len(unit)
            else:
                for m in unit:
                    m_tok = self.estimator.estimate_message(
                        m.role, m.content, model_id=model_id
                    ).tokens
                    excluded_from_budget.append(
                        ExcludedMessage(
                            id=m.id,
                            role=m.role,
                            sequence_number=m.sequence_number,
                            estimated_tokens=m_tok,
                            reason=reason,
                        )
                    )

        selected_history: list[ContextMessage] = [
            msg for unit in reversed(selected_units) for msg in unit
        ]
        all_excluded = sorted(
            excluded + excluded_from_budget,
            key=lambda item: item.sequence_number,
        )

        if excluded_from_budget:
            warnings.append(
                f"Excluded {len(excluded_from_budget)} older history message(s) "
                "to fit model context budget."
            )

        estimated_input_tokens = fixed_required_tokens + used_history_tokens
        remaining_capacity = effective_input_budget - estimated_input_tokens
        utilization_pct = round(
            (estimated_input_tokens / effective_input_budget) * 100.0, 2
        )

        final_messages: list[dict[str, str]] = []
        if effective_system_prompt:
            final_messages.append({"role": "system", "content": effective_system_prompt})
        for msg in selected_history:
            final_messages.append({"role": msg.role, "content": msg.content})
        final_messages.append({"role": "user", "content": current_input})

        estimation_method = (
            current_est.method
            if tool_method in ("none", "explicit")
            else tool_method
        )
        rationale = [
            f"Model {model_spec.model_key} context_window={context_window}, "
            f"reserved_output={reserved_output}, safety_margin={safety_margin}, "
            f"effective_input_budget={effective_input_budget}.",
            f"Fixed overhead: system={sys_est.tokens} (project_context={project_context_tokens}, "
            f"memory={memory_tokens} [{len(selected_memories)}/{len(memories_list)}]), "
            f"tools={resolved_tool_tokens}, current_input={current_est.tokens}, "
            f"priming={self.estimator.priming_tokens} "
            f"(remaining_for_history={remaining_for_history}).",
            f"Selected {len(selected_history)}/{len(ordered_history)} history message(s) "
            f"({used_history_tokens} tokens); excluded {len(all_excluded)} message(s).",
        ]

        return ContextAssembly(
            final_messages=final_messages,
            selected_history=selected_history,
            excluded_messages=all_excluded,
            system_prompt_tokens=sys_est.tokens,
            tool_schema_tokens=resolved_tool_tokens,
            current_input_tokens=current_est.tokens,
            selected_history_tokens=used_history_tokens,
            estimated_input_tokens=estimated_input_tokens,
            reserved_output_tokens=reserved_output,
            safety_margin_tokens=safety_margin,
            context_window=context_window,
            total_context_budget=total_context_budget,
            remaining_token_capacity=remaining_capacity,
            utilization_pct=utilization_pct,
            tokens_approximate=True,
            estimation_method=estimation_method,
            rationale=rationale,
            warnings=warnings,
            history_messages_available=len(ordered_history),
            effective_system_prompt=effective_system_prompt,
            workspace_id=workspace_id,
            project_id=project_id,
            project_context_included=project_context_included,
            project_context_tokens=project_context_tokens,
            memory_tokens=memory_tokens,
            memories_retrieved=len(memories_list),
            memories_selected=len(selected_memories),
            memories_excluded=memories_excluded,
            memory_ids_used=[m.id for m in selected_memories],
        )
