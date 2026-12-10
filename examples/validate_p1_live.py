"""Budgeted P1 live validation script (hard cap: 10 generation calls total)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateway import (  # noqa: E402
    GatewayError,
    GenerationBudget,
    ModelGateway,
    RoutingStrategy,
    TaskRequirements,
    ToolCallingStatus,
)

HARD_CALL_LIMIT = 10
BENCHMARK_TASK = (
    "Calculate the total cost of 12 items priced at 250 each. "
    "Use the registered calculate_total tool and report the exact result."
)
RESPONSIVENESS_PROMPT = "Reply with the single word OK."


def main() -> int:
    budget = GenerationBudget(max_calls=HARD_CALL_LIMIT)
    gateway = ModelGateway(
        budget=budget,
        allow_hybrid_deterministic_fallback=False,
        dotenv_path=REPO_ROOT / ".env",
    )

    print("=== Step 1: Provider Health Probes (0 generation calls) ===")
    probes = gateway.probe_providers(timeout=10.0, sync_registry=True)
    for name, report in probes.items():
        print(
            f"  {name}: reachable={report.reachable}, latency_ms={report.latency_ms}, "
            f"models_count={len(report.models_found)}, err={report.error_message}"
        )

    candidates = [
        "openrouter/gpt-4.1-nano",
        "openrouter/gemini-2.5-flash-lite",
    ]
    benchmark_rows: list[dict[str, Any]] = []

    print("\n=== Step 2: Standardized Responsiveness Checks (OpenRouter shortlist) ===")
    responsive_candidates: list[str] = []
    for key in candidates:
        spec = gateway.registry.get(key)
        row: dict[str, Any] = {
            "phase": "responsiveness",
            "model_key": key,
            "provider": spec.provider,
            "model_id": spec.model_id,
        }
        if not spec.available:
            row["outcome"] = "skipped_unavailable"
            row["error"] = spec.last_error
            benchmark_rows.append(row)
            continue
        try:
            msg, rec = gateway.invoke_direct(
                RESPONSIVENESS_PROMPT,
                model_key=key,
                timeout=20.0,
            )
            row["outcome"] = rec.outcome
            row["latency_ms"] = rec.latency_ms
            row["response_preview"] = str(msg.content).strip()[:120]
            row["valid"] = bool(str(msg.content).strip())
            responsive_candidates.append(key)
        except Exception as exc:
            row["outcome"] = "error"
            row["error"] = str(exc)
            if isinstance(exc, GatewayError):
                row["error_category"] = exc.category.value
                row["status_code"] = exc.status_code
        benchmark_rows.append(row)
        print(f"  {key}: {row['outcome']} (budget {budget.used_calls}/{HARD_CALL_LIMIT})")

    print("\n=== Step 3: Deep Agents Tool-Calling Validation (External Models) ===")
    for key in responsive_candidates:
        spec = gateway.registry.get(key)
        row = {
            "phase": "agent_tool_calling",
            "model_key": key,
            "provider": spec.provider,
            "model_id": spec.model_id,
            "strategy": RoutingStrategy.DETERMINISTIC.value,
        }
        try:
            res = gateway.run_agent(
                BENCHMARK_TASK,
                model_key=key,
                strategy=RoutingStrategy.DETERMINISTIC,
                timeout=30.0,
            )
            tool_executed = "calculate_total" in res.record.invoked_tool_names
            got_3000 = any(
                "3000" in str(item.get("content", ""))
                for item in res.record.tool_results
            )
            gateway.registry.mark_tool_calling_status(
                key,
                ToolCallingStatus.VERIFIED
                if tool_executed and got_3000
                else ToolCallingStatus.UNSUPPORTED,
            )
            row["outcome"] = "success" if (tool_executed and got_3000) else "tool_missing"
            row["latency_ms"] = res.record.latency_ms
            row["generation_calls"] = res.record.generation_calls
            row["tool_invoked"] = res.record.tool_invoked
            row["tool_calls"] = res.record.tool_calls
            row["tool_results"] = res.record.tool_results
            row["response"] = res.agent_result.response
        except Exception as exc:
            row["outcome"] = "error"
            row["error"] = str(exc)
            if isinstance(exc, GatewayError):
                row["error_category"] = exc.category.value
                row["status_code"] = exc.status_code
        benchmark_rows.append(row)
        print(
            f"  {key}: {row['outcome']} (tool_invoked={row.get('tool_invoked')}, "
            f"budget {budget.used_calls}/{HARD_CALL_LIMIT})"
        )

    print("\n=== Step 4: End-to-End Hybrid Routing + Local Qwen Execution ===")
    local_key = "local-vllm/qwen2.5-1.5b-awq"
    hybrid_row: dict[str, Any] = {
        "phase": "hybrid_e2e_local_qwen",
        "strategy": RoutingStrategy.HYBRID.value,
    }
    try:
        res = gateway.run_agent(
            BENCHMARK_TASK,
            strategy=RoutingStrategy.HYBRID,
            requirements=TaskRequirements(
                requires_tools=True,
                require_verified_tools=True,
                prefer_local=True,
            ),
            timeout=30.0,
        )
        hybrid_row["selected_model"] = res.decision.selected_model.model_key
        hybrid_row["semantic_classification"] = (
            res.decision.semantic_classification.model_dump()
            if res.decision.semantic_classification
            else None
        )
        hybrid_row["rationale"] = res.decision.rationale
        hybrid_row["rejected_models"] = res.decision.rejected_models
        hybrid_row["outcome"] = res.record.outcome
        hybrid_row["latency_ms"] = res.record.latency_ms
        hybrid_row["generation_calls"] = res.record.generation_calls
        hybrid_row["tool_invoked"] = res.record.tool_invoked
        hybrid_row["tool_calls"] = res.record.tool_calls
        hybrid_row["tool_results"] = res.record.tool_results
        hybrid_row["response"] = res.agent_result.response
        hybrid_row["trace_event_count"] = (
            len(res.agent_result.trace.events) if res.agent_result.trace else 0
        )
    except Exception as exc:
        hybrid_row["outcome"] = "error"
        hybrid_row["error"] = str(exc)
        if isinstance(exc, GatewayError):
            hybrid_row["error_category"] = exc.category.value
    benchmark_rows.append(hybrid_row)

    report = {
        "budget": {
            "max_calls": budget.max_calls,
            "used_calls": budget.used_calls,
            "remaining_calls": budget.remaining_calls,
            "events": budget.events,
        },
        "results": benchmark_rows,
    }
    print("\n=== Final P1 Live Validation Report ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
