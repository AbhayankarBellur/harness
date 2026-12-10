"""Demonstrate P1 Model Gateway routing strategies with the existing Deep Agents runtime."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateway import (  # noqa: E402
    GenerationBudget,
    ModelGateway,
    RoutingStrategy,
    TaskRequirements,
)

DEFAULT_PROMPT = (
    "Calculate the total cost of 12 items priced at 250 each. "
    "Use the registered calculate_total tool and report the exact result."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the P0 Deep Agents runtime through the P1 Model Gateway."
    )
    parser.add_argument(
        "--strategy",
        choices=[s.value for s in RoutingStrategy],
        default=RoutingStrategy.HYBRID.value,
        help="Routing strategy to use (deterministic, semantic, or hybrid).",
    )
    parser.add_argument(
        "--provider",
        choices=["local_vllm", "openrouter"],
        default=None,
        help="Optional provider constraint.",
    )
    parser.add_argument(
        "--model-key",
        default=None,
        help="Optional explicit registry model_key override.",
    )
    parser.add_argument(
        "--prefer-local",
        action="store_true",
        help="Prefer local vLLM when multiple models are eligible.",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=10,
        help="Hard generation-call budget cap for this run.",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="User task prompt.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    budget = GenerationBudget(max_calls=args.max_calls)
    gateway = ModelGateway(budget=budget, dotenv_path=REPO_ROOT / ".env")

    requirements = TaskRequirements(
        requires_tools=True,
        allowed_providers=frozenset({args.provider}) if args.provider else None,
        prefer_local=args.prefer_local,
    )

    if args.strategy == RoutingStrategy.SEMANTIC.value and args.model_key is None:
        decision = gateway.route(args.prompt, strategy=RoutingStrategy.SEMANTIC)
        print("Semantic Routing Recommendation (advisory):")
        print("  Selected:", decision.selected_model.model_key)
        print("  Rationale:", "; ".join(decision.rationale))
        result = gateway.run_agent(
            args.prompt,
            model_key=decision.selected_model.model_key,
            strategy=RoutingStrategy.SEMANTIC,
        )
    else:
        result = gateway.run_agent(
            args.prompt,
            model_key=args.model_key,
            strategy=args.strategy,
            requirements=requirements,
        )

    print("Strategy:", result.decision.strategy.value)
    print(
        "Selected Model:",
        f"{result.decision.selected_model.model_key} ({result.decision.selected_model.provider} -> {result.decision.selected_model.model_id})",
    )
    print("Rationale:")
    for line in result.decision.rationale:
        print(" -", line)
    if result.decision.rejected_models:
        print("Rejected Models:", json.dumps(result.decision.rejected_models, indent=2))
    print("Response:", result.agent_result.response)
    print("Gateway Execution Record:")
    print(json.dumps(result.record.to_dict(), indent=2))
    print(f"Budget Used: {budget.used_calls}/{budget.max_calls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
