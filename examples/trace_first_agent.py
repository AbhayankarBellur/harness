"""Run the existing P0 agent and print its chronological execution lifecycle trace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime.deep_agents import (  # noqa: E402
    ConfigurationError,
    ExecutionTrace,
    create_chat_model,
    execute_task,
    load_model_config,
)

DEMO_PROMPT = (
    "Calculate the total cost of 12 items priced at 250 each. "
    "Use the registered calculate_total tool and report the exact result."
)
DEFAULT_HTML_OUTPUT = REPO_ROOT / "docs" / "P0_EXECUTION_TRACE.html"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute the P0 Deep Agents demo with full lifecycle tracing."
    )
    parser.add_argument(
        "--prompt",
        default=DEMO_PROMPT,
        help="Prompt sent to the instrumented agent.",
    )
    parser.add_argument(
        "--html",
        type=Path,
        default=DEFAULT_HTML_OUTPUT,
        help="Output path for the generated HTML execution timeline.",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip writing the HTML execution timeline file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_model_config(dotenv_path=REPO_ROOT / ".env")
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    model = create_chat_model(config)
    trace = ExecutionTrace(task=args.prompt, model_name=config.model)

    try:
        result = execute_task(args.prompt, model=model, trace=trace)
    except Exception as exc:
        print(trace.format_timeline(), file=sys.stderr)
        print(f"Execution failed: {exc}", file=sys.stderr)
        return 1

    assert result.trace is not None
    print(result.trace.format_timeline())
    print("-" * 96)
    print(f"Final Response: {result.response}")

    if not args.no_html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(result.trace.render_html(), encoding="utf-8")
        print(f"HTML Timeline Written: {args.html}")

    if "calculate_total" not in result.metadata.get("invoked_tool_names", []):
        print("Error: Agent did not invoke calculate_total.", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
