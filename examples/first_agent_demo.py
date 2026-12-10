"""Runnable P0 demonstration for the Harness Lab Deep Agents runtime (local vLLM)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime.deep_agents import (  # noqa: E402
    ConfigurationError,
    create_chat_model,
    execute_task,
    load_model_config,
)

DEMO_PROMPT = (
    "Calculate the total cost of 12 items priced at 250 each. "
    "Use the registered calculate_total tool and report the exact result."
)


def main() -> int:
    try:
        config = load_model_config(dotenv_path=REPO_ROOT / ".env")
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    model = create_chat_model(config)
    result = execute_task(DEMO_PROMPT, model=model)

    print("Prompt:", DEMO_PROMPT)
    print("Response:", result.response)
    print("Execution metadata:")
    print(json.dumps(result.metadata, indent=2))

    if "calculate_total" not in result.metadata.get("invoked_tool_names", []):
        print("Error: Agent did not invoke the calculate_total tool.", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
