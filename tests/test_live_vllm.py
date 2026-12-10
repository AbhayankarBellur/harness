"""Live local vLLM integration tests (opted in via ``pytest -m live``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from runtime.deep_agents import (
    create_chat_model,
    execute_task,
    load_model_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.live
def test_live_vllm_agent_invokes_calculate_total() -> None:
    config = load_model_config(dotenv_path=REPO_ROOT / ".env")
    model = create_chat_model(config)
    result = execute_task(
        "Calculate the total cost of 12 items priced at 250 each. "
        "Use the registered calculate_total tool and state the total.",
        model=model,
    )

    assert result.metadata["tool_invoked"] is True
    assert "calculate_total" in result.metadata["invoked_tool_names"]
    tool_outputs = [
        json.loads(item["content"])
        for item in result.metadata["tool_results"]
        if item.get("name") == "calculate_total"
    ]
    assert any(output.get("total") == 3000 for output in tool_outputs)
    assert "3000" in result.response or "3,000" in result.response

    assert result.trace is not None
    assert result.trace.model_invocation_count == 2
    assert result.trace.tool_invocation_count == 1
    event_types = [ev.event_type for ev in result.trace.events]
    assert event_types[0] == "user_request_received"
    assert event_types[-1] == "graph_execution_completed"
    assert event_types.index("tool_result_appended") < [
        i for i, name in enumerate(event_types) if name == "model_invocation_started"
    ][1]
