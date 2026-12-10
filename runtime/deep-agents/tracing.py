"""Execution lifecycle observability for the Deep Agents + LangGraph runtime.

Captures real LangGraph/LangChain callback events with monotonic timings,
distinguishing model-generated tool-call decisions from actual Python tool
execution, state updates, errors, and final graph completion.
"""

from __future__ import annotations

import html
import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from .config import redact_secrets


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sanitize_value(value: Any) -> Any:
    """Recursively sanitize values so secrets are never stored in trace output."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, BaseMessage):
        return _sanitize_value(value.content)
    return value


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return redact_secrets(content.strip())
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return redact_secrets("\n".join(parts).strip())
    if content is None:
        return ""
    return redact_secrets(str(content).strip())


@dataclass(frozen=True)
class TraceEvent:
    """A single chronological event observed during agent execution."""

    seq: int
    event_type: str
    timestamp: str
    offset_ms: float
    duration_ms: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seq": self.seq,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "offset_ms": self.offset_ms,
        }
        if self.duration_ms is not None:
            payload["duration_ms"] = self.duration_ms
        if self.details:
            payload["details"] = _sanitize_value(self.details)
        return payload


class ExecutionTrace:
    """Thread-safe container of observed execution lifecycle events."""

    def __init__(self, *, task: str, model_name: str | None = None) -> None:
        self._lock = threading.Lock()
        self._origin = time.perf_counter()
        self.started_at: str = _utc_now_iso()
        self.task: str = redact_secrets(task)
        self.model_name: str | None = model_name
        self.events: list[TraceEvent] = []
        self.model_invocation_count: int = 0
        self.tool_invocation_count: int = 0
        self.errors: list[dict[str, Any]] = []
        self.total_duration_ms: float = 0.0

    def record(
        self,
        event_type: str,
        *,
        duration_ms: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> TraceEvent:
        with self._lock:
            offset_ms = round((time.perf_counter() - self._origin) * 1000.0, 2)
            event = TraceEvent(
                seq=len(self.events) + 1,
                event_type=event_type,
                timestamp=_utc_now_iso(),
                offset_ms=offset_ms,
                duration_ms=round(duration_ms, 2) if duration_ms is not None else None,
                details=_sanitize_value(details) if details else {},
            )
            self.events.append(event)
            self.total_duration_ms = offset_ms
            return event

    def increment_model_invocations(self) -> int:
        with self._lock:
            self.model_invocation_count += 1
            return self.model_invocation_count

    def increment_tool_invocations(self) -> int:
        with self._lock:
            self.tool_invocation_count += 1
            return self.tool_invocation_count

    def add_error(self, stage: str, error: BaseException | str) -> dict[str, Any]:
        error_type = type(error).__name__ if isinstance(error, BaseException) else "Error"
        message = redact_secrets(str(error))
        entry = {"stage": stage, "error_type": error_type, "message": message}
        with self._lock:
            self.errors.append(entry)
        return entry

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "started_at": self.started_at,
                "model": self.model_name,
                "task": self.task,
                "total_duration_ms": self.total_duration_ms,
                "model_invocation_count": self.model_invocation_count,
                "tool_invocation_count": self.tool_invocation_count,
                "errors": list(self.errors),
                "events": [event.to_dict() for event in self.events],
            }

    def format_timeline(self) -> str:
        """Render a human-readable chronological timeline for terminal output."""
        with self._lock:
            lines = [
                f"Execution Trace (model={self.model_name or 'unknown'}, "
                f"model_calls={self.model_invocation_count}, "
                f"tool_calls={self.tool_invocation_count}, "
                f"total_ms={self.total_duration_ms:.2f}, "
                f"errors={len(self.errors)})",
                "-" * 96,
            ]
            for ev in self.events:
                dur = f" ({ev.duration_ms:.2f} ms)" if ev.duration_ms is not None else ""
                detail_str = (
                    f" | {json.dumps(ev.details, ensure_ascii=False)}"
                    if ev.details
                    else ""
                )
                lines.append(
                    f"[{ev.seq:02d}] {ev.timestamp} (+{ev.offset_ms:8.2f} ms) "
                    f"{ev.event_type}{dur}{detail_str}"
                )
            return "\n".join(lines)

    def render_html(
        self, title: str = "Harness Lab — P0 Agent Execution Timeline"
    ) -> str:
        """Render a self-contained HTML timeline strictly from captured trace events."""
        data = self.to_dict()
        total_ms = max(float(data["total_duration_ms"]), 1.0)
        rows_html: list[str] = []

        badge_colors = {
            "user_request_received": "#3b82f6",
            "agent_execution_started": "#6366f1",
            "model_invocation_started": "#8b5cf6",
            "model_response_received": "#a855f7",
            "tool_call_decision_detected": "#f59e0b",
            "tool_execution_started": "#10b981",
            "tool_execution_completed": "#059669",
            "tool_result_appended": "#14b8a6",
            "final_response_received": "#0ea5e9",
            "graph_execution_completed": "#22c55e",
        }

        for ev in data["events"]:
            ev_type = str(ev["event_type"])
            color = badge_colors.get(
                ev_type, "#ef4444" if "error" in ev_type else "#64748b"
            )
            offset = float(ev["offset_ms"])
            dur = float(ev.get("duration_ms") or 0.0)
            start_pct = min(max((max(offset - dur, 0.0) / total_ms) * 100.0, 0.0), 98.0)
            width_pct = max(min((dur / total_ms) * 100.0, 100.0 - start_pct), 1.5)
            details_json = html.escape(
                json.dumps(ev.get("details", {}), indent=2, ensure_ascii=False)
            )
            dur_label = f"{dur:.2f} ms" if "duration_ms" in ev else "-"
            rows_html.append(
                f"""
                <tr>
                  <td class="mono">{ev['seq']:02d}</td>
                  <td class="mono">+{offset:.2f} ms</td>
                  <td class="mono">{html.escape(dur_label)}</td>
                  <td><span class="badge" style="background:{color}">{html.escape(ev_type)}</span></td>
                  <td>
                    <div class="bar-track">
                      <div class="bar-fill" style="left:{start_pct:.2f}%;width:{width_pct:.2f}%;background:{color}"></div>
                    </div>
                    <pre class="details">{details_json}</pre>
                  </td>
                </tr>
                """
            )

        rows_joined = "\n".join(rows_html)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px 14px; }}
    .card .label {{ font-size: 11px; text-transform: uppercase; color: #94a3b8; }}
    .card .value {{ font-size: 16px; font-weight: 600; margin-top: 2px; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; vertical-align: top; }}
    th {{ background: #0b1220; font-size: 12px; text-transform: uppercase; color: #94a3b8; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; white-space: nowrap; }}
    .badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; color: #fff; font-size: 12px; font-weight: 600; }}
    .bar-track {{ position: relative; height: 10px; background: #0f172a; border-radius: 5px; margin-bottom: 6px; }}
    .bar-fill {{ position: absolute; top: 0; bottom: 0; border-radius: 5px; }}
    .details {{ margin: 0; font-size: 11px; color: #cbd5e1; white-space: pre-wrap; word-break: break-word; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="meta">
    <div class="card"><div class="label">Model</div><div class="value">{html.escape(str(data['model'] or 'unknown'))}</div></div>
    <div class="card"><div class="label">Model Invocations</div><div class="value">{data['model_invocation_count']}</div></div>
    <div class="card"><div class="label">Tool Invocations</div><div class="value">{data['tool_invocation_count']}</div></div>
    <div class="card"><div class="label">Total Duration</div><div class="value">{float(data['total_duration_ms']):.2f} ms</div></div>
    <div class="card"><div class="label">Errors</div><div class="value">{len(data['errors'])}</div></div>
  </div>
  <div class="card" style="margin-bottom: 16px;">
    <div class="label">Task Prompt</div>
    <div class="value" style="font-size: 14px; font-weight: 400;">{html.escape(str(data['task']))}</div>
  </div>
  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>Offset</th>
        <th>Duration</th>
        <th>Lifecycle Event</th>
        <th>Timeline &amp; Payload</th>
      </tr>
    </thead>
    <tbody>
      {rows_joined}
    </tbody>
  </table>
</body>
</html>
"""


class LifecycleTraceCallback(BaseCallbackHandler):
    """LangChain/LangGraph callback handler populating an ``ExecutionTrace``."""

    def __init__(self, trace: ExecutionTrace) -> None:
        super().__init__()
        self.trace = trace
        self._start_times: dict[UUID, float] = {}
        self._node_names: dict[UUID, str] = {}
        self._model_invocation_by_run: dict[UUID, int] = {}
        self._tool_name_by_run: dict[UUID, str] = {}
        self._root_run_id: UUID | None = None
        self.saw_graph_completed: bool = False

    def _elapsed_ms(self, run_id: UUID) -> float | None:
        started = self._start_times.pop(run_id, None)
        if started is None:
            return None
        return (time.perf_counter() - started) * 1000.0

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any] | Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        node_name = (
            (metadata or {}).get("langgraph_node")
            or (serialized or {}).get("name")
            or kwargs.get("name")
            or "chain"
        )
        self._node_names[run_id] = str(node_name)
        self._start_times[run_id] = time.perf_counter()

        if parent_run_id is None and self._root_run_id is None:
            self._root_run_id = run_id
            msg_count = (
                len(inputs.get("messages", [])) if isinstance(inputs, dict) else 0
            )
            self.trace.record(
                "agent_execution_started",
                details={"graph": str(node_name), "initial_messages": msg_count},
            )

    def on_chain_end(
        self,
        outputs: dict[str, Any] | Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        node_name = self._node_names.pop(run_id, "chain")
        duration_ms = self._elapsed_ms(run_id)

        if node_name == "tools" and isinstance(outputs, dict):
            raw_messages = outputs.get("messages", [])
            appended = [
                {
                    "tool_call_id": msg.tool_call_id,
                    "tool_name": msg.name,
                    "content": _extract_text(msg.content),
                }
                for msg in raw_messages
                if isinstance(msg, ToolMessage)
            ]
            if appended:
                self.trace.record(
                    "tool_result_appended",
                    duration_ms=duration_ms,
                    details={
                        "node": "tools",
                        "appended_count": len(appended),
                        "tool_messages": appended,
                    },
                )

        if run_id == self._root_run_id:
            msg_count = (
                len(outputs.get("messages", [])) if isinstance(outputs, dict) else 0
            )
            self.saw_graph_completed = True
            self.trace.record(
                "graph_execution_completed",
                duration_ms=duration_ms,
                details={
                    "graph": node_name,
                    "final_message_count": msg_count,
                    "model_invocation_count": self.trace.model_invocation_count,
                    "tool_invocation_count": self.trace.tool_invocation_count,
                },
            )

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        node_name = self._node_names.pop(run_id, "chain")
        duration_ms = self._elapsed_ms(run_id)
        if run_id == self._root_run_id:
            err = self.trace.add_error(f"graph:{node_name}", error)
            self.trace.record(
                "graph_execution_error",
                duration_ms=duration_ms,
                details=err,
            )

    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_times[run_id] = time.perf_counter()
        invocation_num = self.trace.increment_model_invocations()
        self._model_invocation_by_run[run_id] = invocation_num
        msg_count = len(messages[0]) if messages else 0
        self.trace.record(
            "model_invocation_started",
            details={
                "invocation": invocation_num,
                "model": self.trace.model_name
                or (metadata or {}).get("ls_model_name"),
                "message_count": msg_count,
            },
        )

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        duration_ms = self._elapsed_ms(run_id)
        invocation_num = self._model_invocation_by_run.pop(
            run_id, self.trace.model_invocation_count
        )
        ai_message: AIMessage | None = None
        generations = getattr(response, "generations", None) or []
        if generations and generations[0]:
            candidate = getattr(generations[0][0], "message", None)
            if isinstance(candidate, AIMessage):
                ai_message = candidate

        tool_calls = list(getattr(ai_message, "tool_calls", None) or [])
        text_content = _extract_text(getattr(ai_message, "content", ""))
        usage = getattr(ai_message, "usage_metadata", None)

        response_details: dict[str, Any] = {
            "invocation": invocation_num,
            "has_tool_calls": bool(tool_calls),
            "tool_call_count": len(tool_calls),
        }
        if isinstance(usage, dict):
            response_details["token_usage"] = {
                k: usage[k]
                for k in ("input_tokens", "output_tokens", "total_tokens")
                if isinstance(usage.get(k), int)
            }
        if text_content:
            response_details["content_preview"] = text_content[:200]

        self.trace.record(
            "model_response_received",
            duration_ms=duration_ms,
            details=response_details,
        )

        if tool_calls:
            for call in tool_calls:
                self.trace.record(
                    "tool_call_decision_detected",
                    details={
                        "source": "model_decision",
                        "invocation": invocation_num,
                        "tool_call_id": call.get("id"),
                        "tool_name": call.get("name"),
                        "tool_args": call.get("args"),
                    },
                )
        elif text_content:
            self.trace.record(
                "final_response_received",
                details={
                    "invocation": invocation_num,
                    "response": text_content,
                },
            )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        duration_ms = self._elapsed_ms(run_id)
        invocation_num = self._model_invocation_by_run.pop(
            run_id, self.trace.model_invocation_count
        )
        err = self.trace.add_error(f"model_invocation_{invocation_num}", error)
        self.trace.record(
            "model_invocation_error",
            duration_ms=duration_ms,
            details=err,
        )

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_times[run_id] = time.perf_counter()
        self.trace.increment_tool_invocations()
        tool_name = (serialized or {}).get("name") or "unknown_tool"
        self._tool_name_by_run[run_id] = str(tool_name)
        self.trace.record(
            "tool_execution_started",
            details={
                "source": "python_tool_execution",
                "tool_name": str(tool_name),
                "tool_args": inputs if inputs is not None else input_str,
            },
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        duration_ms = self._elapsed_ms(run_id)
        tool_name = name or self._tool_name_by_run.pop(run_id, "unknown_tool")
        details: dict[str, Any] = {
            "source": "python_tool_execution",
            "tool_name": str(tool_name),
        }
        if isinstance(output, ToolMessage):
            details["tool_call_id"] = output.tool_call_id
            raw_content = _extract_text(output.content)
            try:
                details["tool_result"] = json.loads(raw_content)
            except (json.JSONDecodeError, TypeError):
                details["tool_result"] = raw_content
        else:
            details["tool_result"] = _sanitize_value(output)

        self.trace.record(
            "tool_execution_completed",
            duration_ms=duration_ms,
            details=details,
        )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        duration_ms = self._elapsed_ms(run_id)
        tool_name = self._tool_name_by_run.pop(run_id, "unknown_tool")
        err = self.trace.add_error(f"tool:{tool_name}", error)
        self.trace.record(
            "tool_execution_error",
            duration_ms=duration_ms,
            details=err,
        )
