"""Per-window pending tool call tracker and stuck-tool notice scheduler.

Tracks in-flight assistant ``tool_use`` blocks seen in session transcripts until
their matching ``tool_result`` (by ``tool_use_id``) or a new user message
arrives. Prevents silent hangs when a tool (e.g. an MCP call) never returns:
  - Signals ``idle_stop`` that the window is busy (8x timeout instead of 1x).
  - Schedules plain-text stuck-tool notices at 5 min and 30 min per tool call.
  - Formats the notice sent when ``idle_stop`` eventually suspends a stuck
    window.

Key components: PendingToolCall, PendingToolTracker, pending_tool_tracker,
format_tool_name(), format_stuck_notice(), format_idle_stopped_notice().
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .transcript_parser import TranscriptParser

# Elapsed thresholds (seconds) for stuck-tool notices
STUCK_NOTICE_FIRST_SECONDS = 5 * 60.0  # 5 minutes
STUCK_NOTICE_SECOND_SECONDS = 30 * 60.0  # 30 minutes

# Interactive UI tools wait on human input, not background execution
IGNORED_TOOL_NAMES = frozenset({"AskUserQuestion", "ExitPlanMode"})


def format_tool_name(tool_name: str) -> str:
    """Format a tool name for user-facing notices.

    Strips the ``mcp__<server>__`` prefix for readability:
    ``mcp__inspicado__complete_authentication`` -> ``inspicado complete_authentication``.
    """
    if tool_name.startswith("mcp__"):
        rest = tool_name[5:]
        if "__" in rest:
            server, action = rest.split("__", 1)
            if server and action:
                return f"{server} {action}"
    return tool_name


def format_stuck_notice(tool_name: str, minutes: int) -> str:
    """Format the 5-minute or 30-minute stuck-tool plain-text notice."""
    display = format_tool_name(tool_name)
    if minutes >= 30:
        return (
            f"⏳ Still waiting on {display} ({minutes} min). "
            "Send a message to interrupt."
        )
    return f"⏳ Still waiting on {display} ({minutes} min)."


def format_idle_stopped_notice(tool_name: str) -> str:
    """Format the plain-text notice sent when idle_stop suspends a stuck window."""
    display = format_tool_name(tool_name)
    return f"⚠️ Claude was stuck on {display} and was stopped. Send a message to resume."


@dataclass
class PendingToolCall:
    """An in-flight tool call waiting for its matching tool_result."""

    tool_use_id: str
    tool_name: str
    started_at: float
    notified_5m: bool = False
    notified_30m: bool = False


class PendingToolTracker:
    """Tracks per-window pending tool calls and determines due stuck notices."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        # window_id -> {tool_use_id -> PendingToolCall} (insertion-ordered)
        self._pending: dict[str, dict[str, PendingToolCall]] = {}

    def record_tool_use(
        self,
        window_id: str,
        tool_use_id: str,
        tool_name: str,
        *,
        now: float | None = None,
    ) -> None:
        """Record an assistant tool_use call for *window_id*."""
        if not window_id or not tool_name or tool_name in IGNORED_TOOL_NAMES:
            return
        ts = self._clock() if now is None else now
        bucket = self._pending.setdefault(window_id, {})
        key = tool_use_id or f"__anon_{len(bucket)}"
        if key not in bucket:
            bucket[key] = PendingToolCall(
                tool_use_id=tool_use_id,
                tool_name=tool_name,
                started_at=ts,
            )

    def record_tool_result(self, window_id: str, tool_use_id: str) -> None:
        """Clear a pending tool call matching *tool_use_id*."""
        bucket = self._pending.get(window_id)
        if not bucket:
            return
        if tool_use_id in bucket:
            del bucket[tool_use_id]
        if not bucket:
            self._pending.pop(window_id, None)

    def record_user_message(self, window_id: str) -> None:
        """Reset all pending tool calls for *window_id* when a new user message arrives."""
        self._pending.pop(window_id, None)

    def process_entries(
        self,
        window_id: str,
        entries: list[dict[str, Any]],
        *,
        now: float | None = None,
    ) -> None:
        """Update pending tool state for *window_id* from raw JSONL transcript entries."""
        if not window_id or not entries:
            return
        ts = self._clock() if now is None else now
        for data in entries:
            msg_type = data.get("type")
            if msg_type not in ("assistant", "user"):
                continue
            message = data.get("message")
            if not isinstance(message, dict):
                continue
            content = message.get("content", "")

            if msg_type == "assistant":
                saw_tool_use = False
                if isinstance(content, list):
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "tool_use":
                            saw_tool_use = True
                            tool_id = str(block.get("id") or "")
                            tool_name = str(block.get("name") or "")
                            self.record_tool_use(window_id, tool_id, tool_name, now=ts)
                if not saw_tool_use and message.get("stop_reason") == "end_turn":
                    self._pending.pop(window_id, None)

            elif msg_type == "user":
                if isinstance(content, str):
                    if content.strip() and not TranscriptParser._RE_SYSTEM_TAGS.search(
                        content
                    ):
                        self.record_user_message(window_id)
                elif isinstance(content, list):
                    has_user_input = False
                    for block in content:
                        if isinstance(block, str):
                            if (
                                block.strip()
                                and not TranscriptParser._RE_SYSTEM_TAGS.search(block)
                            ):
                                has_user_input = True
                            continue
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type", "")
                        if btype == "tool_result":
                            tuid = str(block.get("tool_use_id") or "")
                            if tuid:
                                self.record_tool_result(window_id, tuid)
                        elif btype == "text":
                            text = str(block.get("text") or "").strip()
                            if text and not TranscriptParser._RE_SYSTEM_TAGS.search(
                                text
                            ):
                                has_user_input = True
                        elif btype == "image":
                            has_user_input = True
                    if has_user_input:
                        self.record_user_message(window_id)

    def get_pending_tool(self, window_id: str) -> PendingToolCall | None:
        """Return the oldest pending tool call for *window_id*, or None."""
        bucket = self._pending.get(window_id)
        if not bucket:
            return None
        return next(iter(bucket.values()))

    def has_pending_tool(self, window_id: str) -> bool:
        """Return True if *window_id* currently has a pending tool call."""
        return bool(self._pending.get(window_id))

    def collect_due_notice(
        self, window_id: str, *, now: float | None = None
    ) -> str | None:
        """Return a due stuck-tool notice for *window_id* and mark it sent, or None.

        Fires at 5 minutes and again at 30 minutes, each at most once per tool call.
        """
        pending = self.get_pending_tool(window_id)
        if pending is None:
            return None
        current = self._clock() if now is None else now
        elapsed = current - pending.started_at

        if elapsed >= STUCK_NOTICE_SECOND_SECONDS and not pending.notified_30m:
            pending.notified_5m = True
            pending.notified_30m = True
            return format_stuck_notice(pending.tool_name, 30)

        if elapsed >= STUCK_NOTICE_FIRST_SECONDS and not pending.notified_5m:
            pending.notified_5m = True
            return format_stuck_notice(pending.tool_name, 5)

        return None

    def clear_window(self, window_id: str) -> PendingToolCall | None:
        """Remove and return the oldest pending tool call for *window_id*, if any."""
        bucket = self._pending.pop(window_id, None)
        if not bucket:
            return None
        return next(iter(bucket.values()))

    def clear_all(self) -> None:
        """Clear all tracked pending tool calls (mainly for tests)."""
        self._pending.clear()


pending_tool_tracker = PendingToolTracker()
