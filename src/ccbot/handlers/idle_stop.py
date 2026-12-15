"""Idle session reaper — stops inactive Claude tmux windows to save RAM.

Runs a periodic background loop (every 60s) over all thread-bound windows:
  - Measures activity as the newest of session JSONL mtime and last outbound
    user message timestamp.
  - Suspends windows idle longer than CCBOT_IDLE_TIMEOUT (4x when an
    interactive UI is showing, 8x when busy with a spinner or pending tool).
  - Kills the tmux window while keeping the thread binding and WindowState
    (marked suspended) so the next message transparently resumes the session.
  - Silent for normal idle windows; sends a plain-text notice if a window was
    stopped while stuck on a pending tool call.

Key components:
  - IDLE_CHECK_INTERVAL: Check cadence in seconds (60.0)
  - should_suspend: Pure decision function for idle timeout logic
  - check_idle_windows: Single reaper pass over bound windows
  - idle_stop_loop: Background asyncio task
"""

import asyncio
import logging
import time

from telegram import Bot

from ..config import config
from ..pending_tools import format_idle_stopped_notice, pending_tool_tracker
from ..session import session_manager
from ..terminal_parser import is_interactive_ui, parse_status_line
from ..tmux_manager import tmux_manager
from .interactive_ui import clear_interactive_mode
from .message_queue import clear_final_text_for_window, clear_status_msg_info
from .message_sender import (
    NO_LINK_PREVIEW,
    discard_ack_reactions,
    report_thread_not_found,
)

logger = logging.getLogger(__name__)

# Background check cadence (seconds)
IDLE_CHECK_INTERVAL = 60.0


def should_suspend(
    now: float,
    last_activity: float,
    timeout: float,
    interactive: bool,
    busy: bool = False,
) -> bool:
    """Decide whether an active window has been idle long enough to suspend.

    Returns False when idle timeout is disabled (<= 0) or last_activity is
    unknown (<= 0). Busy windows (spinner status line showing Claude is
    working) receive 8x the configured timeout; windows displaying an
    interactive UI (permission prompt, etc.) receive 4x; if both, 8x wins.
    """
    if timeout <= 0 or last_activity <= 0:
        return False
    if busy:
        multiplier = 8
    elif interactive:
        multiplier = 4
    else:
        multiplier = 1
    return (now - last_activity) > timeout * multiplier


async def check_idle_windows(
    now: float | None = None,
    *,
    bot: Bot | None = None,
) -> list[str]:
    """Run one pass checking bound tmux windows and suspending idle ones.

    Returns the list of window IDs suspended during this pass.
    """
    timeout = config.idle_timeout
    if timeout <= 0:
        return []

    current_time = time.time() if now is None else now
    live_windows = await tmux_manager.list_windows()
    live_ids = {w.window_id for w in live_windows}

    bindings = list(session_manager.iter_thread_bindings())
    seen_wids: set[str] = set()
    suspended: list[str] = []

    for _uid, _tid, wid in bindings:
        if wid in seen_wids:
            continue
        seen_wids.add(wid)

        if wid not in live_ids:
            continue

        ws = session_manager.window_states.get(wid)
        if not ws or ws.suspended or not ws.session_id or not ws.cwd:
            continue

        last_activity = session_manager.get_window_last_activity(wid)
        # Fast-path skip before capturing pane if not yet past base timeout
        if not should_suspend(current_time, last_activity, timeout, interactive=False):
            continue

        pane_text = await tmux_manager.capture_pane(wid)
        interactive = bool(pane_text and is_interactive_ui(pane_text))
        pending_tool = pending_tool_tracker.get_pending_tool(wid)
        busy = bool(
            (pane_text and parse_status_line(pane_text) is not None)
            or pending_tool is not None
        )
        if not should_suspend(
            current_time, last_activity, timeout, interactive, busy=busy
        ):
            continue

        # Mark suspended before killing to avoid racing with 1s status polling
        ws.suspended = True
        killed = await tmux_manager.kill_window(wid)
        if not killed and await tmux_manager.find_window_by_id(wid) is not None:
            ws.suspended = False
            logger.warning("Failed to kill idle window %s, will retry", wid)
            continue

        session_manager.suspend_window(wid)
        await session_manager.remove_session_map_entry(wid)
        cleared_tool = pending_tool_tracker.clear_window(wid)

        # Clear in-memory UI/status tracking
        clear_final_text_for_window(wid)
        stuck_tool = cleared_tool or pending_tool
        stuck_notice = (
            format_idle_stopped_notice(stuck_tool.tool_name)
            if stuck_tool is not None
            else None
        )
        for uid, tid, bound_wid in bindings:
            if bound_wid == wid:
                clear_status_msg_info(uid, tid)
                clear_interactive_mode(uid, tid)
                discard_ack_reactions(uid, tid)
                if bot is not None and stuck_notice is not None:
                    chat_id = session_manager.resolve_chat_id(uid, tid)
                    thread_kwargs: dict[str, int] = {}
                    if tid is not None:
                        thread_kwargs["message_thread_id"] = tid
                    try:
                        await bot.send_message(
                            chat_id=chat_id,
                            text=stuck_notice,
                            link_preview_options=NO_LINK_PREVIEW,
                            **thread_kwargs,  # type: ignore[arg-type]
                        )
                    except Exception as e:  # noqa: BLE001
                        report_thread_not_found(e, chat_id, tid, user_id=uid)
                        logger.warning(
                            "Failed to send idle-stop stuck-tool notice for %s: %s",
                            wid,
                            e,
                        )

        logger.info(
            "Suspended idle window %s (%s, session=%s, idle=%.0fs, "
            "interactive=%s, busy=%s)",
            wid,
            session_manager.get_display_name(wid),
            ws.session_id,
            current_time - last_activity,
            interactive,
            busy,
        )
        suspended.append(wid)

    return suspended


async def idle_stop_loop(bot: Bot | None = None) -> None:
    """Background task that periodically suspends idle tmux windows."""
    logger.info(
        "Idle stop loop started (interval: %ss, timeout: %ss)",
        IDLE_CHECK_INTERVAL,
        config.idle_timeout,
    )
    while True:
        await asyncio.sleep(IDLE_CHECK_INTERVAL)
        try:
            await check_idle_windows(bot=bot)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.error("Idle stop loop error: %s", e)
