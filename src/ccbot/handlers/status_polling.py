"""Terminal status line polling and deleted-topic probing for thread-bound windows.

Provides background polling of terminal status lines and topic existence:
  - Detects Claude Code status (working, waiting, etc.)
  - Detects interactive UIs (permission prompts) not triggered via JSONL
  - Updates status messages in Telegram
  - Polls thread_bindings (each topic = one window)
  - Periodically probes all bound topics (including suspended ones) via
    edit_message_reply_markup(chat_id, message_id=thread_id) with no markup;
    after two consecutive missing results (or one send-side "message thread
    not found" + one missing probe), cleans up deleted topics (kills tmux
    window if present, unbinds thread, removes state, deletes transcript)

Key components:
  - STATUS_POLL_INTERVAL: Polling frequency (1 second)
  - TOPIC_CHECK_INTERVAL: Topic existence probe frequency (60 seconds)
  - TOPIC_MISSING_THRESHOLD: Consecutive missing probes before cleanup (2)
  - classify_probe_error: Pure classifier for edit_message_reply_markup errors
  - mark_topic_missing / mark_topic_missing_by_chat: Send-error safety net
  - status_poll_loop: Background polling task
  - update_status_message: Poll and enqueue status updates
"""

import asyncio
import logging
import time
from typing import Literal

from telegram import Bot
from telegram.error import BadRequest

from ..config import config
from ..pending_tools import pending_tool_tracker
from ..session import session_manager
from ..terminal_parser import is_claude_ready, is_interactive_ui, parse_status_line
from ..tmux_manager import tmux_manager
from .cleanup import clear_topic_state
from .interactive_ui import (
    clear_interactive_msg,
    deliver_pending_messages,
    get_interactive_window,
    handle_interactive_ui,
    has_pending_messages,
)
from .message_queue import (
    clear_final_text_for_window,
    enqueue_status_update,
    flush_final_text,
    get_buffered_final_text,
    get_message_queue,
    is_final_text_expired,
)
from .message_sender import NO_LINK_PREVIEW, report_thread_not_found

logger = logging.getLogger(__name__)

# Status polling interval
STATUS_POLL_INTERVAL = 1.0  # seconds - faster response (rate limiting at send layer)

# Topic existence probe interval
TOPIC_CHECK_INTERVAL = 60.0  # seconds

# Consecutive MISSING results required before cleaning up a deleted topic
TOPIC_MISSING_THRESHOLD = 2

ProbeResult = Literal["exists", "missing", "unknown"]

# In-memory consecutive MISSING strike counts per (user_id, thread_id)
_missing_topic_strikes: dict[tuple[int, int], int] = {}


def classify_probe_error(message: str | None) -> ProbeResult:
    """Classify a Telegram BadRequest message from edit_message_reply_markup.

    Case-insensitive substring matching:
      - contains ``to edit not found`` → ``"missing"``
      - any other non-empty BadRequest message (e.g. ``can't be edited``,
        ``not modified``) → ``"exists"``
      - ``None`` or empty/blank string → ``"unknown"``
    """
    if not message or not message.strip():
        return "unknown"
    if "to edit not found" in message.lower():
        return "missing"
    return "exists"


def mark_topic_missing(user_id: int, thread_id: int) -> None:
    """Record one MISSING strike for a topic (e.g. after 'message thread not found').

    Capped at 1 so a burst of failed sends alone cannot trigger cleanup before
    the next probe round confirms deletion.
    """
    key = (user_id, thread_id)
    if _missing_topic_strikes.get(key, 0) < 1:
        _missing_topic_strikes[key] = 1
        logger.debug(
            "Marked topic missing from send error (1/%d): user=%d thread=%d",
            TOPIC_MISSING_THRESHOLD,
            user_id,
            thread_id,
        )


def mark_topic_missing_by_chat(chat_id: int, thread_id: int) -> None:
    """Record a MISSING strike for any bound topic matching (chat_id, thread_id)."""
    for user_id, tid, _wid in list(session_manager.iter_thread_bindings()):
        if (
            tid == thread_id
            and session_manager.resolve_chat_id(user_id, tid) == chat_id
        ):
            mark_topic_missing(user_id, tid)


def clear_topic_probe_state(user_id: int, thread_id: int) -> None:
    """Clear in-memory probe strike counter for a topic."""
    _missing_topic_strikes.pop((user_id, thread_id), None)


async def update_status_message(
    bot: Bot,
    user_id: int,
    window_id: str,
    thread_id: int | None = None,
    skip_status: bool = False,
) -> None:
    """Poll terminal and check for interactive UIs and status updates.

    UI detection always happens regardless of skip_status. When skip_status=True,
    only UI detection runs (used when message queue is non-empty to avoid
    flooding the queue with status updates).

    Also detects permission prompt UIs (not triggered via JSONL) and enters
    interactive mode when found.
    """
    ws = session_manager.window_states.get(window_id)
    if ws and ws.suspended:
        clear_final_text_for_window(window_id)
        return

    w = await tmux_manager.find_window_by_id(window_id)
    if not w:
        clear_final_text_for_window(window_id)
        # Window gone, enqueue clear (unless skipping status)
        if not skip_status:
            await enqueue_status_update(
                bot, user_id, window_id, None, thread_id=thread_id
            )
        return

    pane_text = await tmux_manager.capture_pane(w.window_id)
    if not pane_text:
        # Transient capture failure - keep existing status message
        return

    interactive_window = get_interactive_window(user_id, thread_id)
    should_check_new_ui = True

    if interactive_window == window_id:
        # User is in interactive mode for THIS window
        if is_interactive_ui(pane_text):
            # Interactive UI still showing — skip status update (user is interacting)
            return
        # Interactive UI gone — clear interactive mode, fall through to status check.
        # Don't re-check for new UI this cycle (the old one just disappeared).
        await clear_interactive_msg(user_id, bot, thread_id)
        should_check_new_ui = False
    elif interactive_window is not None:
        # User is in interactive mode for a DIFFERENT window (window switched)
        # Clear stale interactive mode
        await clear_interactive_msg(user_id, bot, thread_id)

    # Check for permission prompt (interactive UI not triggered via JSONL)
    # ALWAYS check UI, regardless of skip_status
    if should_check_new_ui and is_interactive_ui(pane_text):
        logger.debug(
            "Interactive UI detected in polling (user=%d, window=%s, thread=%s)",
            user_id,
            window_id,
            thread_id,
        )
        await handle_interactive_ui(bot, user_id, window_id, thread_id)
        return

    # Deliver held messages once no interactive UI is open and Claude is ready
    if has_pending_messages(user_id, thread_id) and is_claude_ready(pane_text):
        await deliver_pending_messages(bot, user_id, window_id, thread_id)

    status_line = parse_status_line(pane_text)

    # Final-only mode: flush buffered assistant text once the window is idle
    # (no status spinner and ready input prompt) or past the 120s safety timeout.
    if config.final_only:
        buffered = get_buffered_final_text(user_id, window_id, thread_id)
        if buffered is not None:
            is_idle = (
                status_line is None
                and is_claude_ready(pane_text)
                and buffered.stop_reason != "tool_use"
            )
            if is_idle or is_final_text_expired(user_id, window_id, thread_id):
                await flush_final_text(bot, user_id, window_id, thread_id)

    # Normal status line check — skip if queue is non-empty
    if skip_status:
        return

    if status_line:
        await enqueue_status_update(
            bot,
            user_id,
            window_id,
            status_line,
            thread_id=thread_id,
        )
    # If no status line, keep existing status message (don't clear on transient state)


async def _cleanup_deleted_topic(
    bot: Bot, user_id: int, thread_id: int, wid: str
) -> None:
    """Clean up a confirmed-deleted topic: kill window, unbind, delete transcript."""
    # Capture session info before state removal
    ws = session_manager.window_states.get(wid)
    session_id = ws.session_id if ws else ""
    cwd = ws.cwd if ws else ""
    w = await tmux_manager.find_window_by_id(wid)
    if w:
        await tmux_manager.kill_window(w.window_id)
    session_manager.unbind_thread(user_id, thread_id)
    session_manager.remove_window_state(wid)
    pending_tool_tracker.clear_window(wid)
    await session_manager.remove_session_map_entry(wid)
    await clear_topic_state(user_id, thread_id, bot)
    if session_id:
        session_manager.delete_session_transcript(session_id, cwd)
    logger.info(
        "Topic deleted: %s window_id '%s' and unbound thread %d for user %d",
        "killed" if w else "cleaned up",
        wid,
        thread_id,
        user_id,
    )


async def _probe_topics(bot: Bot) -> None:
    """Probe all bound topics (including suspended) and clean up deleted ones."""
    bindings = list(session_manager.iter_thread_bindings())
    active_keys = {(uid, tid) for uid, tid, _ in bindings}
    for stale_key in list(_missing_topic_strikes):
        if stale_key not in active_keys:
            _missing_topic_strikes.pop(stale_key, None)

    for user_id, thread_id, wid in bindings:
        try:
            await bot.edit_message_reply_markup(
                chat_id=session_manager.resolve_chat_id(user_id, thread_id),
                message_id=thread_id,
            )
            result: ProbeResult = "exists"
        except BadRequest as e:
            result = classify_probe_error(str(e))
            if result == "unknown":
                logger.debug(
                    "Topic probe unknown BadRequest for %s: %s",
                    wid,
                    e,
                )
        except Exception as e:  # noqa: BLE001
            logger.debug(
                "Topic probe error for %s: %s",
                wid,
                e,
            )
            result = "unknown"

        key = (user_id, thread_id)
        if result == "exists":
            _missing_topic_strikes.pop(key, None)
            continue
        if result == "unknown":
            continue

        strikes = _missing_topic_strikes.get(key, 0) + 1
        if strikes < TOPIC_MISSING_THRESHOLD:
            _missing_topic_strikes[key] = strikes
            logger.debug(
                "Topic probe missing (%d/%d) for window_id '%s' (user=%d, thread=%d)",
                strikes,
                TOPIC_MISSING_THRESHOLD,
                wid,
                user_id,
                thread_id,
            )
            continue

        _missing_topic_strikes.pop(key, None)
        await _cleanup_deleted_topic(bot, user_id, thread_id, wid)


async def check_stuck_tool_notices(
    bot: Bot, now: float | None = None
) -> list[tuple[str, str]]:
    """Send 5-min / 30-min plain-text notices for windows stuck on a pending tool.

    Always sends notices even when ``CCBOT_QUIET_NOTICES`` is enabled.
    Returns a list of ``(window_id, notice_text)`` pairs that were sent.
    """
    sent: list[tuple[str, str]] = []
    bindings = list(session_manager.iter_thread_bindings())
    notices_by_wid: dict[str, str] = {}

    for user_id, thread_id, wid in bindings:
        ws = session_manager.window_states.get(wid)
        if ws and ws.suspended:
            continue
        if wid not in notices_by_wid:
            notice = pending_tool_tracker.collect_due_notice(wid, now=now)
            if notice is None:
                continue
            notices_by_wid[wid] = notice
        notice = notices_by_wid[wid]
        chat_id = session_manager.resolve_chat_id(user_id, thread_id)
        thread_kwargs: dict[str, int] = {}
        if thread_id is not None:
            thread_kwargs["message_thread_id"] = thread_id
        try:
            await bot.send_message(
                chat_id=chat_id,
                text=notice,
                link_preview_options=NO_LINK_PREVIEW,
                **thread_kwargs,  # type: ignore[arg-type]
            )
            sent.append((wid, notice))
        except Exception as e:  # noqa: BLE001
            report_thread_not_found(e, chat_id, thread_id, user_id=user_id)
            logger.warning("Failed to send stuck-tool notice for window %s: %s", wid, e)
    return sent


async def status_poll_loop(bot: Bot) -> None:
    """Background task to poll terminal status for all thread-bound windows."""
    logger.info("Status polling started (interval: %ss)", STATUS_POLL_INTERVAL)
    last_topic_check = 0.0
    while True:
        try:
            # Periodic topic existence probe
            now = time.monotonic()
            if now - last_topic_check >= TOPIC_CHECK_INTERVAL:
                last_topic_check = now
                await _probe_topics(bot)

            for user_id, thread_id, wid in list(session_manager.iter_thread_bindings()):
                try:
                    ws = session_manager.window_states.get(wid)
                    if ws and ws.suspended:
                        continue

                    # Clean up stale bindings (window no longer exists)
                    w = await tmux_manager.find_window_by_id(wid)
                    if not w:
                        # Re-check current binding after awaiting: another task may have
                        # auto-resumed this topic and rebound the thread to a new window.
                        if (
                            session_manager.get_window_for_thread(user_id, thread_id)
                            != wid
                        ):
                            continue
                        if ws and ws.session_id and ws.cwd:
                            # Window died externally, keep binding so next message auto-resumes
                            session_manager.suspend_window(wid)
                            pending_tool_tracker.clear_window(wid)
                            await session_manager.remove_session_map_entry(wid)
                            await clear_topic_state(user_id, thread_id, bot)
                            logger.info(
                                "Window %s gone but resumable (session=%s), "
                                "marked suspended: user=%d thread=%d",
                                wid,
                                ws.session_id,
                                user_id,
                                thread_id,
                            )
                            continue
                        session_manager.unbind_thread(user_id, thread_id)
                        session_manager.remove_window_state(wid)
                        pending_tool_tracker.clear_window(wid)
                        await clear_topic_state(user_id, thread_id, bot)
                        logger.info(
                            "Cleaned up stale binding: user=%d thread=%d window_id=%s",
                            user_id,
                            thread_id,
                            wid,
                        )
                        continue

                    # UI detection happens unconditionally in update_status_message.
                    # Status enqueue is skipped inside update_status_message when
                    # interactive UI is detected (returns early) or when queue is non-empty.
                    queue = get_message_queue(user_id)
                    skip_status = queue is not None and not queue.empty()

                    await update_status_message(
                        bot,
                        user_id,
                        wid,
                        thread_id=thread_id,
                        skip_status=skip_status,
                    )
                except Exception as e:
                    logger.debug(
                        f"Status update error for user {user_id} "
                        f"thread {thread_id}: {e}"
                    )

            await check_stuck_tool_notices(bot)
        except Exception as e:
            logger.error(f"Status poll loop error: {e}")

        await asyncio.sleep(STATUS_POLL_INTERVAL)
