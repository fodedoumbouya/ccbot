"""Interactive UI handling for Claude Code prompts.

Handles interactive terminal UIs displayed by Claude Code:
  - AskUserQuestion: Multi-choice question prompts
  - ExitPlanMode: Plan mode exit confirmation
  - Permission Prompt: Tool permission requests
  - RestoreCheckpoint: Checkpoint restoration selection

Provides:
  - Approve/Deny quick buttons with collapsible navigation keyboard
  - Keyboard navigation (up/down/left/right/enter/esc)
  - Terminal capture and display
  - Interactive mode tracking per user and thread
  - Per-topic pending-message holder while an interactive prompt is open

State dicts are keyed by (user_id, thread_id_or_0) for Telegram topic support.
"""

import logging

from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest, TelegramError

from ..pending_tools import pending_tool_tracker
from ..session import session_manager
from ..terminal_parser import (
    PromptOption,
    extract_interactive_content,
    is_interactive_ui,
    parse_numbered_options,
)
from ..tmux_manager import tmux_manager
from .callback_data import (
    CB_ASK_APPROVE,
    CB_ASK_DENY,
    CB_ASK_DOWN,
    CB_ASK_ENTER,
    CB_ASK_ESC,
    CB_ASK_LEFT,
    CB_ASK_MORE,
    CB_ASK_OPTION,
    CB_ASK_REFRESH,
    CB_ASK_RIGHT,
    CB_ASK_SPACE,
    CB_ASK_TAB,
    CB_ASK_UP,
)
from .message_queue import clear_final_text_for_window, flush_final_text
from .message_sender import NO_LINK_PREVIEW, report_thread_not_found

logger = logging.getLogger(__name__)

# Tool names that trigger interactive UI via JSONL (terminal capture + inline keyboard)
INTERACTIVE_TOOL_NAMES = frozenset({"AskUserQuestion", "ExitPlanMode"})

# UI pattern names that get simple Approve / Deny buttons with collapsible navigation
APPROVE_DENY_UI_NAMES = frozenset({"TrustFolder", "PermissionPrompt", "BashApproval"})

# Track interactive UI message IDs: (user_id, thread_id_or_0) -> message_id
_interactive_msgs: dict[tuple[int, int], int] = {}

# Track interactive mode: (user_id, thread_id_or_0) -> window_id
_interactive_mode: dict[tuple[int, int], str] = {}

# Track whether "More" navigation rows are expanded: (user_id, thread_id_or_0) -> bool
_interactive_expanded: dict[tuple[int, int], bool] = {}

# Per-topic held messages while an interactive prompt is open: (user_id, thread_id_or_0) -> texts
_pending_messages: dict[tuple[int, int], list[str]] = {}

# Track topics where user selected a free-text AskUserQuestion option ("Type something else" / "Other"):
# (user_id, thread_id_or_0) -> window_id
_awaiting_free_text: dict[tuple[int, int], str] = {}

# Max characters of option title shown in AskUserQuestion inline button labels
_OPTION_TITLE_MAX_LEN = 30


def get_interactive_window(user_id: int, thread_id: int | None = None) -> str | None:
    """Get the window_id for user's interactive mode."""
    return _interactive_mode.get((user_id, thread_id or 0))


def set_interactive_mode(
    user_id: int,
    window_id: str,
    thread_id: int | None = None,
) -> None:
    """Set interactive mode for a user."""
    logger.debug(
        "Set interactive mode: user=%d, window_id=%s, thread=%s",
        user_id,
        window_id,
        thread_id,
    )
    _interactive_mode[(user_id, thread_id or 0)] = window_id


def clear_interactive_mode(user_id: int, thread_id: int | None = None) -> None:
    """Clear interactive mode for a user (without deleting message)."""
    logger.debug("Clear interactive mode: user=%d, thread=%s", user_id, thread_id)
    ikey = (user_id, thread_id or 0)
    _interactive_mode.pop(ikey, None)
    _interactive_expanded.pop(ikey, None)
    _awaiting_free_text.pop(ikey, None)


def set_awaiting_free_text(
    user_id: int,
    window_id: str,
    thread_id: int | None = None,
) -> None:
    """Mark a topic as awaiting free-text input after selecting 'Type something else'."""
    _awaiting_free_text[(user_id, thread_id or 0)] = window_id


def is_awaiting_free_text(
    user_id: int,
    window_id: str,
    thread_id: int | None = None,
) -> bool:
    """Return True if the topic selected a free-text option for *window_id*."""
    return _awaiting_free_text.get((user_id, thread_id or 0)) == window_id


def clear_awaiting_free_text(user_id: int, thread_id: int | None = None) -> None:
    """Clear free-text waiting state for a topic."""
    _awaiting_free_text.pop((user_id, thread_id or 0), None)


def get_interactive_msg_id(user_id: int, thread_id: int | None = None) -> int | None:
    """Get the interactive message ID for a user."""
    return _interactive_msgs.get((user_id, thread_id or 0))


def is_interactive_expanded(user_id: int, thread_id: int | None = None) -> bool:
    """Return whether the 'More' navigation rows are expanded for a topic."""
    return _interactive_expanded.get((user_id, thread_id or 0), False)


def toggle_interactive_expanded(user_id: int, thread_id: int | None = None) -> bool:
    """Toggle the 'More' navigation rows for a topic and return the new state."""
    ikey = (user_id, thread_id or 0)
    new_state = not _interactive_expanded.get(ikey, False)
    if new_state:
        _interactive_expanded[ikey] = True
    else:
        _interactive_expanded.pop(ikey, None)
    return new_state


def hold_pending_message(user_id: int, thread_id: int | None, text: str) -> bool:
    """Append *text* to the topic's pending-message holder.

    Returns True if this is the first held message for this topic (so the
    caller can notify the user once), False if messages were already held.
    """
    ikey = (user_id, thread_id or 0)
    bucket = _pending_messages.get(ikey)
    if not bucket:
        _pending_messages[ikey] = [text]
        return True
    bucket.append(text)
    return False


def has_pending_messages(user_id: int, thread_id: int | None = None) -> bool:
    """Return True if the topic has any held messages waiting to be sent."""
    return bool(_pending_messages.get((user_id, thread_id or 0)))


def get_pending_messages(user_id: int, thread_id: int | None = None) -> list[str]:
    """Return a copy of the held messages for a topic in FIFO order."""
    return list(_pending_messages.get((user_id, thread_id or 0), ()))


def pop_pending_messages(user_id: int, thread_id: int | None = None) -> list[str]:
    """Pop and return all held messages for a topic in FIFO order."""
    return _pending_messages.pop((user_id, thread_id or 0), [])


def requeue_pending_messages_front(
    user_id: int, thread_id: int | None, texts: list[str]
) -> None:
    """Prepend *texts* ahead of any messages currently held for a topic."""
    if not texts:
        return
    ikey = (user_id, thread_id or 0)
    existing = _pending_messages.get(ikey, [])
    _pending_messages[ikey] = [*texts, *existing]


def clear_pending_messages(user_id: int, thread_id: int | None = None) -> None:
    """Discard any held messages for a topic."""
    _pending_messages.pop((user_id, thread_id or 0), None)


def _format_option_button_label(number: int, title: str) -> str:
    """Format an inline button label: '<n>. <first ~30 chars of title>'."""
    clean = title.strip()
    if len(clean) > _OPTION_TITLE_MAX_LEN:
        clean = clean[: _OPTION_TITLE_MAX_LEN - 1].rstrip() + "…"
    return f"{number}. {clean}"


def _build_interactive_keyboard(
    window_id: str,
    ui_name: str = "",
    *,
    expanded: bool = False,
    options: list[PromptOption] | None = None,
) -> InlineKeyboardMarkup:
    """Build keyboard for interactive UI navigation.

    ``ui_name`` controls the layout:
      - ``AskUserQuestion`` with numbered ``options`` gets one button per
        option and a ``⋯ More`` toggle that collapses/expands navigation rows.
      - ``TrustFolder``, ``PermissionPrompt``, ``BashApproval`` get top-row
        ``✅ Approve`` / ``❌ Deny`` buttons and a ``⋯ More`` toggle that
        collapses/expands the full navigation keyboard below them.
      - ``RestoreCheckpoint`` omits ←/→ keys since only vertical selection is
        needed.
    """
    rows: list[list[InlineKeyboardButton]] = []

    if ui_name == "AskUserQuestion" and options:
        for opt in options:
            rows.append(
                [
                    InlineKeyboardButton(
                        _format_option_button_label(opt.number, opt.title),
                        callback_data=f"{CB_ASK_OPTION}{opt.number}:{window_id}"[:64],
                    )
                ]
            )
        rows.append(
            [
                InlineKeyboardButton(
                    "⋯ Less" if expanded else "⋯ More",
                    callback_data=f"{CB_ASK_MORE}{window_id}"[:64],
                ),
            ]
        )
        if not expanded:
            return InlineKeyboardMarkup(rows)

    elif ui_name in APPROVE_DENY_UI_NAMES:
        rows.append(
            [
                InlineKeyboardButton(
                    "✅ Approve",
                    callback_data=f"{CB_ASK_APPROVE}{window_id}"[:64],
                ),
                InlineKeyboardButton(
                    "❌ Deny",
                    callback_data=f"{CB_ASK_DENY}{window_id}"[:64],
                ),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(
                    "⋯ Less" if expanded else "⋯ More",
                    callback_data=f"{CB_ASK_MORE}{window_id}"[:64],
                ),
            ]
        )
        if not expanded:
            return InlineKeyboardMarkup(rows)

    vertical_only = ui_name == "RestoreCheckpoint"

    # Navigation row 1: directional keys
    rows.append(
        [
            InlineKeyboardButton(
                "␣ Space", callback_data=f"{CB_ASK_SPACE}{window_id}"[:64]
            ),
            InlineKeyboardButton("↑", callback_data=f"{CB_ASK_UP}{window_id}"[:64]),
            InlineKeyboardButton(
                "⇥ Tab", callback_data=f"{CB_ASK_TAB}{window_id}"[:64]
            ),
        ]
    )
    if vertical_only:
        rows.append(
            [
                InlineKeyboardButton(
                    "↓", callback_data=f"{CB_ASK_DOWN}{window_id}"[:64]
                ),
            ]
        )
    else:
        rows.append(
            [
                InlineKeyboardButton(
                    "←", callback_data=f"{CB_ASK_LEFT}{window_id}"[:64]
                ),
                InlineKeyboardButton(
                    "↓", callback_data=f"{CB_ASK_DOWN}{window_id}"[:64]
                ),
                InlineKeyboardButton(
                    "→", callback_data=f"{CB_ASK_RIGHT}{window_id}"[:64]
                ),
            ]
        )
    # Navigation row 2: action keys
    rows.append(
        [
            InlineKeyboardButton(
                "⎋ Esc", callback_data=f"{CB_ASK_ESC}{window_id}"[:64]
            ),
            InlineKeyboardButton(
                "🔄", callback_data=f"{CB_ASK_REFRESH}{window_id}"[:64]
            ),
            InlineKeyboardButton(
                "⏎ Enter", callback_data=f"{CB_ASK_ENTER}{window_id}"[:64]
            ),
        ]
    )
    return InlineKeyboardMarkup(rows)


async def handle_interactive_ui(
    bot: Bot,
    user_id: int,
    window_id: str,
    thread_id: int | None = None,
) -> bool:
    """Capture terminal and send interactive UI content to user.

    Handles AskUserQuestion, ExitPlanMode, Permission Prompt, and
    RestoreCheckpoint UIs. Returns True if UI was detected and sent,
    False otherwise.
    """
    ikey = (user_id, thread_id or 0)
    chat_id = session_manager.resolve_chat_id(user_id, thread_id)
    w = await tmux_manager.find_window_by_id(window_id)
    if not w:
        return False

    # Capture plain text (no ANSI colors)
    pane_text = await tmux_manager.capture_pane(w.window_id)
    if not pane_text:
        logger.debug("No pane text captured for window_id %s", window_id)
        return False

    # Quick check if it looks like an interactive UI
    if not is_interactive_ui(pane_text):
        logger.debug(
            "No interactive UI detected in window_id %s (last 3 lines: %s)",
            window_id,
            pane_text.strip().split("\n")[-3:],
        )
        return False

    # Extract content between separators
    content = extract_interactive_content(pane_text)
    if not content:
        return False

    # Flush any buffered final-only text (e.g. question text) before showing UI
    await flush_final_text(bot, user_id, window_id, thread_id, wait_for_delivery=True)

    # Build message with navigation keyboard
    options = (
        parse_numbered_options(pane_text) if content.name == "AskUserQuestion" else None
    )
    keyboard = _build_interactive_keyboard(
        window_id,
        ui_name=content.name,
        expanded=_interactive_expanded.get(ikey, False),
        options=options,
    )

    # Send as plain text (no markdown conversion)
    text = content.content

    # Build thread kwargs for send_message
    thread_kwargs: dict[str, int] = {}
    if thread_id is not None:
        thread_kwargs["message_thread_id"] = thread_id

    # Check if we have an existing interactive message to edit
    existing_msg_id = _interactive_msgs.get(ikey)
    if existing_msg_id:
        try:
            await bot.edit_message_text(
                chat_id=chat_id,
                message_id=existing_msg_id,
                text=text,
                reply_markup=keyboard,
                link_preview_options=NO_LINK_PREVIEW,
            )
            _interactive_mode[ikey] = window_id
            return True
        except BadRequest as e:
            if "Message is not modified" in str(e):
                # Content unchanged — keep existing message as-is
                _interactive_mode[ikey] = window_id
                return True
            # Other edit failure — fall through to send new message,
            # but keep old message until replacement succeeds
            logger.debug(
                "Edit failed for interactive msg %s: %s, sending new",
                existing_msg_id,
                e,
            )
        except Exception as e:
            logger.debug(
                "Edit failed for interactive msg %s: %s, sending new",
                existing_msg_id,
                e,
            )

    # Send new message (plain text — terminal content is not markdown)
    logger.info(
        "Sending interactive UI to user %d for window_id %s", user_id, window_id
    )
    try:
        sent = await bot.send_message(
            chat_id=chat_id,
            text=text,
            reply_markup=keyboard,
            link_preview_options=NO_LINK_PREVIEW,
            **thread_kwargs,  # type: ignore[arg-type]
        )
    except Exception as e:
        report_thread_not_found(e, chat_id, thread_id, user_id=user_id)
        logger.error("Failed to send interactive UI: %s", e)
        return False
    if sent:
        _interactive_msgs[ikey] = sent.message_id
        _interactive_mode[ikey] = window_id
        # New message sent successfully — now safe to delete the old one
        if existing_msg_id:
            try:
                await bot.delete_message(chat_id=chat_id, message_id=existing_msg_id)
            except Exception:
                pass  # Old message may already be gone
        return True
    return False


async def clear_interactive_msg(
    user_id: int,
    bot: Bot | None = None,
    thread_id: int | None = None,
) -> None:
    """Clear tracked interactive message, delete from chat, and exit interactive mode."""
    ikey = (user_id, thread_id or 0)
    msg_id = _interactive_msgs.pop(ikey, None)
    _interactive_mode.pop(ikey, None)
    _interactive_expanded.pop(ikey, None)
    _awaiting_free_text.pop(ikey, None)
    logger.debug(
        "Clear interactive msg: user=%d, thread=%s, msg_id=%s",
        user_id,
        thread_id,
        msg_id,
    )
    if bot and msg_id:
        chat_id = session_manager.resolve_chat_id(user_id, thread_id)
        try:
            await bot.delete_message(chat_id=chat_id, message_id=msg_id)
        except Exception:
            pass  # Message may already be deleted or too old


async def deliver_pending_messages(
    bot: Bot,
    user_id: int,
    window_id: str,
    thread_id: int | None = None,
) -> int:
    """Deliver held messages for a topic in FIFO order.

    Returns the number of messages successfully delivered.  If a new
    interactive UI appears between messages, any remaining messages are
    placed back at the front of the holder and the UI is shown.
    """
    held = pop_pending_messages(user_id, thread_id)
    if not held:
        return 0

    delivered = 0
    for idx, pending_text in enumerate(held):
        if idx > 0:
            pane_now = await tmux_manager.capture_pane(window_id)
            if pane_now and is_interactive_ui(pane_now):
                requeue_pending_messages_front(user_id, thread_id, held[idx:])
                await handle_interactive_ui(bot, user_id, window_id, thread_id)
                break
        ok, err = await session_manager.send_to_window(window_id, pending_text)
        if ok:
            delivered += 1
            if pending_text.strip().lower() == "/clear":
                session_manager.clear_window_session(window_id)
                clear_final_text_for_window(window_id)
                pending_tool_tracker.clear_window(window_id)
        else:
            logger.warning(
                "Failed to deliver held message to window %s: %s",
                window_id,
                err,
            )
            chat_id = session_manager.resolve_chat_id(user_id, thread_id)
            thread_kwargs: dict[str, int] = {}
            if thread_id is not None:
                thread_kwargs["message_thread_id"] = thread_id
            try:
                await bot.send_message(
                    chat_id=chat_id,
                    text=f"❌ Failed to send held message: {err}",
                    link_preview_options=NO_LINK_PREVIEW,
                    **thread_kwargs,  # type: ignore[arg-type]
                )
            except TelegramError as e:
                report_thread_not_found(e, chat_id, thread_id, user_id=user_id)
                logger.warning("Failed to notify user of held delivery error: %s", e)
    return delivered
