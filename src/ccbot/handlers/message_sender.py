"""Safe message sending helpers with MarkdownV2 fallback.

Provides utility functions for sending Telegram messages with automatic
format conversion and fallback to plain text on failure.

Uses telegramify-markdown for MarkdownV2 formatting.

Functions:
  - send_with_fallback: Send with formatting → plain text fallback
  - send_photo: Photo sending (single or media group)
  - safe_reply: Reply with formatting, fallback to plain text
  - safe_edit: Edit message with formatting, fallback to plain text
  - safe_send: Send message with formatting, fallback to plain text
  - report_thread_not_found: Record a missing-topic strike on "message thread not found"
  - ack_message: Best-effort emoji reaction on accepted user messages
  - clear_ack_reactions: Remove ack reactions for a topic after answer delivery
  - discard_ack_reactions: Drop tracked ack message IDs without API calls

Rate limiting is handled globally by AIORateLimiter on the Application.
RetryAfter exceptions are re-raised so callers (queue worker) can handle them.
"""

import io
import logging
from typing import Any

from telegram import (
    Bot,
    InputMediaPhoto,
    LinkPreviewOptions,
    Message,
    ReactionTypeEmoji,
)
from telegram.error import BadRequest, RetryAfter

from ..config import config
from ..markdown_v2 import convert_markdown
from ..transcript_parser import TranscriptParser

logger = logging.getLogger(__name__)


def strip_sentinels(text: str) -> str:
    """Strip expandable quote sentinel markers for plain text fallback."""
    for s in (
        TranscriptParser.EXPANDABLE_QUOTE_START,
        TranscriptParser.EXPANDABLE_QUOTE_END,
    ):
        text = text.replace(s, "")
    return text


def _ensure_formatted(text: str) -> str:
    """Convert markdown to MarkdownV2."""
    return convert_markdown(text)


PARSE_MODE = "MarkdownV2"


# Disable link previews in all messages to reduce visual noise
NO_LINK_PREVIEW = LinkPreviewOptions(is_disabled=True)


def _is_thread_not_found_error(exc: BaseException) -> bool:
    """Return True if exc is a Telegram BadRequest indicating a missing topic."""
    return (
        isinstance(exc, BadRequest) and "message thread not found" in str(exc).lower()
    )


def report_thread_not_found(
    exc: BaseException,
    chat_id: int | None,
    thread_id: int | None,
    *,
    user_id: int | None = None,
) -> bool:
    """Mark a topic missing (1 strike) if exc is 'message thread not found'.

    Returns True when exc matched 'message thread not found', False otherwise.
    """
    if not _is_thread_not_found_error(exc):
        return False
    if isinstance(thread_id, int) and not isinstance(thread_id, bool):
        from .status_polling import mark_topic_missing, mark_topic_missing_by_chat

        if isinstance(user_id, int) and not isinstance(user_id, bool):
            mark_topic_missing(user_id, thread_id)
        elif isinstance(chat_id, int) and not isinstance(chat_id, bool):
            mark_topic_missing_by_chat(chat_id, thread_id)
    return True


async def send_with_fallback(
    bot: Bot,
    chat_id: int,
    text: str,
    **kwargs: Any,
) -> Message | None:
    """Send message with MarkdownV2, falling back to plain text on failure.

    Returns the sent Message on success, None on failure.
    RetryAfter is re-raised for caller handling.
    """
    kwargs.setdefault("link_preview_options", NO_LINK_PREVIEW)
    thread_id = kwargs.get("message_thread_id")
    try:
        return await bot.send_message(
            chat_id=chat_id,
            text=_ensure_formatted(text),
            parse_mode=PARSE_MODE,
            **kwargs,
        )
    except RetryAfter:
        raise
    except Exception as e:
        if report_thread_not_found(e, chat_id, thread_id):
            logger.error(f"Failed to send message to {chat_id}: {e}")
            return None
        try:
            return await bot.send_message(
                chat_id=chat_id, text=strip_sentinels(text), **kwargs
            )
        except RetryAfter:
            raise
        except Exception as e2:
            report_thread_not_found(e2, chat_id, thread_id)
            logger.error(f"Failed to send message to {chat_id}: {e2}")
            return None


async def send_photo(
    bot: Bot,
    chat_id: int,
    image_data: list[tuple[str, bytes]],
    **kwargs: Any,
) -> None:
    """Send photo(s) to chat. Sends as media group if multiple images.

    Rate limiting is handled globally by AIORateLimiter on the Application.

    Args:
        bot: Telegram Bot instance
        chat_id: Target chat ID
        image_data: List of (media_type, raw_bytes) tuples
        **kwargs: Extra kwargs passed to send_photo/send_media_group
    """
    if not image_data:
        return
    try:
        if len(image_data) == 1:
            _media_type, raw_bytes = image_data[0]
            await bot.send_photo(
                chat_id=chat_id,
                photo=io.BytesIO(raw_bytes),
                **kwargs,
            )
        else:
            media = [
                InputMediaPhoto(media=io.BytesIO(raw_bytes))
                for _media_type, raw_bytes in image_data
            ]
            await bot.send_media_group(
                chat_id=chat_id,
                media=media,
                **kwargs,
            )
    except RetryAfter:
        raise
    except Exception as e:
        report_thread_not_found(e, chat_id, kwargs.get("message_thread_id"))
        logger.error("Failed to send photo to %d: %s", chat_id, e)


async def safe_reply(message: Message, text: str, **kwargs: Any) -> Message:
    """Reply with formatting, falling back to plain text on failure."""
    kwargs.setdefault("link_preview_options", NO_LINK_PREVIEW)
    chat_id = getattr(message, "chat_id", None)
    thread_id = kwargs.get(
        "message_thread_id", getattr(message, "message_thread_id", None)
    )
    from_user = getattr(message, "from_user", None)
    user_id = getattr(from_user, "id", None)
    try:
        return await message.reply_text(
            _ensure_formatted(text),
            parse_mode=PARSE_MODE,
            **kwargs,
        )
    except RetryAfter:
        raise
    except Exception as e:
        if report_thread_not_found(e, chat_id, thread_id, user_id=user_id):
            logger.error(f"Failed to reply: {e}")
            raise
        try:
            return await message.reply_text(strip_sentinels(text), **kwargs)
        except RetryAfter:
            raise
        except Exception as e2:
            report_thread_not_found(e2, chat_id, thread_id, user_id=user_id)
            logger.error(f"Failed to reply: {e2}")
            raise


async def safe_edit(target: Any, text: str, **kwargs: Any) -> None:
    """Edit message with formatting, falling back to plain text on failure."""
    kwargs.setdefault("link_preview_options", NO_LINK_PREVIEW)
    try:
        await target.edit_message_text(
            _ensure_formatted(text),
            parse_mode=PARSE_MODE,
            **kwargs,
        )
    except RetryAfter:
        raise
    except Exception:
        try:
            await target.edit_message_text(strip_sentinels(text), **kwargs)
        except RetryAfter:
            raise
        except Exception as e:
            logger.error("Failed to edit message: %s", e)


async def safe_send(
    bot: Bot,
    chat_id: int,
    text: str,
    message_thread_id: int | None = None,
    **kwargs: Any,
) -> None:
    """Send message with formatting, falling back to plain text on failure."""
    kwargs.setdefault("link_preview_options", NO_LINK_PREVIEW)
    if message_thread_id is not None:
        kwargs.setdefault("message_thread_id", message_thread_id)
    effective_thread_id = kwargs.get("message_thread_id")
    try:
        await bot.send_message(
            chat_id=chat_id,
            text=_ensure_formatted(text),
            parse_mode=PARSE_MODE,
            **kwargs,
        )
    except RetryAfter:
        raise
    except Exception as e:
        if report_thread_not_found(e, chat_id, effective_thread_id):
            logger.error(f"Failed to send message to {chat_id}: {e}")
            return
        try:
            await bot.send_message(
                chat_id=chat_id, text=strip_sentinels(text), **kwargs
            )
        except RetryAfter:
            raise
        except Exception as e2:
            report_thread_not_found(e2, chat_id, effective_thread_id)
            logger.error(f"Failed to send message to {chat_id}: {e2}")


# Per-topic acknowledged user message IDs: (user_id, thread_id_or_0) -> [message_id, ...]
_acked_msg_ids: dict[tuple[int, int], list[int]] = {}


def _normalize_thread_id(thread_id: int | None) -> int:
    """Normalize Telegram thread_id (None or General topic 1 -> 0)."""
    if not isinstance(thread_id, int) or isinstance(thread_id, bool) or thread_id == 1:
        return 0
    return thread_id


def _record_acked_message(message: Message) -> None:
    """Record a successfully acked message ID under its (user_id, thread_id) topic."""
    from_user = getattr(message, "from_user", None)
    user_id = getattr(from_user, "id", None)
    message_id = getattr(message, "message_id", None)
    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or not isinstance(message_id, int)
        or isinstance(message_id, bool)
    ):
        return
    tid = _normalize_thread_id(getattr(message, "message_thread_id", None))
    ids = _acked_msg_ids.setdefault((user_id, tid), [])
    if message_id not in ids:
        ids.append(message_id)


async def ack_message(message: Message) -> None:
    """React to an incoming user message with the configured emoji (best-effort)."""
    emoji = config.ack_reaction
    if not emoji:
        return
    try:
        await message.set_reaction(ReactionTypeEmoji(emoji))
    except Exception as e:  # noqa: BLE001
        logger.debug("Failed to set ack reaction %r: %s", emoji, e)
        return
    _record_acked_message(message)


async def clear_ack_reactions(
    bot: Bot,
    chat_id: int,
    user_id: int,
    thread_id: int | None = None,
) -> None:
    """Remove ack reactions from all recorded messages for a topic (best-effort)."""
    tid = _normalize_thread_id(thread_id)
    msg_ids = _acked_msg_ids.pop((user_id, tid), None)
    if not msg_ids:
        return
    for msg_id in msg_ids:
        try:
            await bot.set_message_reaction(
                chat_id=chat_id,
                message_id=msg_id,
                reaction=[],
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(
                "Failed to clear ack reaction on msg %d (chat=%d): %s",
                msg_id,
                chat_id,
                e,
            )


def discard_ack_reactions(user_id: int, thread_id: int | None = None) -> None:
    """Discard tracked ack message IDs for a topic without Telegram API calls."""
    tid = _normalize_thread_id(thread_id)
    _acked_msg_ids.pop((user_id, tid), None)
