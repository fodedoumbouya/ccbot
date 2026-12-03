"""Unified cleanup API for topic state.

Provides centralized cleanup functions that coordinate state cleanup across
all modules, preventing memory leaks when topics are deleted.

Functions:
  - clear_topic_state: Clean up all memory state for a specific topic
"""

from typing import Any

from telegram import Bot

from .interactive_ui import clear_interactive_msg, clear_pending_messages
from .message_queue import (
    clear_final_text_for_topic,
    clear_status_msg_info,
    clear_tool_msg_ids_for_topic,
)
from .message_sender import discard_ack_reactions


async def clear_topic_state(
    user_id: int,
    thread_id: int,
    bot: Bot | None = None,
    user_data: dict[str, Any] | None = None,
) -> None:
    """Clear all memory state associated with a topic.

    This should be called when:
      - A topic is closed or deleted
      - A thread binding becomes stale (window deleted externally)

    Cleans up:
      - _status_msg_info (status message tracking)
      - _tool_msg_ids (tool_use → message_id mapping)
      - _interactive_msgs and _interactive_mode (interactive UI state)
      - _pending_messages (messages held while an interactive prompt was open)
      - user_data pending state (_pending_thread_id, _pending_thread_text)
    """
    # Clear status message tracking
    clear_status_msg_info(user_id, thread_id)

    # Clear tool message ID tracking
    clear_tool_msg_ids_for_topic(user_id, thread_id)

    # Clear buffered final-only text
    clear_final_text_for_topic(user_id, thread_id)

    # Clear ack reaction tracking without API calls
    discard_ack_reactions(user_id, thread_id)

    # Clear interactive UI state (also deletes message from chat)
    await clear_interactive_msg(user_id, bot, thread_id)

    # Discard any held messages waiting on an interactive prompt
    clear_pending_messages(user_id, thread_id)

    # Clear topic existence probe strike counter
    from .status_polling import clear_topic_probe_state

    clear_topic_probe_state(user_id, thread_id)

    # Clear pending thread state from user_data
    if user_data is not None:
        if user_data.get("_pending_thread_id") == thread_id:
            user_data.pop("_pending_thread_id", None)
            user_data.pop("_pending_thread_text", None)
