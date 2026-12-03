"""Tests for ack_message helper, ack reaction clearing, and handler wiring.

Covers:
  - Setting and recording ack reactions per topic
  - Clearing recorded reactions when Claude's answer text is sent
  - Topic isolation and swallowing Telegram API failures on clear
  - Keeping reactions on non-answer content and interactive UI
  - Silently discarding tracked IDs on topic cleanup and window suspend
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import ReactionTypeEmoji

from ccbot.handlers import cleanup, message_queue, message_sender
from ccbot.handlers.message_queue import (
    MessageTask,
    _merge_content_tasks,
    _process_content_task,
)
from ccbot.handlers.message_sender import (
    ack_message,
    clear_ack_reactions,
    discard_ack_reactions,
)


@pytest.fixture(autouse=True)
def _reset_ack_state():
    """Keep per-topic ack state isolated across tests."""
    message_sender._acked_msg_ids.clear()
    message_queue._status_msg_info.clear()
    yield
    message_sender._acked_msg_ids.clear()
    message_queue._status_msg_info.clear()


class TestAckMessageHelper:
    @pytest.mark.asyncio
    async def test_sets_configured_reaction(self, monkeypatch):
        """ack_message calls message.set_reaction with ReactionTypeEmoji(config.ack_reaction)."""
        from ccbot.handlers import message_sender

        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        msg = MagicMock()
        msg.set_reaction = AsyncMock()

        await ack_message(msg)

        msg.set_reaction.assert_awaited_once_with(ReactionTypeEmoji("👀"))

    @pytest.mark.asyncio
    async def test_sets_custom_reaction(self, monkeypatch):
        """ack_message respects a custom emoji from config."""
        from ccbot.handlers import message_sender

        monkeypatch.setattr(message_sender.config, "ack_reaction", "👍")
        msg = MagicMock()
        msg.set_reaction = AsyncMock()

        await ack_message(msg)

        msg.set_reaction.assert_awaited_once_with(ReactionTypeEmoji("👍"))

    @pytest.mark.asyncio
    async def test_failure_is_swallowed_and_logged_at_debug(self, monkeypatch, caplog):
        """ack_message catches any exception and logs at DEBUG without raising."""
        from ccbot.handlers import message_sender

        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        msg = MagicMock()
        msg.set_reaction = AsyncMock(side_effect=RuntimeError("reactions disabled"))

        with caplog.at_level(logging.DEBUG, logger="ccbot.handlers.message_sender"):
            await ack_message(msg)

        msg.set_reaction.assert_awaited_once()
        assert any(
            rec.levelno == logging.DEBUG and "reactions disabled" in rec.getMessage()
            for rec in caplog.records
        )

    @pytest.mark.asyncio
    async def test_disabled_when_empty(self, monkeypatch):
        """ack_message is a no-op when config.ack_reaction is empty."""
        from ccbot.handlers import message_sender

        monkeypatch.setattr(message_sender.config, "ack_reaction", "")
        msg = MagicMock()
        msg.set_reaction = AsyncMock()

        await ack_message(msg)

        msg.set_reaction.assert_not_awaited()


def _make_topic_update(
    *,
    user_id: int = 1,
    thread_id: int = 42,
    text: str | None = "hello",
    has_photo: bool = False,
    has_voice: bool = False,
) -> MagicMock:
    update = MagicMock()
    update.effective_user = MagicMock()
    update.effective_user.id = user_id
    update.effective_chat = MagicMock()
    update.effective_chat.type = "supergroup"
    update.effective_chat.id = 100
    msg = MagicMock()
    msg.text = text
    msg.message_thread_id = thread_id
    msg.chat = MagicMock()
    msg.chat.type = "supergroup"
    msg.chat.id = 100
    msg.chat.send_action = AsyncMock()
    msg.set_reaction = AsyncMock()
    msg.caption = None
    msg.photo = [MagicMock()] if has_photo else []
    msg.voice = MagicMock() if has_voice else None
    update.message = msg
    return update


def _make_context() -> MagicMock:
    context = MagicMock()
    context.bot = AsyncMock()
    context.user_data = {}
    return context


class TestHandlerAckReaction:
    @pytest.mark.asyncio
    async def test_text_handler_acks_allowed_topic_message(self):
        update = _make_topic_update(text="hi")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.ack_message", new_callable=AsyncMock) as mock_ack,
            patch("ccbot.bot.session_manager") as mock_sm,
            patch(
                "ccbot.bot._ensure_window_or_resume",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
        ):
            mock_sm.get_window_for_thread.return_value = "@1"

            from ccbot.bot import text_handler

            await text_handler(update, context)

            mock_ack.assert_awaited_once_with(update.message)

    @pytest.mark.asyncio
    async def test_text_handler_does_not_ack_disallowed_user(self):
        update = _make_topic_update(text="hi")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=False),
            patch("ccbot.bot.ack_message", new_callable=AsyncMock) as mock_ack,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock),
        ):
            from ccbot.bot import text_handler

            await text_handler(update, context)

            mock_ack.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_forward_command_handler_acks_accepted_command(self):
        update = _make_topic_update(text="/cost")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.ack_message", new_callable=AsyncMock) as mock_ack,
            patch("ccbot.bot.session_manager") as mock_sm,
            patch(
                "ccbot.bot._ensure_window_or_resume",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
        ):
            mock_sm.resolve_window_for_thread.return_value = "@1"

            from ccbot.bot import forward_command_handler

            await forward_command_handler(update, context)

            mock_ack.assert_awaited_once_with(update.message)

    @pytest.mark.asyncio
    async def test_photo_handler_acks_accepted_photo(self):
        update = _make_topic_update(text=None, has_photo=True)
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.ack_message", new_callable=AsyncMock) as mock_ack,
            patch("ccbot.bot.session_manager") as mock_sm,
            patch(
                "ccbot.bot._ensure_window_or_resume",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
        ):
            mock_sm.get_window_for_thread.return_value = "@1"

            from ccbot.bot import photo_handler

            await photo_handler(update, context)

            mock_ack.assert_awaited_once_with(update.message)

    @pytest.mark.asyncio
    async def test_voice_handler_acks_accepted_voice(self, monkeypatch):
        from ccbot import bot as bot_module

        monkeypatch.setattr(bot_module.config, "openai_api_key", "sk-test")
        update = _make_topic_update(text=None, has_voice=True)
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.ack_message", new_callable=AsyncMock) as mock_ack,
            patch("ccbot.bot.session_manager") as mock_sm,
            patch(
                "ccbot.bot._ensure_window_or_resume",
                new_callable=AsyncMock,
                return_value=(None, False),
            ),
        ):
            mock_sm.get_window_for_thread.return_value = "@1"

            from ccbot.bot import voice_handler

            await voice_handler(update, context)

            mock_ack.assert_awaited_once_with(update.message)


def _make_ack_msg(
    *,
    user_id: int = 1,
    thread_id: int | None = 42,
    message_id: int = 100,
    chat_id: int = -1001,
) -> MagicMock:
    msg = MagicMock()
    msg.from_user = MagicMock()
    msg.from_user.id = user_id
    msg.message_thread_id = thread_id
    msg.message_id = message_id
    msg.chat = MagicMock()
    msg.chat.id = chat_id
    msg.chat_id = chat_id
    msg.set_reaction = AsyncMock()
    return msg


class TestAckReactionClearing:
    @pytest.mark.asyncio
    async def test_ack_records_message_ids_on_success_only(self, monkeypatch):
        """Successful ack_message calls record IDs; failures and disabled config do not."""
        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        msg1 = _make_ack_msg(user_id=1, thread_id=42, message_id=101)
        msg2 = _make_ack_msg(user_id=1, thread_id=42, message_id=102)
        msg_fail = _make_ack_msg(user_id=1, thread_id=42, message_id=103)
        msg_fail.set_reaction = AsyncMock(side_effect=RuntimeError("nope"))

        await ack_message(msg1)
        await ack_message(msg2)
        await ack_message(msg_fail)

        assert message_sender._acked_msg_ids[(1, 42)] == [101, 102]

        # Disabled config does not record
        monkeypatch.setattr(message_sender.config, "ack_reaction", "")
        msg_off = _make_ack_msg(user_id=1, thread_id=42, message_id=104)
        await ack_message(msg_off)
        assert message_sender._acked_msg_ids[(1, 42)] == [101, 102]

    @pytest.mark.asyncio
    async def test_sending_answer_clears_reactions_for_that_topic_only(
        self, monkeypatch
    ):
        """Delivering answer text clears ack reactions only for that topic."""
        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        monkeypatch.setattr(message_queue.config, "show_status", False)

        await ack_message(_make_ack_msg(user_id=1, thread_id=42, message_id=201))
        await ack_message(_make_ack_msg(user_id=1, thread_id=42, message_id=202))
        await ack_message(_make_ack_msg(user_id=1, thread_id=99, message_id=301))

        bot = AsyncMock()
        sent_msg = MagicMock()
        sent_msg.message_id = 555

        task = MessageTask(
            task_type="content",
            window_id="@1",
            parts=["Here is the answer."],
            content_type="text",
            role="assistant",
            thread_id=42,
        )

        with (
            patch(
                "ccbot.handlers.message_queue.session_manager.resolve_chat_id",
                return_value=-1001,
            ),
            patch(
                "ccbot.handlers.message_queue.send_with_fallback",
                new_callable=AsyncMock,
                return_value=sent_msg,
            ),
        ):
            await _process_content_task(bot, user_id=1, task=task)

        assert bot.set_message_reaction.await_count == 2
        bot.set_message_reaction.assert_any_await(
            chat_id=-1001, message_id=201, reaction=[]
        )
        bot.set_message_reaction.assert_any_await(
            chat_id=-1001, message_id=202, reaction=[]
        )
        # Topic 42 cleared, topic 99 untouched
        assert (1, 42) not in message_sender._acked_msg_ids
        assert message_sender._acked_msg_ids[(1, 99)] == [301]

    @pytest.mark.asyncio
    async def test_non_answer_content_keeps_reactions(self, monkeypatch):
        """tool_use, thinking, and echoed user text do not clear ack reactions."""
        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        monkeypatch.setattr(message_queue.config, "show_status", False)

        await ack_message(_make_ack_msg(user_id=1, thread_id=42, message_id=401))

        bot = AsyncMock()
        sent_msg = MagicMock()
        sent_msg.message_id = 600

        non_answer_tasks = [
            MessageTask(
                task_type="content",
                window_id="@1",
                parts=["Reading file"],
                content_type="tool_use",
                tool_use_id="tu_1",
                role="assistant",
                thread_id=42,
            ),
            MessageTask(
                task_type="content",
                window_id="@1",
                parts=["∴ Thinking…"],
                content_type="thinking",
                role="assistant",
                thread_id=42,
            ),
            MessageTask(
                task_type="content",
                window_id="@1",
                parts=["👤 hello"],
                content_type="text",
                role="user",
                thread_id=42,
            ),
        ]

        with (
            patch(
                "ccbot.handlers.message_queue.session_manager.resolve_chat_id",
                return_value=-1001,
            ),
            patch(
                "ccbot.handlers.message_queue.send_with_fallback",
                new_callable=AsyncMock,
                return_value=sent_msg,
            ),
        ):
            for task in non_answer_tasks:
                await _process_content_task(bot, user_id=1, task=task)

        bot.set_message_reaction.assert_not_awaited()
        assert message_sender._acked_msg_ids[(1, 42)] == [401]

    @pytest.mark.asyncio
    async def test_merged_thinking_and_answer_clears_reactions(self, monkeypatch):
        """When thinking and assistant text are merged, sending clears reactions."""
        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        monkeypatch.setattr(message_queue.config, "show_status", False)

        await ack_message(_make_ack_msg(user_id=1, thread_id=42, message_id=450))

        first = MessageTask(
            task_type="content",
            window_id="@1",
            parts=["∴ Thinking…"],
            content_type="thinking",
            role="assistant",
            thread_id=42,
        )
        second = MessageTask(
            task_type="content",
            window_id="@1",
            parts=["Final answer"],
            content_type="text",
            role="assistant",
            thread_id=42,
        )
        queue: asyncio.Queue[MessageTask] = asyncio.Queue()
        queue.put_nowait(second)
        merged, count = await _merge_content_tasks(queue, first, asyncio.Lock())
        assert count == 1

        bot = AsyncMock()
        sent_msg = MagicMock()
        sent_msg.message_id = 601
        with (
            patch(
                "ccbot.handlers.message_queue.session_manager.resolve_chat_id",
                return_value=-1001,
            ),
            patch(
                "ccbot.handlers.message_queue.send_with_fallback",
                new_callable=AsyncMock,
                return_value=sent_msg,
            ),
        ):
            await _process_content_task(bot, user_id=1, task=merged)

        bot.set_message_reaction.assert_awaited_once_with(
            chat_id=-1001, message_id=450, reaction=[]
        )
        assert (1, 42) not in message_sender._acked_msg_ids

    @pytest.mark.asyncio
    async def test_clear_failure_is_swallowed_and_logged_at_debug(
        self, monkeypatch, caplog
    ):
        """clear_ack_reactions catches errors, logs at DEBUG, and clears remaining IDs."""
        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        await ack_message(_make_ack_msg(user_id=1, thread_id=42, message_id=501))
        await ack_message(_make_ack_msg(user_id=1, thread_id=42, message_id=502))

        bot = AsyncMock()
        bot.set_message_reaction = AsyncMock(
            side_effect=[RuntimeError("message deleted"), True]
        )

        with caplog.at_level(logging.DEBUG, logger="ccbot.handlers.message_sender"):
            await clear_ack_reactions(bot, chat_id=-1001, user_id=1, thread_id=42)

        assert bot.set_message_reaction.await_count == 2
        assert (1, 42) not in message_sender._acked_msg_ids
        assert any(
            rec.levelno == logging.DEBUG and "message deleted" in rec.getMessage()
            for rec in caplog.records
        )

    @pytest.mark.asyncio
    async def test_clear_topic_state_discards_without_api_calls(self, monkeypatch):
        """Topic close/delete clears tracked ack IDs without calling Telegram API."""
        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        await ack_message(_make_ack_msg(user_id=1, thread_id=42, message_id=701))
        await ack_message(_make_ack_msg(user_id=1, thread_id=99, message_id=702))

        bot = AsyncMock()
        await cleanup.clear_topic_state(user_id=1, thread_id=42, bot=bot)

        bot.set_message_reaction.assert_not_awaited()
        assert (1, 42) not in message_sender._acked_msg_ids
        assert message_sender._acked_msg_ids[(1, 99)] == [702]

    @pytest.mark.asyncio
    async def test_window_suspend_discards_without_api_calls(self, monkeypatch):
        """Suspending an idle window discards tracked ack IDs silently."""
        from ccbot.handlers import idle_stop
        from ccbot.session import WindowState
        from ccbot.tmux_manager import TmuxWindow

        monkeypatch.setattr(message_sender.config, "ack_reaction", "👀")
        await ack_message(_make_ack_msg(user_id=1, thread_id=42, message_id=801))
        await ack_message(_make_ack_msg(user_id=1, thread_id=99, message_id=802))

        ws = WindowState(
            session_id="11111111-2222-3333-4444-555555555555",
            cwd="/proj",
            window_name="proj",
        )
        mock_sm = MagicMock()
        mock_sm.iter_thread_bindings.return_value = [(1, 42, "@1"), (1, 99, "@2")]
        mock_sm.window_states = {"@1": ws}
        mock_sm.get_window_last_activity.return_value = 100.0
        mock_sm.get_display_name.return_value = "proj"
        mock_sm.remove_session_map_entry = AsyncMock()

        monkeypatch.setattr(idle_stop.config, "idle_timeout", 60)
        with (
            patch("ccbot.handlers.idle_stop.session_manager", mock_sm),
            patch("ccbot.handlers.idle_stop.tmux_manager") as mock_tmux,
        ):
            mock_tmux.list_windows = AsyncMock(
                return_value=[TmuxWindow("@1", "proj", "/proj")]
            )
            mock_tmux.capture_pane = AsyncMock(return_value="❯ ")
            mock_tmux.kill_window = AsyncMock(return_value=True)

            suspended = await idle_stop.check_idle_windows(now=500.0)

        assert suspended == ["@1"]
        assert (1, 42) not in message_sender._acked_msg_ids
        assert message_sender._acked_msg_ids[(1, 99)] == [802]

    def test_discard_ack_reactions_direct(self):
        """discard_ack_reactions removes only the targeted topic entry."""
        message_sender._acked_msg_ids[(1, 42)] = [1, 2]
        message_sender._acked_msg_ids[(1, 99)] = [3]

        discard_ack_reactions(1, 42)

        assert (1, 42) not in message_sender._acked_msg_ids
        assert message_sender._acked_msg_ids[(1, 99)] == [3]
