"""Tests for ack_message helper and handler ack reaction wiring."""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import ReactionTypeEmoji

from ccbot.handlers.message_sender import ack_message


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
