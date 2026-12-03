"""Tests for status_polling — Settings UI detection via the poller path.

Simulates the user workflow: /model is sent to Claude Code, the Settings
model picker renders in the terminal, and the status poller detects it
on its next 1s tick.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ccbot.handlers.status_polling import update_status_message


@pytest.fixture
def mock_bot():
    bot = AsyncMock()
    sent_msg = MagicMock()
    sent_msg.message_id = 999
    bot.send_message.return_value = sent_msg
    return bot


@pytest.fixture
def _clear_interactive_state():
    """Ensure interactive state is clean before and after each test."""
    from ccbot.handlers.interactive_ui import (
        _interactive_expanded,
        _interactive_mode,
        _interactive_msgs,
        _pending_messages,
    )

    _interactive_mode.clear()
    _interactive_msgs.clear()
    _interactive_expanded.clear()
    _pending_messages.clear()
    yield
    _interactive_mode.clear()
    _interactive_msgs.clear()
    _interactive_expanded.clear()
    _pending_messages.clear()


@pytest.mark.usefixtures("_clear_interactive_state")
class TestStatusPollerSettingsDetection:
    """Simulate the status poller detecting a Settings UI in the terminal.

    This is the actual code path for /model: no JSONL tool_use entry exists,
    so the status poller (update_status_message) is the only detector.
    """

    @pytest.mark.asyncio
    async def test_settings_ui_detected_and_keyboard_sent(
        self, mock_bot: AsyncMock, sample_pane_settings: str
    ):
        """Poller captures Settings pane → handle_interactive_ui sends keyboard."""
        window_id = "@5"
        mock_window = MagicMock()
        mock_window.window_id = window_id

        with (
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.handle_interactive_ui",
                new_callable=AsyncMock,
            ) as mock_handle_ui,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux.capture_pane = AsyncMock(return_value=sample_pane_settings)
            mock_handle_ui.return_value = True

            await update_status_message(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )

            mock_handle_ui.assert_called_once_with(mock_bot, 1, window_id, 42)

    @pytest.mark.asyncio
    async def test_normal_pane_no_interactive_ui(self, mock_bot: AsyncMock):
        """Normal pane text → no handle_interactive_ui call, just status check."""
        window_id = "@5"
        mock_window = MagicMock()
        mock_window.window_id = window_id
        normal_pane = (
            "some output\n"
            "✻ Reading file\n"
            "──────────────────────────────────────\n"
            "❯ \n"
            "──────────────────────────────────────\n"
            "  [Opus 4.6] Context: 50%\n"
        )

        with (
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.handle_interactive_ui",
                new_callable=AsyncMock,
            ) as mock_handle_ui,
            patch(
                "ccbot.handlers.status_polling.enqueue_status_update",
                new_callable=AsyncMock,
            ),
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux.capture_pane = AsyncMock(return_value=normal_pane)

            await update_status_message(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )

            mock_handle_ui.assert_not_called()

    @pytest.mark.asyncio
    async def test_settings_ui_end_to_end_sends_telegram_keyboard(
        self, mock_bot: AsyncMock, sample_pane_settings: str
    ):
        """Full end-to-end: poller → is_interactive_ui → handle_interactive_ui
        → bot.send_message with keyboard.

        Uses real handle_interactive_ui (not mocked) to verify the full path.
        """
        window_id = "@5"
        mock_window = MagicMock()
        mock_window.window_id = window_id

        with (
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux_poll,
            patch("ccbot.handlers.interactive_ui.tmux_manager") as mock_tmux_ui,
            patch("ccbot.handlers.interactive_ui.session_manager") as mock_sm,
        ):
            mock_tmux_poll.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux_poll.capture_pane = AsyncMock(return_value=sample_pane_settings)
            mock_tmux_ui.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux_ui.capture_pane = AsyncMock(return_value=sample_pane_settings)
            mock_sm.resolve_chat_id.return_value = 100

            await update_status_message(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )

            # Verify bot.send_message was called with keyboard
            mock_bot.send_message.assert_called_once()
            call_kwargs = mock_bot.send_message.call_args.kwargs
            assert call_kwargs["chat_id"] == 100
            assert call_kwargs["message_thread_id"] == 42
            keyboard = call_kwargs["reply_markup"]
            assert keyboard is not None
            # Verify the message text contains model picker content
            assert "Select model" in call_kwargs["text"]


@pytest.mark.usefixtures("_clear_interactive_state")
class TestHeldMessageDelivery:
    """Verify held messages are delivered in order once the UI clears and Claude is ready."""

    @pytest.mark.asyncio
    async def test_delivers_held_messages_when_ui_gone_and_pane_ready(
        self, mock_bot: AsyncMock, chrome: str
    ):
        from ccbot.handlers.interactive_ui import (
            has_pending_messages,
            hold_pending_message,
            set_interactive_mode,
        )

        window_id = "@5"
        mock_window = MagicMock()
        mock_window.window_id = window_id
        set_interactive_mode(1, window_id, 42)
        hold_pending_message(1, 42, "first msg")
        hold_pending_message(1, 42, "second msg")

        ready_pane = f"● Ready\n{chrome}"

        with (
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux_poll,
            patch("ccbot.handlers.interactive_ui.tmux_manager") as mock_tmux_ui,
            patch("ccbot.handlers.interactive_ui.session_manager") as mock_sm_ui,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
        ):
            mock_sm_poll.window_states = {}
            mock_tmux_poll.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux_poll.capture_pane = AsyncMock(return_value=ready_pane)
            mock_tmux_ui.capture_pane = AsyncMock(return_value=ready_pane)
            mock_sm_ui.send_to_window = AsyncMock(return_value=(True, "ok"))

            await update_status_message(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )

        assert mock_sm_ui.send_to_window.call_args_list == [
            (("@5", "first msg"), {}),
            (("@5", "second msg"), {}),
        ]
        assert has_pending_messages(1, 42) is False

    @pytest.mark.asyncio
    async def test_waits_until_pane_ready_after_ui_disappears(
        self, mock_bot: AsyncMock, chrome: str
    ):
        from ccbot.handlers.interactive_ui import (
            get_pending_messages,
            has_pending_messages,
            hold_pending_message,
            set_interactive_mode,
        )

        window_id = "@5"
        mock_window = MagicMock()
        mock_window.window_id = window_id
        set_interactive_mode(1, window_id, 42)
        hold_pending_message(1, 42, "queued text")

        booting_pane = "Loading session...\n"
        ready_pane = f"● Ready\n{chrome}"

        with (
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux_poll,
            patch("ccbot.handlers.interactive_ui.tmux_manager") as mock_tmux_ui,
            patch("ccbot.handlers.interactive_ui.session_manager") as mock_sm_ui,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
        ):
            mock_sm_poll.window_states = {}
            mock_tmux_poll.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux_poll.capture_pane = AsyncMock(return_value=booting_pane)
            mock_tmux_ui.capture_pane = AsyncMock(return_value=booting_pane)
            mock_sm_ui.send_to_window = AsyncMock(return_value=(True, "ok"))

            # Tick 1: UI disappeared, but Claude input prompt not yet visible
            await update_status_message(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )
            mock_sm_ui.send_to_window.assert_not_called()
            assert get_pending_messages(1, 42) == ["queued text"]

            # Tick 2: Claude input prompt is now visible -> delivers held message
            mock_tmux_poll.capture_pane = AsyncMock(return_value=ready_pane)
            mock_tmux_ui.capture_pane = AsyncMock(return_value=ready_pane)
            await update_status_message(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )

        mock_sm_ui.send_to_window.assert_called_once_with("@5", "queued text")
        assert has_pending_messages(1, 42) is False

    @pytest.mark.asyncio
    async def test_does_not_deliver_while_ui_still_open(
        self, mock_bot: AsyncMock, sample_pane_permission: str
    ):
        from ccbot.handlers.interactive_ui import (
            get_pending_messages,
            hold_pending_message,
            set_interactive_mode,
        )

        window_id = "@5"
        mock_window = MagicMock()
        mock_window.window_id = window_id
        set_interactive_mode(1, window_id, 42)
        hold_pending_message(1, 42, "held text")

        with (
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux_poll,
            patch("ccbot.handlers.interactive_ui.session_manager") as mock_sm_ui,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
        ):
            mock_sm_poll.window_states = {}
            mock_tmux_poll.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux_poll.capture_pane = AsyncMock(return_value=sample_pane_permission)
            mock_sm_ui.send_to_window = AsyncMock(return_value=(True, "ok"))

            await update_status_message(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )

        mock_sm_ui.send_to_window.assert_not_called()
        assert get_pending_messages(1, 42) == ["held text"]
