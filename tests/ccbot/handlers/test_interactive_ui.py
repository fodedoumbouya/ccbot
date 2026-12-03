"""Tests for interactive_ui — handle_interactive_ui and keyboard layout."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ccbot.handlers.callback_data import (
    CB_ASK_APPROVE,
    CB_ASK_DENY,
    CB_ASK_DOWN,
    CB_ASK_ENTER,
    CB_ASK_ESC,
    CB_ASK_LEFT,
    CB_ASK_MORE,
    CB_ASK_RIGHT,
    CB_ASK_SPACE,
    CB_ASK_TAB,
    CB_ASK_UP,
)
from ccbot.handlers.interactive_ui import (
    _build_interactive_keyboard,
    clear_pending_messages,
    get_pending_messages,
    handle_interactive_ui,
    has_pending_messages,
    hold_pending_message,
    pop_pending_messages,
    requeue_pending_messages_front,
)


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
class TestHandleInteractiveUI:
    @pytest.mark.asyncio
    async def test_handle_settings_ui_sends_keyboard(
        self, mock_bot: AsyncMock, sample_pane_settings: str
    ):
        """handle_interactive_ui captures Settings pane, sends message with keyboard."""
        window_id = "@5"
        mock_window = MagicMock()
        mock_window.window_id = window_id

        with (
            patch("ccbot.handlers.interactive_ui.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.interactive_ui.session_manager") as mock_sm,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux.capture_pane = AsyncMock(return_value=sample_pane_settings)
            mock_sm.resolve_chat_id.return_value = 100

            result = await handle_interactive_ui(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )

        assert result is True
        mock_bot.send_message.assert_called_once()
        call_kwargs = mock_bot.send_message.call_args
        assert call_kwargs.kwargs["chat_id"] == 100
        assert call_kwargs.kwargs["message_thread_id"] == 42
        assert call_kwargs.kwargs["reply_markup"] is not None

    @pytest.mark.asyncio
    async def test_handle_no_ui_returns_false(self, mock_bot: AsyncMock):
        """Returns False when no interactive UI detected in pane."""
        window_id = "@5"
        mock_window = MagicMock()
        mock_window.window_id = window_id

        with (
            patch("ccbot.handlers.interactive_ui.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.interactive_ui.session_manager"),
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux.capture_pane = AsyncMock(return_value="$ echo hello\nhello\n$\n")

            result = await handle_interactive_ui(
                mock_bot, user_id=1, window_id=window_id, thread_id=42
            )

        assert result is False
        mock_bot.send_message.assert_not_called()


class TestKeyboardLayoutForSettings:
    def test_settings_keyboard_includes_all_nav_keys(self):
        """Settings keyboard includes Tab, arrows (not vertical_only), Space, Esc, Enter."""
        keyboard = _build_interactive_keyboard("@5", ui_name="Settings")
        # Flatten all callback data values
        all_cb_data = [
            btn.callback_data for row in keyboard.inline_keyboard for btn in row
        ]
        assert any(CB_ASK_TAB in d for d in all_cb_data if d)
        assert any(CB_ASK_SPACE in d for d in all_cb_data if d)
        assert any(CB_ASK_UP in d for d in all_cb_data if d)
        assert any(CB_ASK_DOWN in d for d in all_cb_data if d)
        assert any(CB_ASK_LEFT in d for d in all_cb_data if d)
        assert any(CB_ASK_RIGHT in d for d in all_cb_data if d)
        assert any(CB_ASK_ESC in d for d in all_cb_data if d)
        assert any(CB_ASK_ENTER in d for d in all_cb_data if d)
        assert not any(CB_ASK_APPROVE in d for d in all_cb_data if d)
        assert not any(CB_ASK_DENY in d for d in all_cb_data if d)
        assert not any(CB_ASK_MORE in d for d in all_cb_data if d)


class TestApproveDenyKeyboard:
    @pytest.mark.parametrize(
        "ui_name", ["TrustFolder", "PermissionPrompt", "BashApproval"]
    )
    def test_collapsed_layout_has_approve_deny_and_more(self, ui_name: str):
        kb = _build_interactive_keyboard("@12", ui_name=ui_name, expanded=False)
        rows = kb.inline_keyboard
        assert len(rows) == 2
        assert [b.text for b in rows[0]] == ["✅ Approve", "❌ Deny"]
        assert rows[0][0].callback_data == f"{CB_ASK_APPROVE}@12"
        assert rows[0][1].callback_data == f"{CB_ASK_DENY}@12"
        assert [b.text for b in rows[1]] == ["⋯ More"]
        assert rows[1][0].callback_data == f"{CB_ASK_MORE}@12"
        for row in rows:
            for btn in row:
                assert btn.callback_data is not None
                assert len(btn.callback_data.encode("utf-8")) <= 64

    @pytest.mark.parametrize(
        "ui_name", ["TrustFolder", "PermissionPrompt", "BashApproval"]
    )
    def test_expanded_layout_reveals_navigation_rows(self, ui_name: str):
        kb = _build_interactive_keyboard("@12", ui_name=ui_name, expanded=True)
        rows = kb.inline_keyboard
        assert len(rows) == 5
        assert [b.text for b in rows[0]] == ["✅ Approve", "❌ Deny"]
        assert rows[1][0].callback_data == f"{CB_ASK_MORE}@12"
        all_cb = [b.callback_data for row in rows for b in row if b.callback_data]
        assert any(CB_ASK_UP in d for d in all_cb)
        assert any(CB_ASK_DOWN in d for d in all_cb)
        assert any(CB_ASK_ENTER in d for d in all_cb)
        assert any(CB_ASK_ESC in d for d in all_cb)


@pytest.mark.usefixtures("_clear_interactive_state")
class TestPendingMessageHolder:
    def test_hold_pop_requeue_and_clear(self):
        assert has_pending_messages(1, 42) is False
        assert hold_pending_message(1, 42, "first") is True
        assert hold_pending_message(1, 42, "second") is False
        assert has_pending_messages(1, 42) is True
        assert get_pending_messages(1, 42) == ["first", "second"]

        assert pop_pending_messages(1, 42) == ["first", "second"]
        assert has_pending_messages(1, 42) is False

        hold_pending_message(1, 42, "third")
        requeue_pending_messages_front(1, 42, ["first", "second"])
        assert get_pending_messages(1, 42) == ["first", "second", "third"]

        clear_pending_messages(1, 42)
        assert has_pending_messages(1, 42) is False
