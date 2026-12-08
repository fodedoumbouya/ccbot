"""Tests for status_polling — Settings UI detection, held messages, and topic probing.

Covers:
  - Settings UI detection via the 1s terminal poller path
  - Held message delivery when interactive UI clears
  - Deleted-topic existence probing (classify_probe_error, two-strike logic,
    suspended topic cleanup, transcript deletion, send-error safety net)
"""

import asyncio
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import BadRequest, NetworkError, RetryAfter

from ccbot import session as session_mod
from ccbot.handlers.status_polling import (
    _missing_topic_strikes,
    _probe_topics,
    classify_probe_error,
    status_poll_loop,
    update_status_message,
)
from ccbot.session import SessionManager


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


@pytest.fixture
def _clear_probe_state():
    """Ensure in-memory topic probe strike state is clean before and after each test."""
    _missing_topic_strikes.clear()
    yield
    _missing_topic_strikes.clear()


@pytest.fixture
def probe_sm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionManager:
    """Create an isolated SessionManager for topic probe tests."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    monkeypatch.setattr(session_mod.config, "state_file", tmp_path / "state.json")
    monkeypatch.setattr(
        session_mod.config, "session_map_file", tmp_path / "session_map.json"
    )
    monkeypatch.setattr(session_mod.config, "claude_projects_path", projects_dir)
    monkeypatch.setattr(session_mod.config, "delete_transcripts", True)
    return SessionManager()


class TestClassifyProbeError:
    """Unit tests for the pure classify_probe_error classifier."""

    @pytest.mark.parametrize(
        "message",
        [
            "Bad Request: message can't be edited",
            "Message can't be edited",
            "Bad Request: MESSAGE CAN'T BE EDITED",
        ],
    )
    def test_cant_be_edited_is_exists(self, message: str) -> None:
        assert classify_probe_error(message) == "exists"

    @pytest.mark.parametrize(
        "message",
        [
            (
                "Bad Request: message is not modified: specified new message content "
                "and reply markup are exactly the same as a current content and "
                "reply markup of the message"
            ),
            "Message is not modified",
        ],
    )
    def test_not_modified_is_exists(self, message: str) -> None:
        assert classify_probe_error(message) == "exists"

    @pytest.mark.parametrize(
        "message",
        [
            "Bad Request: message to edit not found",
            "Message to edit not found",
            "BAD REQUEST: MESSAGE TO EDIT NOT FOUND",
        ],
    )
    def test_to_edit_not_found_is_missing(self, message: str) -> None:
        assert classify_probe_error(message) == "missing"

    def test_other_bad_request_is_exists(self) -> None:
        assert classify_probe_error("Bad Request: message is too old") == "exists"

    @pytest.mark.parametrize("message", [None, "", "   "])
    def test_empty_or_none_is_unknown(self, message: str | None) -> None:
        assert classify_probe_error(message) == "unknown"


@pytest.mark.usefixtures("_clear_probe_state")
class TestTopicExistenceProbe:
    """Verify edit_message_reply_markup probing, two-strike cleanup, and safety net."""

    @pytest.mark.asyncio
    async def test_probe_uses_edit_message_reply_markup_without_markup(
        self, probe_sm: SessionManager
    ) -> None:
        probe_sm.bind_thread(1, 77, "@1", window_name="proj")
        probe_sm.set_group_chat_id(1, 77, -100999)

        bot = AsyncMock()
        bot.edit_message_reply_markup = AsyncMock(
            side_effect=BadRequest("Bad Request: message can't be edited")
        )

        with patch("ccbot.handlers.status_polling.session_manager", probe_sm):
            await _probe_topics(bot)

        bot.edit_message_reply_markup.assert_awaited_once_with(
            chat_id=-100999,
            message_id=77,
        )
        bot.unpin_all_forum_topic_messages.assert_not_called()
        assert probe_sm.get_window_for_thread(1, 77) == "@1"

    @pytest.mark.asyncio
    async def test_two_consecutive_missing_probes_clean_up_and_delete_transcript(
        self,
        probe_sm: SessionManager,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        session_id = "11111111-2222-3333-4444-555555555555"
        ws = probe_sm.get_window_state("@3")
        ws.session_id = session_id
        ws.cwd = "/work/demo"
        ws.window_name = "demo"
        probe_sm.bind_thread(1, 42, "@3", window_name="demo")
        probe_sm.set_group_chat_id(1, 42, -100123)

        live_window = MagicMock()
        live_window.window_id = "@3"

        bot = AsyncMock()
        bot.edit_message_reply_markup = AsyncMock(
            side_effect=BadRequest("Bad Request: message to edit not found")
        )

        with (
            patch("ccbot.handlers.status_polling.session_manager", probe_sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.clear_topic_state",
                new_callable=AsyncMock,
            ) as mock_clear,
            patch.object(
                probe_sm, "remove_session_map_entry", new_callable=AsyncMock
            ) as mock_rm_map,
            patch.object(probe_sm, "delete_session_transcript") as mock_del_transcript,
            caplog.at_level(logging.INFO, logger="ccbot.handlers.status_polling"),
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=live_window)
            mock_tmux.kill_window = AsyncMock()

            # Round 1: 1st MISSING strike — no cleanup yet
            await _probe_topics(bot)
            assert _missing_topic_strikes == {(1, 42): 1}
            assert probe_sm.get_window_for_thread(1, 42) == "@3"
            mock_tmux.kill_window.assert_not_called()
            mock_del_transcript.assert_not_called()

            # Round 2: 2nd consecutive MISSING strike — full cleanup
            await _probe_topics(bot)

            mock_tmux.kill_window.assert_awaited_once_with("@3")
            mock_rm_map.assert_awaited_once_with("@3")
            mock_clear.assert_awaited_once_with(1, 42, bot)
            mock_del_transcript.assert_called_once_with(session_id, "/work/demo")

        assert probe_sm.get_window_for_thread(1, 42) is None
        assert "@3" not in probe_sm.window_states
        assert (1, 42) not in _missing_topic_strikes
        assert any(
            rec.levelno == logging.INFO and "Topic deleted:" in rec.getMessage()
            for rec in caplog.records
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exists_effect",
        [
            BadRequest("Bad Request: message can't be edited"),
            BadRequest("Bad Request: message is not modified: identical"),
            True,  # success (no exception)
        ],
    )
    async def test_exists_resets_missing_counter(
        self,
        probe_sm: SessionManager,
        exists_effect: object,
    ) -> None:
        probe_sm.bind_thread(1, 42, "@3", window_name="demo")
        bot = AsyncMock()

        with (
            patch("ccbot.handlers.status_polling.session_manager", probe_sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.clear_topic_state",
                new_callable=AsyncMock,
            ),
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.kill_window = AsyncMock()

            # Round 1: MISSING -> 1 strike
            bot.edit_message_reply_markup = AsyncMock(
                side_effect=BadRequest("Bad Request: message to edit not found")
            )
            await _probe_topics(bot)
            assert _missing_topic_strikes == {(1, 42): 1}

            # Round 2: EXISTS -> counter resets
            if isinstance(exists_effect, Exception):
                bot.edit_message_reply_markup = AsyncMock(side_effect=exists_effect)
            else:
                bot.edit_message_reply_markup = AsyncMock(return_value=exists_effect)
            await _probe_topics(bot)
            assert (1, 42) not in _missing_topic_strikes

            # Round 3: MISSING again -> back at 1 strike, still not cleaned up
            bot.edit_message_reply_markup = AsyncMock(
                side_effect=BadRequest("Bad Request: message to edit not found")
            )
            await _probe_topics(bot)
            assert _missing_topic_strikes == {(1, 42): 1}
            assert probe_sm.get_window_for_thread(1, 42) == "@3"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "transient_error",
        [
            NetworkError("Connection reset"),
            RetryAfter(5),
            RuntimeError("unexpected"),
        ],
    )
    async def test_unknown_error_does_not_increment_or_reset_counter(
        self,
        probe_sm: SessionManager,
        transient_error: Exception,
    ) -> None:
        probe_sm.bind_thread(1, 42, "@3", window_name="demo")
        bot = AsyncMock()

        with (
            patch("ccbot.handlers.status_polling.session_manager", probe_sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.clear_topic_state",
                new_callable=AsyncMock,
            ),
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.kill_window = AsyncMock()

            # Round 1: MISSING -> 1 strike
            bot.edit_message_reply_markup = AsyncMock(
                side_effect=BadRequest("Bad Request: message to edit not found")
            )
            await _probe_topics(bot)
            assert _missing_topic_strikes == {(1, 42): 1}

            # Round 2: UNKNOWN -> unchanged at 1 strike, no cleanup
            bot.edit_message_reply_markup = AsyncMock(side_effect=transient_error)
            await _probe_topics(bot)
            assert _missing_topic_strikes == {(1, 42): 1}
            assert probe_sm.get_window_for_thread(1, 42) == "@3"

            # Round 3: MISSING -> reaches 2 strikes and cleans up
            bot.edit_message_reply_markup = AsyncMock(
                side_effect=BadRequest("Bad Request: message to edit not found")
            )
            await _probe_topics(bot)
            assert probe_sm.get_window_for_thread(1, 42) is None

    @pytest.mark.asyncio
    async def test_suspended_topic_is_probed_and_cleaned_up(
        self,
        probe_sm: SessionManager,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        session_id = "22222222-3333-4444-5555-666666666666"
        ws = probe_sm.get_window_state("@9")
        ws.session_id = session_id
        ws.cwd = "/work/suspended"
        ws.window_name = "suspended"
        probe_sm.bind_thread(1, 88, "@9", window_name="suspended")
        probe_sm.suspend_window("@9")
        assert probe_sm.window_states["@9"].suspended is True

        bot = AsyncMock()
        bot.edit_message_reply_markup = AsyncMock(
            side_effect=BadRequest("Bad Request: message to edit not found")
        )

        with (
            patch("ccbot.handlers.status_polling.session_manager", probe_sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.clear_topic_state",
                new_callable=AsyncMock,
            ) as mock_clear,
            patch.object(
                probe_sm, "remove_session_map_entry", new_callable=AsyncMock
            ) as mock_rm_map,
            patch.object(probe_sm, "delete_session_transcript") as mock_del_transcript,
            caplog.at_level(logging.INFO, logger="ccbot.handlers.status_polling"),
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.kill_window = AsyncMock()

            await _probe_topics(bot)
            assert probe_sm.get_window_for_thread(1, 88) == "@9"

            await _probe_topics(bot)

            mock_tmux.kill_window.assert_not_called()
            mock_rm_map.assert_awaited_once_with("@9")
            mock_clear.assert_awaited_once_with(1, 88, bot)
            mock_del_transcript.assert_called_once_with(session_id, "/work/suspended")

        assert probe_sm.get_window_for_thread(1, 88) is None
        assert "@9" not in probe_sm.window_states
        assert any(
            rec.levelno == logging.INFO and "Topic deleted:" in rec.getMessage()
            for rec in caplog.records
        )


@pytest.mark.usefixtures("_clear_probe_state")
class TestSendThreadNotFoundSafetyNet:
    """Verify 'message thread not found' during sends counts as one MISSING strike."""

    @pytest.mark.asyncio
    async def test_send_with_fallback_marks_topic_missing_and_next_probe_cleans_up(
        self, probe_sm: SessionManager
    ) -> None:
        from ccbot.handlers.message_sender import send_with_fallback

        session_id = "33333333-4444-5555-6666-777777777777"
        ws = probe_sm.get_window_state("@11")
        ws.session_id = session_id
        ws.cwd = "/work/app"
        probe_sm.bind_thread(1, 60, "@11", window_name="app")
        probe_sm.set_group_chat_id(1, 60, -100555)

        bot = AsyncMock()
        bot.send_message = AsyncMock(
            side_effect=BadRequest("Bad Request: message thread not found")
        )
        bot.edit_message_reply_markup = AsyncMock(
            side_effect=BadRequest("Bad Request: message to edit not found")
        )

        with (
            patch("ccbot.handlers.status_polling.session_manager", probe_sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.clear_topic_state",
                new_callable=AsyncMock,
            ),
            patch.object(probe_sm, "delete_session_transcript") as mock_del_transcript,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.kill_window = AsyncMock()

            res1 = await send_with_fallback(bot, -100555, "hello", message_thread_id=60)
            assert res1 is None
            # Should not waste a plain-text retry on thread-not-found
            assert bot.send_message.await_count == 1
            assert _missing_topic_strikes == {(1, 60): 1}

            # A second failed send in a burst stays at 1 strike (does not auto-delete)
            await send_with_fallback(bot, -100555, "hello2", message_thread_id=60)
            assert _missing_topic_strikes == {(1, 60): 1}
            assert probe_sm.get_window_for_thread(1, 60) == "@11"

            # Next single MISSING probe confirms deletion immediately
            await _probe_topics(bot)

            mock_del_transcript.assert_called_once_with(session_id, "/work/app")

        assert probe_sm.get_window_for_thread(1, 60) is None

    @pytest.mark.asyncio
    async def test_safe_send_and_send_photo_mark_topic_missing(
        self, probe_sm: SessionManager
    ) -> None:
        from ccbot.handlers.message_sender import safe_send, send_photo

        probe_sm.bind_thread(1, 61, "@12", window_name="a")
        probe_sm.set_group_chat_id(1, 61, -100555)
        probe_sm.bind_thread(1, 62, "@13", window_name="b")
        probe_sm.set_group_chat_id(1, 62, -100555)

        bot = AsyncMock()
        bot.send_message = AsyncMock(
            side_effect=BadRequest("Bad Request: message thread not found")
        )
        bot.send_photo = AsyncMock(
            side_effect=BadRequest("Bad Request: message thread not found")
        )

        with patch("ccbot.handlers.status_polling.session_manager", probe_sm):
            await safe_send(bot, -100555, "hi", message_thread_id=61)
            await send_photo(
                bot, -100555, [("image/png", b"png")], message_thread_id=62
            )

        assert _missing_topic_strikes == {(1, 61): 1, (1, 62): 1}

    @pytest.mark.asyncio
    async def test_other_bad_request_on_send_does_not_mark_missing(
        self, probe_sm: SessionManager
    ) -> None:
        from ccbot.handlers.message_sender import send_with_fallback

        probe_sm.bind_thread(1, 63, "@14", window_name="c")
        probe_sm.set_group_chat_id(1, 63, -100555)

        bot = AsyncMock()
        bot.send_message = AsyncMock(
            side_effect=BadRequest("Bad Request: can't parse entities")
        )

        with patch("ccbot.handlers.status_polling.session_manager", probe_sm):
            await send_with_fallback(bot, -100555, "hi", message_thread_id=63)

        assert _missing_topic_strikes == {}

    @pytest.mark.asyncio
    async def test_interactive_ui_send_thread_not_found_marks_missing(
        self, sample_pane_settings: str
    ) -> None:
        from ccbot.handlers.interactive_ui import handle_interactive_ui

        mock_window = MagicMock()
        mock_window.window_id = "@15"

        bot = AsyncMock()
        bot.send_message = AsyncMock(
            side_effect=BadRequest("Bad Request: message thread not found")
        )

        with (
            patch("ccbot.handlers.interactive_ui.tmux_manager") as mock_tmux_ui,
            patch("ccbot.handlers.interactive_ui.session_manager") as mock_sm_ui,
        ):
            mock_tmux_ui.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux_ui.capture_pane = AsyncMock(return_value=sample_pane_settings)
            mock_sm_ui.resolve_chat_id.return_value = -100555

            ok = await handle_interactive_ui(
                bot, user_id=1, window_id="@15", thread_id=64
            )

        assert ok is False
        assert _missing_topic_strikes == {(1, 64): 1}

    @pytest.mark.asyncio
    async def test_safe_reply_thread_not_found_marks_missing_and_reraises(
        self,
    ) -> None:
        from ccbot.handlers.message_sender import safe_reply

        msg = MagicMock()
        msg.chat_id = -100555
        msg.message_thread_id = 65
        msg.from_user = MagicMock(id=1)
        msg.reply_text = AsyncMock(
            side_effect=BadRequest("Bad Request: message thread not found")
        )

        with pytest.raises(BadRequest, match="(?i)message thread not found"):
            await safe_reply(msg, "hi")

        assert msg.reply_text.await_count == 1
        assert _missing_topic_strikes == {(1, 65): 1}


class TestStaleBindingCleanupRace:
    """Verify status_poll_loop re-checks bindings before stale cleanup."""

    @pytest.mark.asyncio
    async def test_rebound_thread_is_not_unbound_as_stale(
        self, mock_bot: AsyncMock, probe_sm: SessionManager
    ) -> None:
        """Thread rebound during find_window_by_id await must not be unbound."""
        probe_sm.bind_thread(1, 201, "@42", window_name="proj")

        async def _rebind_and_return_none(_wid: str) -> None:
            probe_sm.bind_thread(1, 201, "@45", window_name="proj")

        with (
            patch("ccbot.handlers.status_polling.session_manager", probe_sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling._probe_topics",
                new_callable=AsyncMock,
            ),
            patch(
                "ccbot.handlers.status_polling.clear_topic_state",
                new_callable=AsyncMock,
            ) as mock_clear,
            patch(
                "ccbot.handlers.status_polling.asyncio.sleep",
                new_callable=AsyncMock,
                side_effect=asyncio.CancelledError,
            ),
            patch.object(
                probe_sm, "unbind_thread", wraps=probe_sm.unbind_thread
            ) as mock_unbind,
            patch.object(
                probe_sm, "remove_window_state", wraps=probe_sm.remove_window_state
            ) as mock_remove_state,
        ):
            mock_tmux.find_window_by_id = AsyncMock(side_effect=_rebind_and_return_none)

            with pytest.raises(asyncio.CancelledError):
                await status_poll_loop(mock_bot)

        assert probe_sm.get_window_for_thread(1, 201) == "@45"
        mock_unbind.assert_not_called()
        mock_remove_state.assert_not_called()
        mock_clear.assert_not_called()

    @pytest.mark.asyncio
    async def test_genuinely_stale_binding_is_cleaned_up(
        self, mock_bot: AsyncMock, probe_sm: SessionManager
    ) -> None:
        """Binding still pointing to a missing non-resumable window is cleaned up."""
        probe_sm.bind_thread(1, 201, "@42", window_name="proj")

        with (
            patch("ccbot.handlers.status_polling.session_manager", probe_sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling._probe_topics",
                new_callable=AsyncMock,
            ),
            patch(
                "ccbot.handlers.status_polling.clear_topic_state",
                new_callable=AsyncMock,
            ) as mock_clear,
            patch(
                "ccbot.handlers.status_polling.asyncio.sleep",
                new_callable=AsyncMock,
                side_effect=asyncio.CancelledError,
            ),
            patch.object(
                probe_sm, "unbind_thread", wraps=probe_sm.unbind_thread
            ) as mock_unbind,
            patch.object(
                probe_sm, "remove_window_state", wraps=probe_sm.remove_window_state
            ) as mock_remove_state,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)

            with pytest.raises(asyncio.CancelledError):
                await status_poll_loop(mock_bot)

        assert probe_sm.get_window_for_thread(1, 201) is None
        assert "@42" not in probe_sm.window_states
        mock_unbind.assert_called_once_with(1, 201)
        mock_remove_state.assert_called_once_with("@42")
        mock_clear.assert_awaited_once_with(1, 201, mock_bot)
