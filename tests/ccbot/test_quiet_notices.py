"""Tests for CCBOT_QUIET_NOTICES (hiding session bookkeeping notices).

Covers:
  - Default-dir auto-create path: quiet=True creates window and forwards pending
    text without sending the created confirmation; quiet=False sends it; errors
    are still sent when quiet=True.
  - Auto-resume path: quiet=True resumes and forwards without sending the
    ``▶️ Resuming session…`` notice; quiet=False sends it.
  - Directory browser / session picker (_create_and_bind_window): quiet=True
    deletes the picker message instead of editing it to confirmation (swallowing
    delete errors) and still forwards pending text; quiet=False edits as before.
  - Hold notices: quiet=True suppresses ``_STARTUP_HOLD_NOTICE`` on startup
    timeout while still holding the message, but keeps ``_HOLD_NOTICE`` and the
    interactive UI when a prompt is open.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import CallbackQuery, User

from ccbot.handlers.interactive_ui import get_pending_messages, has_pending_messages
from ccbot.session import SessionManager

_READY_PANE = (
    "──────────────────────────────────────\n"
    "❯ \n"
    "──────────────────────────────────────\n"
    "  [Opus 4.6] Context: 12%\n"
)

_TRUST_PANE = (
    " Quick safety check: Is this a project you created or one you trust?\n"
    " ❯ No, exit\n"
    "   Yes, I trust this folder\n"
    " Enter to confirm · Esc to cancel\n"
)


@pytest.fixture(autouse=True)
def _clean_interactive_state():
    """Reset interactive UI & pending-message globals around every test."""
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


@pytest.fixture
def isolated_sm(tmp_path, monkeypatch):
    """Create an isolated SessionManager backed by tmp_path."""
    monkeypatch.setattr("ccbot.config.config.state_file", tmp_path / "state.json")
    monkeypatch.setattr(
        "ccbot.config.config.session_map_file", tmp_path / "session_map.json"
    )
    monkeypatch.setattr("ccbot.config.config.claude_projects_path", tmp_path)
    return SessionManager()


def _make_text_update(
    text: str, user_id: int = 1, thread_id: int = 42, chat_id: int = -100123
):
    update = MagicMock()
    update.effective_user = MagicMock()
    update.effective_user.id = user_id
    update.effective_chat = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = "supergroup"
    update.message = MagicMock()
    update.message.text = text
    update.message.message_thread_id = thread_id
    update.message.chat = MagicMock()
    update.message.chat.id = chat_id
    update.message.chat.type = "supergroup"
    update.message.chat.send_action = AsyncMock()
    update.message.set_reaction = AsyncMock()
    update.callback_query = None
    return update


def _make_context():
    ctx = MagicMock()
    ctx.bot = AsyncMock()
    ctx.user_data = {}
    return ctx


class TestQuietDefaultDir:
    @pytest.mark.asyncio
    async def test_quiet_on_creates_window_and_forwards_without_created_notice(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        update = _make_text_update("hello silently")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.default_dir = "/workspace/default"
            mock_cfg.quiet_notices = True
            mock_cfg.ack_reaction = ""
            mock_tmux.list_windows = AsyncMock(return_value=[])
            mock_tmux.create_window = AsyncMock(
                return_value=(
                    True,
                    "Created window 'default' at /workspace/default",
                    "default",
                    "@15",
                )
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_tmux.create_window.assert_called_once_with(
            "/workspace/default",
            window_name=None,
            resume_session_id=None,
            reserved_ids=set(),
        )
        assert sm.get_window_for_thread(1, 42) == "@15"
        mock_send.assert_called_once_with("@15", "hello silently")
        mock_reply.assert_not_called()

    @pytest.mark.asyncio
    async def test_quiet_off_still_sends_created_notice(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        update = _make_text_update("hello loudly")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.default_dir = "/workspace/default"
            mock_cfg.quiet_notices = False
            mock_cfg.ack_reaction = ""
            mock_tmux.list_windows = AsyncMock(return_value=[])
            mock_tmux.create_window = AsyncMock(
                return_value=(
                    True,
                    "Created window 'default' at /workspace/default",
                    "default",
                    "@15",
                )
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_send.assert_called_once_with("@15", "hello loudly")
        mock_reply.assert_called_once_with(
            update.message,
            "✅ Created window 'default' at /workspace/default\n\nCreated. Send messages here.",
        )

    @pytest.mark.asyncio
    async def test_quiet_on_still_sends_creation_error(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        update = _make_text_update("hello")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
        ):
            mock_cfg.default_dir = "/workspace/missing"
            mock_cfg.quiet_notices = True
            mock_cfg.ack_reaction = ""
            mock_tmux.list_windows = AsyncMock(return_value=[])
            mock_tmux.create_window = AsyncMock(
                return_value=(False, "Directory does not exist", "", "")
            )

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_reply.assert_called_once_with(
            update.message, "❌ Directory does not exist"
        )


class TestQuietAutoResume:
    @pytest.mark.asyncio
    async def test_quiet_on_resumes_without_resuming_notice(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sid = "11111111-2222-3333-4444-555555555555"
        ws = sm.get_window_state("@5")
        ws.session_id = sid
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = True
        sm.bind_thread(1, 42, "@5", window_name="proj")

        update = _make_text_update("continue")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.enqueue_status_update", new_callable=AsyncMock),
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(sm, "override_session_map_entry", new_callable=AsyncMock),
            patch.object(sm, "remove_session_map_entry", new_callable=AsyncMock),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.quiet_notices = True
            mock_cfg.ack_reaction = ""
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window 'proj' at /proj", "proj", "@9")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import text_handler

            await text_handler(update, context)

        assert sm.get_window_for_thread(1, 42) == "@9"
        mock_send.assert_called_once_with("@9", "continue")
        mock_reply.assert_not_called()

    @pytest.mark.asyncio
    async def test_quiet_off_sends_resuming_notice(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sid = "11111111-2222-3333-4444-555555555555"
        ws = sm.get_window_state("@5")
        ws.session_id = sid
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = True
        sm.bind_thread(1, 42, "@5", window_name="proj")

        update = _make_text_update("continue")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.enqueue_status_update", new_callable=AsyncMock),
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(sm, "override_session_map_entry", new_callable=AsyncMock),
            patch.object(sm, "remove_session_map_entry", new_callable=AsyncMock),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.quiet_notices = False
            mock_cfg.ack_reaction = ""
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window 'proj' at /proj", "proj", "@9")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_send.assert_called_once_with("@9", "continue")
        mock_reply.assert_called_once_with(update.message, "▶️ Resuming session…")


class TestQuietPickerFlows:
    @pytest.mark.asyncio
    async def test_quiet_on_deletes_picker_and_forwards_text(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        context = _make_context()
        context.user_data = {
            "_pending_thread_id": 42,
            "_pending_thread_text": "hello from picker",
        }
        query = MagicMock(spec=CallbackQuery)
        query.answer = AsyncMock()
        query.delete_message = AsyncMock()
        user = MagicMock(spec=User)
        user.id = 1

        with (
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_edit", new_callable=AsyncMock) as mock_edit,
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.quiet_notices = True
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window 'proj' at /proj", "proj", "@21")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import _create_and_bind_window

            await _create_and_bind_window(query, context, user, "/proj", 42)

        query.delete_message.assert_awaited_once()
        mock_edit.assert_not_called()
        query.answer.assert_awaited_once_with("Created")
        mock_send.assert_called_once_with("@21", "hello from picker")

    @pytest.mark.asyncio
    async def test_quiet_on_picker_delete_error_is_swallowed(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        context = _make_context()
        context.user_data = {
            "_pending_thread_id": 42,
            "_pending_thread_text": "still deliver me",
        }
        query = MagicMock(spec=CallbackQuery)
        query.answer = AsyncMock()
        query.delete_message = AsyncMock(side_effect=RuntimeError("cannot delete"))
        user = MagicMock(spec=User)
        user.id = 1

        with (
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_edit", new_callable=AsyncMock) as mock_edit,
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.quiet_notices = True
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window 'proj' at /proj", "proj", "@22")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import _create_and_bind_window

            await _create_and_bind_window(query, context, user, "/proj", 42)

        query.delete_message.assert_awaited_once()
        mock_edit.assert_not_called()
        mock_send.assert_called_once_with("@22", "still deliver me")

    @pytest.mark.asyncio
    async def test_quiet_off_edits_picker_to_confirmation(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        context = _make_context()
        context.user_data = {
            "_pending_thread_id": 42,
            "_pending_thread_text": "hello",
        }
        query = MagicMock(spec=CallbackQuery)
        query.answer = AsyncMock()
        query.delete_message = AsyncMock()
        user = MagicMock(spec=User)
        user.id = 1

        with (
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_edit", new_callable=AsyncMock) as mock_edit,
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(sm, "override_session_map_entry", new_callable=AsyncMock),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.quiet_notices = False
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window 'proj' at /proj", "proj", "@23")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import _create_and_bind_window

            await _create_and_bind_window(
                query, context, user, "/proj", 42, resume_session_id="sess-1"
            )

        query.delete_message.assert_not_called()
        mock_edit.assert_awaited_once_with(
            query,
            "✅ Created window 'proj' at /proj\n\nResumed. Send messages here.",
        )
        mock_send.assert_called_once_with("@23", "hello")


class TestQuietHoldNotices:
    @pytest.mark.asyncio
    async def test_quiet_on_hides_startup_hold_notice_but_still_holds(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        update = _make_text_update("first message")
        bot = AsyncMock()

        with (
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.safe_send", new_callable=AsyncMock) as mock_safe_send,
            patch(
                "ccbot.bot._wait_for_window_ready",
                new_callable=AsyncMock,
                return_value="timeout",
            ),
        ):
            mock_cfg.quiet_notices = True

            from ccbot.bot import _deliver_or_hold

            ok, was_held, msg = await _deliver_or_hold(
                bot,
                1,
                42,
                "@15",
                "first message",
                wait_for_ready=True,
                reply_message=update.message,
            )

        assert (ok, was_held, msg) == (True, True, "held")
        assert get_pending_messages(1, 42) == ["first message"]
        mock_reply.assert_not_called()
        mock_safe_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_quiet_off_sends_startup_hold_notice(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        update = _make_text_update("first message")
        bot = AsyncMock()

        with (
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch(
                "ccbot.bot._wait_for_window_ready",
                new_callable=AsyncMock,
                return_value="timeout",
            ),
        ):
            mock_cfg.quiet_notices = False

            from ccbot.bot import _STARTUP_HOLD_NOTICE, _deliver_or_hold

            ok, was_held, msg = await _deliver_or_hold(
                bot,
                1,
                42,
                "@15",
                "first message",
                wait_for_ready=True,
                reply_message=update.message,
            )

        assert (ok, was_held, msg) == (True, True, "held")
        assert has_pending_messages(1, 42) is True
        mock_reply.assert_awaited_once_with(update.message, _STARTUP_HOLD_NOTICE)

    @pytest.mark.asyncio
    async def test_quiet_on_keeps_interactive_prompt_hold_notice(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        update = _make_text_update("build it")
        bot = AsyncMock()

        with (
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_ui,
            patch(
                "ccbot.bot._wait_for_window_ready",
                new_callable=AsyncMock,
                return_value="interactive",
            ),
        ):
            mock_cfg.quiet_notices = True

            from ccbot.bot import _HOLD_NOTICE, _deliver_or_hold

            ok, was_held, msg = await _deliver_or_hold(
                bot,
                1,
                42,
                "@15",
                "build it",
                wait_for_ready=True,
                reply_message=update.message,
            )

        assert (ok, was_held, msg) == (True, True, "held")
        assert get_pending_messages(1, 42) == ["build it"]
        mock_ui.assert_awaited_once_with(bot, 1, "@15", 42)
        mock_reply.assert_awaited_once_with(update.message, _HOLD_NOTICE)
