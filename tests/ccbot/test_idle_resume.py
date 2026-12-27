"""Tests for idle session suspension, auto-resume, and CCBOT_DEFAULT_DIR.

Covers:
  - should_suspend() pure decision logic (normal, interactive 4x, disabled, boundaries)
  - check_idle_windows() background reaper behavior
  - Auto-resume in text_handler, forward_command_handler, photo_handler, voice_handler
  - Fallback unbind when session_id/cwd is missing or resume fails
  - topic_closed_handler cleanup on suspended topics
  - CCBOT_DEFAULT_DIR auto-creation vs window picker / directory browser
  - status_polling skipping suspended windows without errors or unbinding
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ccbot.handlers.idle_stop import check_idle_windows, should_suspend
from ccbot.session import SessionManager, WindowState
from ccbot.tmux_manager import TmuxWindow

_READY_PANE = (
    "──────────────────────────────────────\n"
    "❯ \n"
    "──────────────────────────────────────\n"
    "  [Opus 4.6] Context: 50%\n"
)


def _make_text_update(text: str, user_id: int = 1, thread_id: int = 42) -> MagicMock:
    """Build a minimal mock Update for text messages in a forum topic."""
    update = MagicMock()
    update.effective_user = MagicMock()
    update.effective_user.id = user_id
    update.message = MagicMock()
    update.message.text = text
    update.message.message_thread_id = thread_id
    update.message.chat = MagicMock()
    update.message.chat.type = "supergroup"
    update.message.chat.id = -100123
    update.message.chat.send_action = AsyncMock()
    update.effective_chat = update.message.chat
    return update


def _make_context() -> MagicMock:
    context = MagicMock()
    context.bot = AsyncMock()
    context.user_data = {}
    return context


@pytest.fixture
def isolated_session_manager(monkeypatch, tmp_path) -> SessionManager:
    """Return a clean SessionManager backed by tmp_path."""
    import ccbot.session as session_mod

    monkeypatch.setattr(session_mod.config, "state_file", tmp_path / "state.json")
    monkeypatch.setattr(
        session_mod.config, "session_map_file", tmp_path / "session_map.json"
    )
    monkeypatch.setattr(session_mod.config, "claude_projects_path", tmp_path)
    return SessionManager()


# ── should_suspend pure decision tests ───────────────────────────────────


class TestShouldSuspend:
    def test_disabled_when_timeout_zero(self) -> None:
        assert (
            should_suspend(now=10000.0, last_activity=1.0, timeout=0, interactive=False)
            is False
        )
        assert (
            should_suspend(now=10000.0, last_activity=1.0, timeout=0, interactive=True)
            is False
        )

    def test_unknown_activity_never_suspends(self) -> None:
        assert (
            should_suspend(
                now=10000.0, last_activity=0.0, timeout=1800, interactive=False
            )
            is False
        )

    def test_normal_timeout_boundary(self) -> None:
        # Exactly at timeout -> not suspended (strictly greater)
        assert (
            should_suspend(
                now=2800.0, last_activity=1000.0, timeout=1800, interactive=False
            )
            is False
        )
        # Just past timeout -> suspended
        assert (
            should_suspend(
                now=2801.0, last_activity=1000.0, timeout=1800, interactive=False
            )
            is True
        )

    def test_interactive_ui_gets_four_times_timeout(self) -> None:
        # Past 1x timeout, under 4x -> not suspended
        assert (
            should_suspend(
                now=3000.0, last_activity=1000.0, timeout=1800, interactive=True
            )
            is False
        )
        # Exactly at 4x timeout -> not suspended
        assert (
            should_suspend(
                now=8200.0, last_activity=1000.0, timeout=1800, interactive=True
            )
            is False
        )
        # Past 4x timeout -> suspended
        assert (
            should_suspend(
                now=8201.0, last_activity=1000.0, timeout=1800, interactive=True
            )
            is True
        )

    def test_busy_gets_eight_times_timeout(self) -> None:
        # Past 4x timeout, under 8x -> not suspended
        assert (
            should_suspend(
                now=8500.0,
                last_activity=1000.0,
                timeout=1800,
                interactive=False,
                busy=True,
            )
            is False
        )
        # Exactly at 8x timeout (1000 + 14400 = 15400) -> not suspended
        assert (
            should_suspend(
                now=15400.0,
                last_activity=1000.0,
                timeout=1800,
                interactive=False,
                busy=True,
            )
            is False
        )
        # Past 8x timeout -> suspended
        assert (
            should_suspend(
                now=15401.0,
                last_activity=1000.0,
                timeout=1800,
                interactive=False,
                busy=True,
            )
            is True
        )

    def test_busy_and_interactive_gets_eight_times_timeout(self) -> None:
        # Both busy and interactive -> 8x wins (not 4x, not 32x)
        assert (
            should_suspend(
                now=15400.0,
                last_activity=1000.0,
                timeout=1800,
                interactive=True,
                busy=True,
            )
            is False
        )
        assert (
            should_suspend(
                now=15401.0,
                last_activity=1000.0,
                timeout=1800,
                interactive=True,
                busy=True,
            )
            is True
        )


# ── check_idle_windows reaper tests ──────────────────────────────────────


class TestCheckIdleWindows:
    @pytest.mark.asyncio
    async def test_suspends_idle_window_and_keeps_binding(
        self, isolated_session_manager: SessionManager, monkeypatch
    ) -> None:
        sm = isolated_session_manager
        ws = sm.get_window_state("@3")
        ws.session_id = "11111111-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        ws.window_name = "proj"
        sm.bind_thread(1, 42, "@3", window_name="proj")
        sm.record_window_activity("@3", timestamp=1000.0)

        with (
            patch("ccbot.handlers.idle_stop.session_manager", sm),
            patch("ccbot.handlers.idle_stop.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.idle_stop.config") as mock_cfg,
        ):
            mock_cfg.idle_timeout = 1800
            mock_tmux.list_windows = AsyncMock(
                return_value=[TmuxWindow("@3", "proj", "/proj")]
            )
            mock_tmux.capture_pane = AsyncMock(return_value="normal prompt\n❯ ")
            mock_tmux.kill_window = AsyncMock(return_value=True)

            suspended = await check_idle_windows(now=3000.0)

        assert suspended == ["@3"]
        mock_tmux.kill_window.assert_called_once_with("@3")
        # Binding and window state kept, marked suspended
        assert sm.get_window_for_thread(1, 42) == "@3"
        assert sm.window_states["@3"].suspended is True
        assert (
            sm.window_states["@3"].session_id == "11111111-2222-3333-4444-555555555555"
        )
        assert sm.window_states["@3"].cwd == "/proj"

    @pytest.mark.asyncio
    async def test_skips_interactive_ui_until_4x_timeout(
        self,
        isolated_session_manager: SessionManager,
        sample_pane_permission: str,
    ) -> None:
        sm = isolated_session_manager
        ws = sm.get_window_state("@4")
        ws.session_id = "11111111-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        sm.bind_thread(1, 42, "@4", window_name="proj")
        sm.record_window_activity("@4", timestamp=1000.0)

        with (
            patch("ccbot.handlers.idle_stop.session_manager", sm),
            patch("ccbot.handlers.idle_stop.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.idle_stop.config") as mock_cfg,
        ):
            mock_cfg.idle_timeout = 1800
            mock_tmux.list_windows = AsyncMock(
                return_value=[TmuxWindow("@4", "proj", "/proj")]
            )
            mock_tmux.capture_pane = AsyncMock(return_value=sample_pane_permission)
            mock_tmux.kill_window = AsyncMock(return_value=True)

            # At 2x timeout (idle=3600s) -> skipped due to interactive UI
            suspended = await check_idle_windows(now=4600.0)
            assert suspended == []
            mock_tmux.kill_window.assert_not_called()
            assert sm.window_states["@4"].suspended is False

            # Past 4x timeout (idle=7201s) -> suspended
            suspended = await check_idle_windows(now=8201.0)
            assert suspended == ["@4"]
            mock_tmux.kill_window.assert_called_once_with("@4")
            assert sm.window_states["@4"].suspended is True

    @pytest.mark.asyncio
    async def test_skips_busy_session_until_8x_timeout(
        self,
        isolated_session_manager: SessionManager,
        sample_pane_status_line: str,
    ) -> None:
        sm = isolated_session_manager
        ws = sm.get_window_state("@5")
        ws.session_id = "11111111-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        sm.bind_thread(1, 42, "@5", window_name="proj")
        sm.record_window_activity("@5", timestamp=1000.0)

        with (
            patch("ccbot.handlers.idle_stop.session_manager", sm),
            patch("ccbot.handlers.idle_stop.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.idle_stop.config") as mock_cfg,
        ):
            mock_cfg.idle_timeout = 1800
            mock_tmux.list_windows = AsyncMock(
                return_value=[TmuxWindow("@5", "proj", "/proj")]
            )
            mock_tmux.capture_pane = AsyncMock(return_value=sample_pane_status_line)
            mock_tmux.kill_window = AsyncMock(return_value=True)

            # At 5x timeout (idle=9000s) -> still skipped because busy (spinner)
            suspended = await check_idle_windows(now=10000.0)
            assert suspended == []
            mock_tmux.kill_window.assert_not_called()
            assert sm.window_states["@5"].suspended is False

            # Past 8x timeout (idle=14401s) -> eventually suspended
            suspended = await check_idle_windows(now=15401.0)
            assert suspended == ["@5"]
            mock_tmux.kill_window.assert_called_once_with("@5")
            assert sm.window_states["@5"].suspended is True

    @pytest.mark.asyncio
    async def test_disabled_timeout_is_noop(
        self, isolated_session_manager: SessionManager
    ) -> None:
        sm = isolated_session_manager
        with (
            patch("ccbot.handlers.idle_stop.session_manager", sm),
            patch("ccbot.handlers.idle_stop.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.idle_stop.config") as mock_cfg,
        ):
            mock_cfg.idle_timeout = 0
            mock_tmux.list_windows = AsyncMock()
            assert await check_idle_windows(now=99999.0) == []
            mock_tmux.list_windows.assert_not_called()


# ── Auto-resume decision tests ───────────────────────────────────────────


class TestAutoResume:
    @pytest.mark.asyncio
    async def test_text_handler_resumes_suspended_session(
        self, isolated_session_manager: SessionManager
    ) -> None:
        """Bound + missing window + session_id/cwd present → auto-resume & deliver."""
        sm = isolated_session_manager
        sid = "11111111-2222-3333-4444-555555555555"
        ws = sm.get_window_state("@3")
        ws.session_id = sid
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = True
        sm.bind_thread(1, 42, "@3", window_name="proj")

        update = _make_text_update("continue please")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.enqueue_status_update", new_callable=AsyncMock),
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                sm, "override_session_map_entry", new_callable=AsyncMock
            ) as mock_override,
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window 'proj' at /proj", "proj", "@9")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import text_handler

            await text_handler(update, context)

        # Sent resuming status line
        mock_reply.assert_any_call(update.message, "▶️ Resuming session…")
        # Created window with resume_session_id in same cwd
        mock_tmux.create_window.assert_called_once_with(
            "/proj",
            window_name="proj",
            resume_session_id=sid,
            reserved_ids={"@3"},
        )
        # Rebound to new window ID, old state removed, suspended cleared
        assert sm.get_window_for_thread(1, 42) == "@9"
        assert "@3" not in sm.window_states
        assert sm.window_states["@9"].suspended is False
        mock_override.assert_called_once()
        # Delivered original message to new window ID
        mock_send.assert_called_once_with("@9", "continue please")

    @pytest.mark.asyncio
    async def test_text_handler_resumes_dead_unsuspended_process(
        self, isolated_session_manager: SessionManager
    ) -> None:
        """Window died externally (suspended=False) with session_id/cwd → still resumes."""
        sm = isolated_session_manager
        sid = "22222222-2222-3333-4444-555555555555"
        ws = sm.get_window_state("@5")
        ws.session_id = sid
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = False
        sm.bind_thread(1, 42, "@5", window_name="proj")

        update = _make_text_update("hello again")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.enqueue_status_update", new_callable=AsyncMock),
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
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window 'proj' at /proj", "proj", "@10")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_reply.assert_any_call(update.message, "▶️ Resuming session…")
        assert sm.get_window_for_thread(1, 42) == "@10"
        mock_send.assert_called_once_with("@10", "hello again")

    @pytest.mark.asyncio
    async def test_text_handler_missing_session_id_falls_back_to_unbind(
        self, isolated_session_manager: SessionManager
    ) -> None:
        """Bound + window missing + no session_id → old unbind path."""
        sm = isolated_session_manager
        sm.bind_thread(1, 42, "@6", window_name="orphan")
        sm.window_states["@6"] = WindowState(session_id="", cwd="/proj")

        update = _make_text_update("hello")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock()

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_tmux.create_window.assert_not_called()
        assert sm.get_window_for_thread(1, 42) is None
        assert "@6" not in sm.window_states
        mock_reply.assert_called_once()
        reply_text = mock_reply.call_args.args[1]
        assert "no longer exists. Binding removed." in reply_text

    @pytest.mark.asyncio
    async def test_resume_failure_falls_back_to_unbind(
        self, isolated_session_manager: SessionManager
    ) -> None:
        """If create_window fails during resume, fall back to unbind + error."""
        sm = isolated_session_manager
        ws = sm.get_window_state("@7")
        ws.session_id = "33333333-2222-3333-4444-555555555555"
        ws.cwd = "/missing/dir"
        ws.window_name = "gone"
        ws.suspended = True
        sm.bind_thread(1, 42, "@7", window_name="gone")

        update = _make_text_update("hello")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock(
                return_value=(False, "Directory does not exist: /missing/dir", "", "")
            )

            from ccbot.bot import text_handler

            await text_handler(update, context)

        assert sm.get_window_for_thread(1, 42) is None
        reply_texts = [call.args[1] for call in mock_reply.call_args_list]
        assert any("no longer exists. Binding removed." in t for t in reply_texts)

    @pytest.mark.asyncio
    async def test_forward_command_handler_resumes_suspended(
        self, isolated_session_manager: SessionManager
    ) -> None:
        sm = isolated_session_manager
        sid = "44444444-2222-3333-4444-555555555555"
        ws = sm.get_window_state("@8")
        ws.session_id = sid
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = True
        sm.bind_thread(1, 42, "@8", window_name="proj")

        update = _make_text_update("/cost")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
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
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created", "proj", "@12")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import forward_command_handler

            await forward_command_handler(update, context)

        mock_reply.assert_any_call(update.message, "▶️ Resuming session…")
        mock_send.assert_called_once_with("@12", "/cost")
        assert sm.get_window_for_thread(1, 42) == "@12"

    @pytest.mark.asyncio
    async def test_photo_handler_resumes_suspended(
        self, isolated_session_manager: SessionManager, tmp_path
    ) -> None:
        sm = isolated_session_manager
        sid = "66666666-2222-3333-4444-555555555555"
        ws = sm.get_window_state("@11")
        ws.session_id = sid
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = True
        sm.bind_thread(1, 42, "@11", window_name="proj")

        update = _make_text_update("")
        photo_mock = MagicMock()
        photo_mock.file_unique_id = "uniq1"
        tg_file = AsyncMock()
        photo_mock.get_file = AsyncMock(return_value=tg_file)
        update.message.photo = [photo_mock]
        update.message.caption = "look at this"
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot._IMAGES_DIR", tmp_path),
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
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
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created", "proj", "@14")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import photo_handler

            await photo_handler(update, context)

        mock_reply.assert_any_call(update.message, "▶️ Resuming session…")
        assert sm.get_window_for_thread(1, 42) == "@14"
        mock_send.assert_called_once()
        assert mock_send.call_args.args[0] == "@14"
        assert "look at this" in mock_send.call_args.args[1]

    @pytest.mark.asyncio
    async def test_voice_handler_resumes_suspended(
        self, isolated_session_manager: SessionManager
    ) -> None:
        sm = isolated_session_manager
        sid = "77777777-2222-3333-4444-555555555555"
        ws = sm.get_window_state("@13")
        ws.session_id = sid
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = True
        sm.bind_thread(1, 42, "@13", window_name="proj")

        update = _make_text_update("")
        voice_file = AsyncMock()
        voice_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"ogg"))
        update.message.voice = MagicMock()
        update.message.voice.get_file = AsyncMock(return_value=voice_file)
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch(
                "ccbot.bot.transcribe_voice",
                new_callable=AsyncMock,
                return_value="run tests",
            ),
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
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
            mock_cfg.openai_api_key = "sk-test"
            mock_cfg.quiet_notices = False
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created", "proj", "@16")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import voice_handler

            await voice_handler(update, context)

        mock_reply.assert_any_call(update.message, "▶️ Resuming session…")
        assert sm.get_window_for_thread(1, 42) == "@16"
        mock_send.assert_called_once_with("@16", "run tests")

    @pytest.mark.asyncio
    async def test_voice_handler_allows_transcribe_command_without_openai_key(
        self, isolated_session_manager: SessionManager
    ) -> None:
        sm = isolated_session_manager
        sm.bind_thread(1, 42, "@17", window_name="proj")

        update = _make_text_update("")
        voice_file = AsyncMock()
        voice_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"ogg"))
        update.message.voice = MagicMock()
        update.message.voice.get_file = AsyncMock(return_value=voice_file)
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch(
                "ccbot.bot.transcribe_voice",
                new_callable=AsyncMock,
                return_value="local transcript",
            ),
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.openai_api_key = ""
            mock_cfg.transcribe_command = "/usr/local/bin/transcribe"
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@17", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_READY_PANE)

            from ccbot.bot import voice_handler

            await voice_handler(update, context)

        mock_send.assert_called_once_with("@17", "local transcript")

    @pytest.mark.asyncio
    async def test_topic_closed_handler_cleans_up_suspended_topic(
        self, isolated_session_manager: SessionManager
    ) -> None:
        sm = isolated_session_manager
        ws = sm.get_window_state("@9")
        ws.session_id = "55555555-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = True
        sm.bind_thread(1, 42, "@9", window_name="proj")

        update = _make_text_update("")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.clear_topic_state", new_callable=AsyncMock) as mock_clear,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.kill_window = AsyncMock()

            from ccbot.bot import topic_closed_handler

            await topic_closed_handler(update, context)

        mock_tmux.kill_window.assert_not_called()
        assert sm.get_window_for_thread(1, 42) is None
        assert "@9" not in sm.window_states
        mock_clear.assert_called_once()


# ── CCBOT_DEFAULT_DIR tests ──────────────────────────────────────────────


class TestDefaultWorkDir:
    @pytest.mark.asyncio
    async def test_unbound_topic_uses_default_dir_when_no_unbound_windows(
        self, isolated_session_manager: SessionManager
    ) -> None:
        sm = isolated_session_manager
        update = _make_text_update("start working on this")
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
        mock_send.assert_called_once_with("@15", "start working on this")
        assert any("Created" in call.args[1] for call in mock_reply.call_args_list)

    @pytest.mark.asyncio
    async def test_unbound_topic_shows_window_picker_when_unbound_windows_exist(
        self, isolated_session_manager: SessionManager
    ) -> None:
        sm = isolated_session_manager
        update = _make_text_update("hello")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
        ):
            mock_cfg.default_dir = "/workspace/default"
            mock_tmux.list_windows = AsyncMock(
                return_value=[TmuxWindow("@20", "existing", "/other")]
            )
            mock_tmux.create_window = AsyncMock()

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_tmux.create_window.assert_not_called()
        assert "Bind to Existing Window" in mock_reply.call_args.args[1]

    @pytest.mark.asyncio
    async def test_unbound_topic_shows_directory_browser_when_default_dir_unset(
        self, isolated_session_manager: SessionManager
    ) -> None:
        sm = isolated_session_manager
        update = _make_text_update("hello")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
        ):
            mock_cfg.default_dir = None
            mock_tmux.list_windows = AsyncMock(return_value=[])
            mock_tmux.create_window = AsyncMock()

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_tmux.create_window.assert_not_called()
        assert "Select Working Directory" in mock_reply.call_args.args[1]


# ── Status polling suspended handling ────────────────────────────────────


class TestStatusPollingSuspended:
    @pytest.mark.asyncio
    async def test_update_status_message_skips_suspended_window(
        self, isolated_session_manager: SessionManager
    ) -> None:
        from ccbot.handlers.status_polling import update_status_message

        sm = isolated_session_manager
        ws = sm.get_window_state("@3")
        ws.session_id = "11111111-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        ws.suspended = True

        bot = AsyncMock()
        with (
            patch("ccbot.handlers.status_polling.session_manager", sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.enqueue_status_update",
                new_callable=AsyncMock,
            ) as mock_enqueue,
        ):
            mock_tmux.find_window_by_id = AsyncMock()

            await update_status_message(bot, user_id=1, window_id="@3", thread_id=42)

        mock_tmux.find_window_by_id.assert_not_called()
        mock_enqueue.assert_not_called()
