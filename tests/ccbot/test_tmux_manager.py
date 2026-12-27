"""Tests for TmuxManager window creation and shell-pane input guards.

Covers:
  - create_window starting Claude with `exec` and setting `remain-on-exit` off.
  - Refusing to deliver input when the pane's current command is an interactive
    shell (bash, sh, zsh, fish, dash), both in TmuxManager.send_keys and
    SessionManager.send_to_window.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import ccbot.session as session_mod
import ccbot.tmux_manager as tmux_mod
from ccbot.session import SessionManager
from ccbot.tmux_manager import TmuxManager, is_shell_command


def _make_mock_session(
    window_id: str = "@1",
    window_name: str = "proj",
    pane_command: str = "claude",
    cwd: str = "/tmp/proj",
) -> tuple[MagicMock, MagicMock, MagicMock]:
    """Build mocked libtmux (session, window, pane) objects."""
    pane = MagicMock()
    pane.pane_current_command = pane_command
    pane.pane_current_path = cwd

    window = MagicMock()
    window.window_id = window_id
    window.window_name = window_name
    window.active_pane = pane

    windows_list = MagicMock()
    windows_list.__iter__.return_value = iter([window])
    windows_list.get.return_value = window

    session = MagicMock()
    session.windows = windows_list
    session.new_window.return_value = window
    return session, window, pane


class TestIsShellCommand:
    @pytest.mark.parametrize(
        "cmd",
        ["bash", "sh", "zsh", "fish", "dash", "-bash", "-zsh", "/bin/bash"],
    )
    def test_detects_shells(self, cmd: str) -> None:
        assert is_shell_command(cmd) is True

    @pytest.mark.parametrize("cmd", ["claude", "node", "2.1.76", "", None])
    def test_allows_non_shells(self, cmd: str | None) -> None:
        assert is_shell_command(cmd) is False


class TestCreateWindow:
    @pytest.mark.asyncio
    async def test_starts_claude_with_exec_and_disables_remain_on_exit(
        self, tmp_path, monkeypatch
    ) -> None:
        session, window, pane = _make_mock_session(window_id="@7", window_name="proj")
        mgr = TmuxManager(session_name="test")
        monkeypatch.setattr(mgr, "get_or_create_session", lambda: session)
        monkeypatch.setattr(mgr, "find_window_by_name", AsyncMock(return_value=None))
        monkeypatch.setattr(tmux_mod.config, "claude_command", "claude")

        ok, _msg, wname, wid = await mgr.create_window(
            str(tmp_path), window_name="proj"
        )

        assert ok is True
        assert wname == "proj"
        assert wid == "@7"
        window.set_window_option.assert_any_call("allow-rename", "off")
        window.set_window_option.assert_any_call("remain-on-exit", "off")
        pane.send_keys.assert_called_once_with("exec claude", enter=True)

    @pytest.mark.asyncio
    async def test_resume_uses_exec_with_uuid(self, tmp_path, monkeypatch) -> None:
        session, _window, pane = _make_mock_session(window_id="@8", window_name="proj")
        mgr = TmuxManager(session_name="test")
        monkeypatch.setattr(mgr, "get_or_create_session", lambda: session)
        monkeypatch.setattr(mgr, "find_window_by_name", AsyncMock(return_value=None))
        monkeypatch.setattr(tmux_mod.config, "claude_command", "claude")

        sid = "11111111-2222-3333-4444-555555555555"
        ok, _msg, _wname, _wid = await mgr.create_window(
            str(tmp_path), window_name="proj", resume_session_id=sid
        )

        assert ok is True
        pane.send_keys.assert_called_once_with(
            f"exec claude --resume {sid}", enter=True
        )

    @pytest.mark.asyncio
    async def test_never_takes_the_id_of_a_topic_window(
        self, tmp_path, monkeypatch
    ) -> None:
        session, taken, taken_pane = _make_mock_session(window_id="@1")
        _s, free, free_pane = _make_mock_session(window_id="@2")
        session.new_window.side_effect = [taken, free]
        mgr = TmuxManager(session_name="test")
        monkeypatch.setattr(mgr, "get_or_create_session", lambda: session)
        monkeypatch.setattr(mgr, "find_window_by_name", AsyncMock(return_value=None))

        ok, _msg, _wname, wid = await mgr.create_window(
            str(tmp_path), reserved_ids={"@1", "@36"}
        )

        assert ok is True
        assert wid == "@2"
        taken.kill.assert_called_once()
        taken_pane.send_keys.assert_not_called()
        free.kill.assert_not_called()
        free_pane.send_keys.assert_called_once()

    @pytest.mark.asyncio
    async def test_rejects_non_uuid_resume_id(self, tmp_path, monkeypatch) -> None:
        session, _window, pane = _make_mock_session()
        mgr = TmuxManager(session_name="test")
        monkeypatch.setattr(mgr, "get_or_create_session", lambda: session)

        ok, msg, _wname, _wid = await mgr.create_window(
            str(tmp_path), resume_session_id="not-a-uuid; rm -rf /"
        )

        assert ok is False
        assert "Invalid session ID" in msg
        session.new_window.assert_not_called()
        pane.send_keys.assert_not_called()


class TestShellPaneGuard:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("shell", ["bash", "sh", "zsh", "fish", "dash"])
    async def test_send_to_window_refuses_shell_pane(
        self, shell: str, monkeypatch
    ) -> None:
        session, _window, pane = _make_mock_session(
            window_id="@1", window_name="proj", pane_command=shell
        )
        tm = TmuxManager(session_name="test")
        monkeypatch.setattr(tm, "get_session", lambda: session)
        monkeypatch.setattr(session_mod, "tmux_manager", tm)
        monkeypatch.setattr(SessionManager, "_load_state", lambda self: None)
        monkeypatch.setattr(SessionManager, "_save_state", lambda self: None)
        sm = SessionManager()

        ok, msg = await sm.send_to_window("@1", "rm -rf /")

        assert ok is False
        assert msg == "Claude is not running in this window"
        pane.send_keys.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("shell", ["bash", "sh", "zsh", "fish", "dash"])
    async def test_send_keys_refuses_shell_pane_literal_and_special(
        self, shell: str, monkeypatch
    ) -> None:
        session, _window, pane = _make_mock_session(
            window_id="@1", window_name="proj", pane_command=shell
        )
        tm = TmuxManager(session_name="test")
        monkeypatch.setattr(tm, "get_session", lambda: session)

        assert await tm.send_keys("@1", "echo pwned", enter=True, literal=True) is False
        assert await tm.send_keys("@1", "Enter", enter=False, literal=False) is False
        pane.send_keys.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_to_window_allows_claude_pane(self, monkeypatch) -> None:
        session, _window, pane = _make_mock_session(
            window_id="@1", window_name="proj", pane_command="claude"
        )
        tm = TmuxManager(session_name="test")
        monkeypatch.setattr(tm, "get_session", lambda: session)
        monkeypatch.setattr(session_mod, "tmux_manager", tm)
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        monkeypatch.setattr(SessionManager, "_load_state", lambda self: None)
        monkeypatch.setattr(SessionManager, "_save_state", lambda self: None)
        sm = SessionManager()

        ok, msg = await sm.send_to_window("@1", "hello claude")

        assert ok is True
        assert "Sent to" in msg
        assert pane.send_keys.call_count == 2
        pane.send_keys.assert_any_call("hello claude", enter=False, literal=True)
        pane.send_keys.assert_any_call("", enter=True, literal=False)

    @pytest.mark.asyncio
    async def test_send_to_window_catches_race_into_shell(self, monkeypatch) -> None:
        """If pane switches to a shell after find_window_by_id, send_keys still blocks."""
        pane = MagicMock()
        pane.pane_current_path = "/tmp/proj"
        # First read (list_windows): claude; subsequent reads (send_keys + refresh): bash
        commands = iter(["claude", "bash", "bash"])
        type(pane).pane_current_command = property(lambda _self: next(commands, "bash"))

        window = MagicMock()
        window.window_id = "@1"
        window.window_name = "proj"
        window.active_pane = pane

        windows_list = MagicMock()
        windows_list.__iter__.side_effect = lambda: iter([window])
        windows_list.get.return_value = window

        session = MagicMock()
        session.windows = windows_list

        tm = TmuxManager(session_name="test")
        monkeypatch.setattr(tm, "get_session", lambda: session)
        monkeypatch.setattr(session_mod, "tmux_manager", tm)
        monkeypatch.setattr(SessionManager, "_load_state", lambda self: None)
        monkeypatch.setattr(SessionManager, "_save_state", lambda self: None)
        sm = SessionManager()

        ok, msg = await sm.send_to_window("@1", "echo race")

        assert ok is False
        assert msg == "Claude is not running in this window"
        pane.send_keys.assert_not_called()


class TestReservedWindowIds:
    def test_covers_bound_and_suspended_windows(self, monkeypatch) -> None:
        mgr = SessionManager()
        monkeypatch.setattr(mgr, "_save_state", lambda: None)
        mgr.thread_bindings = {1: {100: "@36"}}
        mgr.window_states = {"@79": session_mod.WindowState(suspended=True)}

        assert mgr.get_reserved_window_ids() == {"@36", "@79"}
