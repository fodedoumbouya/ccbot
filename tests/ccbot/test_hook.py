"""Tests for Claude Code session tracking hook."""

import io
import json
import os
import subprocess
import sys
from typing import ClassVar

import pytest

from ccbot import hook
from ccbot.hook import (
    _UUID_RE,
    _is_hook_installed,
    _is_nested_session,
    hook_main,
)


class TestUuidRegex:
    @pytest.mark.parametrize(
        "value",
        [
            "550e8400-e29b-41d4-a716-446655440000",
            "00000000-0000-0000-0000-000000000000",
            "abcdef01-2345-6789-abcd-ef0123456789",
        ],
        ids=["standard", "all-zeros", "all-hex"],
    )
    def test_valid_uuid_matches(self, value: str) -> None:
        assert _UUID_RE.match(value) is not None

    @pytest.mark.parametrize(
        "value",
        [
            "not-a-uuid",
            "550e8400-e29b-41d4-a716",
            "550e8400-e29b-41d4-a716-44665544000g",
            "",
        ],
        ids=["gibberish", "truncated", "invalid-hex-char", "empty"],
    )
    def test_invalid_uuid_no_match(self, value: str) -> None:
        assert _UUID_RE.match(value) is None


class TestIsHookInstalled:
    def test_hook_present(self) -> None:
        settings = {
            "hooks": {
                "SessionStart": [
                    {
                        "hooks": [
                            {"type": "command", "command": "ccbot hook", "timeout": 5}
                        ]
                    }
                ]
            }
        }
        assert _is_hook_installed(settings) is True

    def test_no_hooks_key(self) -> None:
        assert _is_hook_installed({}) is False

    def test_different_hook_command(self) -> None:
        settings = {
            "hooks": {
                "SessionStart": [
                    {"hooks": [{"type": "command", "command": "other-tool hook"}]}
                ]
            }
        }
        assert _is_hook_installed(settings) is False

    def test_full_path_matches(self) -> None:
        settings = {
            "hooks": {
                "SessionStart": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": "/usr/bin/ccbot hook",
                                "timeout": 5,
                            }
                        ]
                    }
                ]
            }
        }
        assert _is_hook_installed(settings) is True


class TestHookMainValidation:
    def _run_hook_main(
        self, monkeypatch: pytest.MonkeyPatch, payload: dict, *, tmux_pane: str = ""
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["ccbot", "hook"])
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        if tmux_pane:
            monkeypatch.setenv("TMUX_PANE", tmux_pane)
        else:
            monkeypatch.delenv("TMUX_PANE", raising=False)
        hook_main()

    def test_missing_session_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        self._run_hook_main(
            monkeypatch,
            {"cwd": "/tmp", "hook_event_name": "SessionStart"},
        )
        assert not (tmp_path / "session_map.json").exists()

    def test_invalid_uuid_format(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        self._run_hook_main(
            monkeypatch,
            {
                "session_id": "not-a-uuid",
                "cwd": "/tmp",
                "hook_event_name": "SessionStart",
            },
        )
        assert not (tmp_path / "session_map.json").exists()

    def test_relative_cwd(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        self._run_hook_main(
            monkeypatch,
            {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "cwd": "relative/path",
                "hook_event_name": "SessionStart",
            },
        )
        assert not (tmp_path / "session_map.json").exists()

    def test_non_session_start_event(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        self._run_hook_main(
            monkeypatch,
            {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "cwd": "/tmp",
                "hook_event_name": "Stop",
            },
        )
        assert not (tmp_path / "session_map.json").exists()


class TestIsNestedSession:
    # hook(50) -> sh(40) -> claude(30) -> bash(20, pane) -> tmux(10)
    DIRECT: ClassVar[dict[int, tuple[int, str]]] = {
        50: (40, "ccbot"),
        40: (30, "sh"),
        30: (20, "claude"),
        20: (10, "bash"),
        10: (1, "tmux: server"),
    }

    def test_direct_session(self) -> None:
        assert _is_nested_session(self.DIRECT, 50, 20) is False

    def test_claude_is_pane_process(self) -> None:
        assert _is_nested_session(self.DIRECT, 50, 30) is False

    @pytest.mark.parametrize("pane_pid", [20, 30])
    def test_nested_session(self, pane_pid: int) -> None:
        processes = self.DIRECT | {
            90: (80, "ccbot"),
            80: (70, "claude"),
            70: (30, "bash"),
        }
        assert _is_nested_session(processes, 90, pane_pid) is True

    def test_detached_session(self) -> None:
        processes = self.DIRECT | {90: (80, "ccbot"), 80: (1, "claude")}
        assert _is_nested_session(processes, 90, 20) is True

    def test_unknown_processes_are_not_nested(self) -> None:
        assert _is_nested_session({}, 50, 20) is False

    def test_cycle_ends(self) -> None:
        processes = {50: (40, "a"), 40: (50, "b"), 20: (1, "bash")}
        assert _is_nested_session(processes, 50, 20) is True


class TestHookMainNested:
    SESSION_ID = "550e8400-e29b-41d4-a716-446655440000"

    def _run(self, monkeypatch: pytest.MonkeyPatch, tmp_path, *, nested: bool) -> None:
        pid = os.getpid()
        processes = {pid: (30, "ccbot"), 30: (20, "claude"), 20: (1, "bash")}
        if nested:
            processes |= {30: (25, "claude"), 25: (20, "claude")}
        monkeypatch.setattr(hook, "_read_processes", lambda: processes)
        monkeypatch.setattr(
            hook.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(a, 0, "ccbot:@5:20:my:topic\n"),
        )
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        monkeypatch.setenv("TMUX_PANE", "%1")
        monkeypatch.setattr(sys, "argv", ["ccbot", "hook"])
        payload = {
            "session_id": self.SESSION_ID,
            "cwd": "/tmp",
            "hook_event_name": "SessionStart",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        hook_main()

    def test_direct_session_is_registered(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        self._run(monkeypatch, tmp_path, nested=False)
        assert json.loads((tmp_path / "session_map.json").read_text()) == {
            "ccbot:@5": {
                "session_id": self.SESSION_ID,
                "cwd": "/tmp",
                "window_name": "my:topic",
            }
        }

    def test_nested_session_keeps_the_map(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        map_file = tmp_path / "session_map.json"
        map_file.write_text('{"ccbot:@5": {"session_id": "outer"}}')
        self._run(monkeypatch, tmp_path, nested=True)
        assert map_file.read_text() == '{"ccbot:@5": {"session_id": "outer"}}'
