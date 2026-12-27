"""Tests for transcript deletion when topics are closed or deleted.

Verifies SessionManager.delete_session_transcript safety invariants
(UUID check, projects-dir containment, symlink refusal, config toggle)
and end-to-end wiring from topic_closed_handler and status_polling's
deleted-topic probe branch.
"""

import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import BadRequest

from ccbot import session as session_mod
from ccbot.session import SessionManager

VALID_UUID = "11111111-2222-3333-4444-555555555555"
OTHER_UUID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


@pytest.fixture
def isolated_sm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionManager:
    """Create an isolated SessionManager with a temporary projects directory."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    monkeypatch.setattr(session_mod.config, "state_file", tmp_path / "state.json")
    monkeypatch.setattr(
        session_mod.config, "session_map_file", tmp_path / "session_map.json"
    )
    monkeypatch.setattr(session_mod.config, "claude_projects_path", projects_dir)
    monkeypatch.setattr(session_mod.config, "delete_transcripts", True)
    # Never touch a real deja index from the tests
    monkeypatch.setattr(session_mod.shutil, "which", lambda _name: None)
    return SessionManager()


def _create_transcript(
    projects_dir: Path,
    cwd: str,
    session_id: str,
    *,
    with_sibling_dir: bool = True,
) -> tuple[Path, Path]:
    encoded = SessionManager._encode_cwd(cwd)
    proj = projects_dir / encoded
    proj.mkdir(parents=True, exist_ok=True)
    jsonl = proj / f"{session_id}.jsonl"
    jsonl.write_text('{"type": "summary", "summary": "test"}\n')
    sibling = proj / session_id
    if with_sibling_dir:
        sibling.mkdir(exist_ok=True)
        (sibling / "agent-1.jsonl").write_text('{"type": "assistant"}\n')
    return jsonl, sibling


class TestForgetInDeja:
    def test_forgets_deleted_session(
        self, isolated_sm: SessionManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _create_transcript(
            session_mod.config.claude_projects_path, "/work/app", VALID_UUID
        )
        monkeypatch.setattr(session_mod.shutil, "which", lambda _name: "/bin/deja")
        with patch.object(session_mod.subprocess, "Popen") as popen:
            assert isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")
        assert popen.call_args.args[0] == [
            "/bin/deja",
            "forget",
            "--session",
            VALID_UUID,
        ]

    def test_not_called_when_nothing_deleted_or_deja_missing(
        self, isolated_sm: SessionManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with patch.object(session_mod.subprocess, "Popen") as popen:
            _create_transcript(
                session_mod.config.claude_projects_path, "/work/app", OTHER_UUID
            )
            assert isolated_sm.delete_session_transcript(OTHER_UUID, "/work/app")
            monkeypatch.setattr(session_mod.shutil, "which", lambda _name: "/bin/deja")
            assert not isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")
        popen.assert_not_called()

    def test_start_failure_does_not_raise(
        self, isolated_sm: SessionManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _create_transcript(
            session_mod.config.claude_projects_path, "/work/app", VALID_UUID
        )
        monkeypatch.setattr(session_mod.shutil, "which", lambda _name: "/bin/deja")
        with patch.object(session_mod.subprocess, "Popen", side_effect=OSError("x")):
            assert isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")


class TestDeleteSessionTranscript:
    def test_removes_jsonl_and_sibling_dir_and_logs_info(
        self, isolated_sm: SessionManager, caplog: pytest.LogCaptureFixture
    ) -> None:
        projects_dir = session_mod.config.claude_projects_path
        jsonl, sibling = _create_transcript(projects_dir, "/work/app", VALID_UUID)
        other_jsonl, other_sibling = _create_transcript(
            projects_dir, "/work/app", OTHER_UUID
        )

        with caplog.at_level(logging.INFO, logger="ccbot.session"):
            deleted = isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")

        assert deleted is True
        assert not jsonl.exists()
        assert not sibling.exists()
        # Unrelated session files stay intact
        assert other_jsonl.exists()
        assert other_sibling.exists()
        assert any(
            rec.levelno == logging.INFO and VALID_UUID in rec.getMessage()
            for rec in caplog.records
        )

    def test_removes_jsonl_without_sibling_dir(
        self, isolated_sm: SessionManager
    ) -> None:
        projects_dir = session_mod.config.claude_projects_path
        jsonl, sibling = _create_transcript(
            projects_dir, "/work/app", VALID_UUID, with_sibling_dir=False
        )

        deleted = isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")

        assert deleted is True
        assert not jsonl.exists()
        assert not sibling.exists()

    @pytest.mark.parametrize(
        "bad_id",
        ["", "not-a-uuid", "../escape", "sessions-index", "*", "1234"],
    )
    def test_non_uuid_session_id_ignored(
        self, isolated_sm: SessionManager, bad_id: str
    ) -> None:
        projects_dir = session_mod.config.claude_projects_path
        proj = projects_dir / "-work-app"
        proj.mkdir(parents=True, exist_ok=True)
        # Create a regular file matching a non-UUID name if valid filename
        if bad_id and "/" not in bad_id and bad_id != "*":
            victim = proj / f"{bad_id}.jsonl"
            victim.write_text("{}\n")
        else:
            victim = proj / "keep.jsonl"
            victim.write_text("{}\n")

        deleted = isolated_sm.delete_session_transcript(bad_id, "/work/app")

        assert deleted is False
        assert victim.exists()

    def test_path_outside_projects_dir_refused(
        self, isolated_sm: SessionManager, tmp_path: Path
    ) -> None:
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        outside_file = outside_dir / f"{VALID_UUID}.jsonl"
        outside_file.write_text("{}\n")
        outside_sibling = outside_dir / VALID_UUID
        outside_sibling.mkdir()
        (outside_sibling / "sub.jsonl").write_text("{}\n")

        with patch.object(isolated_sm, "find_session_file", return_value=outside_file):
            deleted = isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")

        assert deleted is False
        assert outside_file.exists()
        assert outside_sibling.exists()

    def test_symlink_jsonl_pointing_outside_refused(
        self, isolated_sm: SessionManager, tmp_path: Path
    ) -> None:
        projects_dir = session_mod.config.claude_projects_path
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        target = outside_dir / f"{VALID_UUID}.jsonl"
        target.write_text("{}\n")

        proj = projects_dir / "-work-app"
        proj.mkdir(parents=True)
        link = proj / f"{VALID_UUID}.jsonl"
        link.symlink_to(target)

        deleted = isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")

        assert deleted is False
        assert target.exists()
        assert link.is_symlink()

    def test_symlink_project_dir_pointing_outside_refused(
        self, isolated_sm: SessionManager, tmp_path: Path
    ) -> None:
        projects_dir = session_mod.config.claude_projects_path
        outside_dir = tmp_path / "outside_proj"
        outside_dir.mkdir()
        target = outside_dir / f"{VALID_UUID}.jsonl"
        target.write_text("{}\n")

        link_proj = projects_dir / "-work-app"
        link_proj.symlink_to(outside_dir)

        deleted = isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")

        assert deleted is False
        assert target.exists()

    def test_symlink_sibling_dir_pointing_outside_refused(
        self, isolated_sm: SessionManager, tmp_path: Path
    ) -> None:
        projects_dir = session_mod.config.claude_projects_path
        outside_dir = tmp_path / "outside_sub"
        outside_dir.mkdir()
        secret = outside_dir / "keep.txt"
        secret.write_text("important")

        jsonl, _ = _create_transcript(
            projects_dir, "/work/app", VALID_UUID, with_sibling_dir=False
        )
        sibling_link = jsonl.parent / VALID_UUID
        sibling_link.symlink_to(outside_dir)

        deleted = isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")

        assert deleted is True
        assert not jsonl.exists()
        # External target directory must never be followed or deleted
        assert outside_dir.exists()
        assert secret.exists()
        assert sibling_link.is_symlink()

    def test_disabled_flag_keeps_files(
        self, isolated_sm: SessionManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        projects_dir = session_mod.config.claude_projects_path
        jsonl, sibling = _create_transcript(projects_dir, "/work/app", VALID_UUID)
        monkeypatch.setattr(session_mod.config, "delete_transcripts", False)

        deleted = isolated_sm.delete_session_transcript(VALID_UUID, "/work/app")

        assert deleted is False
        assert jsonl.exists()
        assert sibling.exists()


class TestTopicCloseAndDeleteTranscriptWiring:
    @pytest.mark.asyncio
    async def test_topic_closed_handler_deletes_transcript(
        self, isolated_sm: SessionManager
    ) -> None:
        projects_dir = session_mod.config.claude_projects_path
        jsonl, sibling = _create_transcript(projects_dir, "/work/app", VALID_UUID)

        ws = isolated_sm.get_window_state("@7")
        ws.session_id = VALID_UUID
        ws.cwd = "/work/app"
        ws.window_name = "app"
        isolated_sm.bind_thread(1, 42, "@7", window_name="app")

        update = MagicMock()
        update.effective_user = MagicMock(id=1)
        update.message = MagicMock(message_thread_id=42)
        context = MagicMock()
        context.bot = AsyncMock()
        context.user_data = {}

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", isolated_sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.clear_topic_state", new_callable=AsyncMock),
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.kill_window = AsyncMock()

            from ccbot.bot import topic_closed_handler

            await topic_closed_handler(update, context)

        assert "@7" not in isolated_sm.window_states
        assert not jsonl.exists()
        assert not sibling.exists()

    @pytest.mark.asyncio
    async def test_topic_deleted_probe_deletes_transcript(
        self, isolated_sm: SessionManager
    ) -> None:
        from ccbot.handlers.status_polling import (
            _missing_topic_strikes,
            _probe_topics,
        )

        _missing_topic_strikes.clear()
        projects_dir = session_mod.config.claude_projects_path
        jsonl, sibling = _create_transcript(projects_dir, "/work/app", VALID_UUID)

        ws = isolated_sm.get_window_state("@8")
        ws.session_id = VALID_UUID
        ws.cwd = "/work/app"
        ws.window_name = "app"
        isolated_sm.bind_thread(1, 55, "@8", window_name="app")

        bot = AsyncMock()
        bot.edit_message_reply_markup = AsyncMock(
            side_effect=BadRequest("Bad Request: message to edit not found")
        )

        with (
            patch("ccbot.handlers.status_polling.session_manager", isolated_sm),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.status_polling.clear_topic_state",
                new_callable=AsyncMock,
            ),
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.kill_window = AsyncMock()

            # Strike 1: not yet confirmed deleted
            await _probe_topics(bot)
            assert isolated_sm.get_window_for_thread(1, 55) == "@8"
            assert jsonl.exists()
            assert sibling.exists()

            # Strike 2: confirmed deleted — cleans up state and transcript
            await _probe_topics(bot)

        assert isolated_sm.get_window_for_thread(1, 55) is None
        assert "@8" not in isolated_sm.window_states
        assert not jsonl.exists()
        assert not sibling.exists()
