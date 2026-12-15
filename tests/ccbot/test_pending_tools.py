"""Tests for per-window pending tool call tracking, stuck notices, and idle_stop.

Covers:
  - format_tool_name() stripping of mcp__<server>__ prefixes
  - PendingToolTracker state transitions (tool_use, tool_result matching by ID,
    parallel calls, reset on new user message, end_turn, ignored UI tools)
  - Notice timing at 5 min and 30 min using fake time (once per tool call)
  - check_stuck_tool_notices() sending plain text even with CCBOT_QUIET_NOTICES
  - SessionMonitor updating pending_tool_tracker across JSONL polls
  - idle_stop treating windows with a pending tool call as BUSY (8x timeout)
    and sending the plain-text stopped notice on suspension
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from ccbot import session as session_mod
from ccbot.handlers.idle_stop import check_idle_windows
from ccbot.handlers.status_polling import check_stuck_tool_notices
from ccbot.pending_tools import (
    PendingToolTracker,
    format_idle_stopped_notice,
    format_stuck_notice,
    format_tool_name,
    pending_tool_tracker,
)
from ccbot.session import SessionManager
from ccbot.session_monitor import SessionInfo, SessionMonitor
from ccbot.tmux_manager import TmuxWindow


@pytest.fixture(autouse=True)
def _clear_global_pending_tools():
    pending_tool_tracker.clear_all()
    yield
    pending_tool_tracker.clear_all()


@pytest.fixture
def isolated_sm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SessionManager:
    monkeypatch.setattr(session_mod.config, "state_file", tmp_path / "state.json")
    monkeypatch.setattr(
        session_mod.config, "session_map_file", tmp_path / "session_map.json"
    )
    monkeypatch.setattr(session_mod.config, "claude_projects_path", tmp_path)
    return SessionManager()


class TestFormatToolNameAndNotices:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (
                "mcp__inspicado__complete_authentication",
                "inspicado complete_authentication",
            ),
            ("mcp__github__create_issue", "github create_issue"),
            ("mcp__srv__a__b", "srv a__b"),
            ("Bash", "Bash"),
            ("WebFetch", "WebFetch"),
            ("mcp__no_separator", "mcp__no_separator"),
        ],
    )
    def test_format_tool_name(self, raw: str, expected: str) -> None:
        assert format_tool_name(raw) == expected

    def test_notice_strings(self) -> None:
        raw = "mcp__inspicado__complete_authentication"
        assert (
            format_stuck_notice(raw, 5)
            == "⏳ Still waiting on inspicado complete_authentication (5 min)."
        )
        assert (
            format_stuck_notice(raw, 30)
            == "⏳ Still waiting on inspicado complete_authentication (30 min). "
            "Send a message to interrupt."
        )
        assert (
            format_idle_stopped_notice(raw)
            == "⚠️ Claude was stuck on inspicado complete_authentication "
            "and was stopped. Send a message to resume."
        )


class TestPendingToolTracker:
    def test_tracks_tool_use_and_clears_on_matching_tool_result(
        self, make_jsonl_entry, make_tool_use_block, make_tool_result_block
    ) -> None:
        now = 1000.0
        tracker = PendingToolTracker(clock=lambda: now)

        tracker.process_entries(
            "@1",
            [
                make_jsonl_entry(
                    "assistant",
                    [
                        make_tool_use_block(
                            "tu_1", "mcp__inspicado__complete_authentication"
                        )
                    ],
                )
            ],
        )
        pending = tracker.get_pending_tool("@1")
        assert pending is not None
        assert pending.tool_use_id == "tu_1"
        assert pending.tool_name == "mcp__inspicado__complete_authentication"
        assert pending.started_at == 1000.0
        assert tracker.has_pending_tool("@1") is True

        # Mismatched tool_use_id does NOT clear tu_1
        tracker.process_entries(
            "@1",
            [make_jsonl_entry("user", [make_tool_result_block("tu_other", "ok")])],
        )
        assert tracker.has_pending_tool("@1") is True

        # Matching tool_use_id clears tu_1
        tracker.process_entries(
            "@1",
            [make_jsonl_entry("user", [make_tool_result_block("tu_1", "ok")])],
        )
        assert tracker.has_pending_tool("@1") is False
        assert tracker.get_pending_tool("@1") is None

    def test_resets_on_new_user_message(
        self, make_jsonl_entry, make_tool_use_block, make_text_block
    ) -> None:
        tracker = PendingToolTracker(clock=lambda: 100.0)
        tracker.process_entries(
            "@2",
            [make_jsonl_entry("assistant", [make_tool_use_block("tu_1", "Bash")])],
        )
        assert tracker.has_pending_tool("@2") is True

        # Pure system-reminder block must NOT clear pending tool
        tracker.process_entries(
            "@2",
            [
                make_jsonl_entry(
                    "user", [make_text_block("<system-reminder>note</system-reminder>")]
                )
            ],
        )
        assert tracker.has_pending_tool("@2") is True

        # Real user message resets pending tool
        tracker.process_entries(
            "@2",
            [make_jsonl_entry("user", "stop and try something else")],
        )
        assert tracker.has_pending_tool("@2") is False

    def test_parallel_tools_remain_pending_until_all_complete(
        self, make_jsonl_entry, make_tool_use_block, make_tool_result_block
    ) -> None:
        tracker = PendingToolTracker(clock=lambda: 500.0)
        tracker.process_entries(
            "@3",
            [
                make_jsonl_entry(
                    "assistant",
                    [
                        make_tool_use_block("tu_1", "Read"),
                        make_tool_use_block("tu_2", "mcp__srv__slow"),
                    ],
                )
            ],
        )
        tracker.process_entries(
            "@3",
            [make_jsonl_entry("user", [make_tool_result_block("tu_1", "data")])],
        )
        pending = tracker.get_pending_tool("@3")
        assert pending is not None
        assert pending.tool_use_id == "tu_2"
        assert pending.tool_name == "mcp__srv__slow"

        tracker.process_entries(
            "@3",
            [make_jsonl_entry("user", [make_tool_result_block("tu_2", "done")])],
        )
        assert tracker.has_pending_tool("@3") is False

    def test_ignores_interactive_ui_tools(
        self, make_jsonl_entry, make_tool_use_block
    ) -> None:
        tracker = PendingToolTracker(clock=lambda: 100.0)
        tracker.process_entries(
            "@4",
            [
                make_jsonl_entry(
                    "assistant", [make_tool_use_block("tu_ask", "AskUserQuestion")]
                ),
                make_jsonl_entry(
                    "assistant", [make_tool_use_block("tu_plan", "ExitPlanMode")]
                ),
            ],
        )
        assert tracker.has_pending_tool("@4") is False

    def test_notice_timing_five_min_and_thirty_min_once_each(self) -> None:
        fake_now = 1000.0
        tracker = PendingToolTracker(clock=lambda: fake_now)
        tracker.record_tool_use(
            "@5", "tu_1", "mcp__inspicado__complete_authentication", now=fake_now
        )

        # Before 5 min -> nothing
        assert tracker.collect_due_notice("@5", now=1000.0 + 299.0) is None

        # At 5 min -> first notice, once only
        assert (
            tracker.collect_due_notice("@5", now=1000.0 + 300.0)
            == "⏳ Still waiting on inspicado complete_authentication (5 min)."
        )
        assert tracker.collect_due_notice("@5", now=1000.0 + 600.0) is None
        assert tracker.collect_due_notice("@5", now=1000.0 + 1799.0) is None

        # At 30 min -> second notice, once only
        assert (
            tracker.collect_due_notice("@5", now=1000.0 + 1800.0)
            == "⏳ Still waiting on inspicado complete_authentication (30 min). "
            "Send a message to interrupt."
        )
        assert tracker.collect_due_notice("@5", now=1000.0 + 3600.0) is None

        # After result and a new tool call -> fresh notices fire for the new call
        tracker.record_tool_result("@5", "tu_1")
        tracker.record_tool_use("@5", "tu_2", "Bash", now=5000.0)
        assert tracker.collect_due_notice("@5", now=5299.0) is None
        assert (
            tracker.collect_due_notice("@5", now=5300.0)
            == "⏳ Still waiting on Bash (5 min)."
        )


class TestStuckToolNoticeDelivery:
    @pytest.mark.asyncio
    async def test_sends_plain_text_notices_even_with_quiet_notices(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        ws = sm.get_window_state("@7")
        ws.session_id = "11111111-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        sm.bind_thread(1, 42, "@7", window_name="proj")
        sm.set_group_chat_id(1, 42, -100123)

        pending_tool_tracker.record_tool_use(
            "@7", "tu_1", "mcp__inspicado__complete_authentication", now=1000.0
        )

        bot = AsyncMock()
        with (
            patch("ccbot.handlers.status_polling.session_manager", sm),
            patch("ccbot.handlers.status_polling.config") as mock_cfg,
        ):
            mock_cfg.quiet_notices = True

            # Before 5 min -> no send
            assert await check_stuck_tool_notices(bot, now=1299.0) == []
            bot.send_message.assert_not_called()

            # At 5 min -> plain text sent (no parse_mode)
            sent_5m = await check_stuck_tool_notices(bot, now=1300.0)
            assert sent_5m == [
                (
                    "@7",
                    "⏳ Still waiting on inspicado complete_authentication (5 min).",
                )
            ]
            assert bot.send_message.await_count == 1
            kwargs = bot.send_message.call_args.kwargs
            assert kwargs["chat_id"] == -100123
            assert kwargs["message_thread_id"] == 42
            assert "parse_mode" not in kwargs

            # Duplicate check before 30 min -> nothing
            assert await check_stuck_tool_notices(bot, now=2000.0) == []
            assert bot.send_message.await_count == 1

            # At 30 min -> second plain text notice sent
            sent_30m = await check_stuck_tool_notices(bot, now=2800.0)
            expected_30m = (
                "⏳ Still waiting on inspicado complete_authentication (30 min). "
                "Send a message to interrupt."
            )
            assert sent_30m == [("@7", expected_30m)]
            assert bot.send_message.await_count == 2
            assert "parse_mode" not in bot.send_message.call_args.kwargs


def _append_jsonl(path: Path, entry: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


class TestSessionMonitorPendingToolIntegration:
    @pytest.mark.asyncio
    async def test_monitor_updates_tracker_even_when_user_msgs_hidden(
        self,
        isolated_sm: SessionManager,
        tmp_path: Path,
        make_jsonl_entry,
        make_tool_use_block,
        make_tool_result_block,
    ) -> None:
        sm = isolated_sm
        sid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        ws = sm.get_window_state("@9")
        ws.session_id = sid
        ws.cwd = "/proj"

        jsonl = tmp_path / f"{sid}.jsonl"
        jsonl.write_text("", encoding="utf-8")

        monitor = SessionMonitor(
            projects_path=tmp_path,
            state_file=tmp_path / "monitor_state.json",
        )

        with (
            patch("ccbot.session.session_manager", sm),
            patch.object(
                monitor,
                "scan_projects",
                new_callable=AsyncMock,
                return_value=[SessionInfo(session_id=sid, file_path=jsonl)],
            ),
        ):
            # Initial pass registers offset at EOF (0)
            await monitor.check_for_updates({sid})
            assert pending_tool_tracker.has_pending_tool("@9") is False

            # Assistant emits tool_use
            _append_jsonl(
                jsonl,
                make_jsonl_entry(
                    "assistant",
                    [
                        make_tool_use_block(
                            "tu_9", "mcp__inspicado__complete_authentication"
                        )
                    ],
                ),
            )
            await monitor.check_for_updates({sid})
            pending = pending_tool_tracker.get_pending_tool("@9")
            assert pending is not None
            assert pending.tool_name == "mcp__inspicado__complete_authentication"

            # User message arrives (hidden by default show_user_messages=False) -> clears
            _append_jsonl(jsonl, make_jsonl_entry("user", "interrupt please"))
            await monitor.check_for_updates({sid})
            assert pending_tool_tracker.has_pending_tool("@9") is False

            # Another tool_use followed by matching tool_result -> clears
            _append_jsonl(
                jsonl,
                make_jsonl_entry("assistant", [make_tool_use_block("tu_10", "Bash")]),
            )
            await monitor.check_for_updates({sid})
            assert pending_tool_tracker.has_pending_tool("@9") is True

            _append_jsonl(
                jsonl,
                make_jsonl_entry("user", [make_tool_result_block("tu_10", "done")]),
            )
            await monitor.check_for_updates({sid})
            assert pending_tool_tracker.has_pending_tool("@9") is False


class TestIdleStopWithPendingTool:
    @pytest.mark.asyncio
    async def test_pending_tool_counts_as_busy_and_notifies_when_stopped(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        ws = sm.get_window_state("@8")
        ws.session_id = "11111111-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        ws.window_name = "proj"
        sm.bind_thread(1, 42, "@8", window_name="proj")
        sm.set_group_chat_id(1, 42, -100123)
        sm.record_window_activity("@8", timestamp=1000.0)

        pending_tool_tracker.record_tool_use(
            "@8", "tu_1", "mcp__inspicado__complete_authentication", now=1000.0
        )

        bot = AsyncMock()
        with (
            patch("ccbot.handlers.idle_stop.session_manager", sm),
            patch("ccbot.handlers.idle_stop.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.idle_stop.config") as mock_cfg,
        ):
            mock_cfg.idle_timeout = 1800
            mock_cfg.quiet_notices = True
            mock_tmux.list_windows = AsyncMock(
                return_value=[TmuxWindow("@8", "proj", "/proj")]
            )
            # No spinner on the pane (exact production symptom!)
            mock_tmux.capture_pane = AsyncMock(return_value="some output\nno spinner\n")
            mock_tmux.kill_window = AsyncMock(return_value=True)

            # At 1x+ (30 min + 1s = 2801) and 5x (10000): still BUSY, not stopped!
            assert await check_idle_windows(now=2801.0, bot=bot) == []
            assert await check_idle_windows(now=10000.0, bot=bot) == []
            mock_tmux.kill_window.assert_not_called()
            bot.send_message.assert_not_called()

            # Past 8x timeout (1000 + 8*1800 + 1 = 15401): stopped AND notice sent
            suspended = await check_idle_windows(now=15401.0, bot=bot)

        assert suspended == ["@8"]
        mock_tmux.kill_window.assert_called_once_with("@8")
        assert sm.window_states["@8"].suspended is True
        assert pending_tool_tracker.has_pending_tool("@8") is False

        bot.send_message.assert_awaited_once()
        kwargs = bot.send_message.call_args.kwargs
        assert kwargs["chat_id"] == -100123
        assert kwargs["message_thread_id"] == 42
        assert "parse_mode" not in kwargs
        assert (
            kwargs["text"] == "⚠️ Claude was stuck on inspicado complete_authentication "
            "and was stopped. Send a message to resume."
        )

    @pytest.mark.asyncio
    async def test_normal_idle_window_remains_silent_when_stopped(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        ws = sm.get_window_state("@10")
        ws.session_id = "22222222-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        sm.bind_thread(1, 42, "@10", window_name="proj")
        sm.record_window_activity("@10", timestamp=1000.0)

        bot = AsyncMock()
        with (
            patch("ccbot.handlers.idle_stop.session_manager", sm),
            patch("ccbot.handlers.idle_stop.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.idle_stop.config") as mock_cfg,
        ):
            mock_cfg.idle_timeout = 1800
            mock_tmux.list_windows = AsyncMock(
                return_value=[TmuxWindow("@10", "proj", "/proj")]
            )
            mock_tmux.capture_pane = AsyncMock(return_value="normal prompt\n❯ ")
            mock_tmux.kill_window = AsyncMock(return_value=True)

            suspended = await check_idle_windows(now=3000.0, bot=bot)

        assert suspended == ["@10"]
        bot.send_message.assert_not_called()
