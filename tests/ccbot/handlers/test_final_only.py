"""Tests for CCBOT_SHOW_THINKING and CCBOT_FINAL_ONLY plain-chat mode.

Verifies thinking suppression, per-window final-only text buffering,
turn-end flushing (stop_reason == 'end_turn', idle pane detection, 120s
safety timeout), interactive UI flush ordering, and lifecycle cleanup.
"""

import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ccbot import bot as bot_module
from ccbot.handlers import cleanup, idle_stop, interactive_ui, message_queue
from ccbot.handlers.status_polling import update_status_message
from ccbot.session_monitor import NewMessage, SessionMonitor


@pytest.fixture
def _clean_state():
    """Reset in-memory message queue and interactive UI state around each test."""
    message_queue._final_text_buffers.clear()
    message_queue._status_msg_info.clear()
    message_queue._tool_msg_ids.clear()
    message_queue._flood_until.clear()
    interactive_ui._interactive_mode.clear()
    interactive_ui._interactive_msgs.clear()
    interactive_ui._interactive_expanded.clear()
    interactive_ui._pending_messages.clear()
    yield
    message_queue._final_text_buffers.clear()
    message_queue._status_msg_info.clear()
    message_queue._tool_msg_ids.clear()
    message_queue._flood_until.clear()
    interactive_ui._interactive_mode.clear()
    interactive_ui._interactive_msgs.clear()
    interactive_ui._interactive_expanded.clear()
    interactive_ui._pending_messages.clear()


@pytest.fixture
def mock_bot():
    bot = AsyncMock()
    sent_msg = MagicMock()
    sent_msg.message_id = 777
    bot.send_message.return_value = sent_msg
    return bot


@pytest.mark.usefixtures("_clean_state")
class TestShowThinking:
    @pytest.mark.asyncio
    async def test_thinking_hidden_when_disabled(self, monkeypatch, mock_bot):
        """CCBOT_SHOW_THINKING=false suppresses outgoing thinking blocks."""
        monkeypatch.setattr(bot_module.config, "show_thinking", False)
        monkeypatch.setattr(bot_module.config, "final_only", False)

        msg = NewMessage(
            session_id="sess-1",
            text="internal thoughts",
            is_complete=True,
            content_type="thinking",
            role="assistant",
        )

        with (
            patch.object(
                bot_module.session_manager,
                "find_users_for_session",
                new_callable=AsyncMock,
                return_value=[(1, "@1", 42)],
            ),
            patch(
                "ccbot.bot.enqueue_content_message", new_callable=AsyncMock
            ) as mock_enqueue,
        ):
            await bot_module.handle_new_message(msg, mock_bot)

        mock_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_thinking_sent_when_enabled(self, monkeypatch, mock_bot):
        """CCBOT_SHOW_THINKING=true (default) relays thinking blocks normally."""
        monkeypatch.setattr(bot_module.config, "show_thinking", True)
        monkeypatch.setattr(bot_module.config, "final_only", False)

        msg = NewMessage(
            session_id="sess-1",
            text="internal thoughts",
            is_complete=True,
            content_type="thinking",
            role="assistant",
        )

        with (
            patch.object(
                bot_module.session_manager,
                "find_users_for_session",
                new_callable=AsyncMock,
                return_value=[(1, "@1", 42)],
            ),
            patch.object(
                bot_module.session_manager,
                "resolve_session_for_window",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "ccbot.bot.enqueue_content_message", new_callable=AsyncMock
            ) as mock_enqueue,
        ):
            await bot_module.handle_new_message(msg, mock_bot)

        mock_enqueue.assert_awaited_once()
        assert mock_enqueue.call_args.kwargs["content_type"] == "thinking"


@pytest.mark.usefixtures("_clean_state")
class TestFinalOnlyBuffering:
    @pytest.mark.asyncio
    async def test_text_then_tool_use_sends_nothing_when_tools_hidden(
        self, monkeypatch, mock_bot, chrome
    ):
        """Narration text followed by tool_use is discarded; nothing sent."""
        monkeypatch.setattr(bot_module.config, "final_only", True)
        monkeypatch.setattr(bot_module.config, "show_tool_calls", False)

        narration = NewMessage(
            session_id="sess-1",
            text="Let me check the logs...",
            is_complete=True,
            content_type="text",
            role="assistant",
            stop_reason="tool_use",
        )
        tool_call = NewMessage(
            session_id="sess-1",
            text="**Bash**(tail app.log)",
            is_complete=True,
            content_type="tool_use",
            tool_use_id="t1",
            tool_name="Bash",
            role="assistant",
        )

        mock_window = MagicMock(window_id="@1")
        idle_pane = f"● Done\n{chrome}"

        with (
            patch.object(
                bot_module.session_manager,
                "find_users_for_session",
                new_callable=AsyncMock,
                return_value=[(1, "@1", 42)],
            ),
            patch(
                "ccbot.bot.enqueue_content_message", new_callable=AsyncMock
            ) as mock_bot_enqueue,
            patch(
                "ccbot.handlers.message_queue.enqueue_content_message",
                new_callable=AsyncMock,
            ) as mock_mq_enqueue,
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
        ):
            mock_sm_poll.window_states = {}
            mock_tmux.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux.capture_pane = AsyncMock(return_value=idle_pane)

            await bot_module.handle_new_message(narration, mock_bot)
            assert message_queue.get_buffered_final_text(1, "@1", 42) is not None
            mock_bot_enqueue.assert_not_awaited()

            await bot_module.handle_new_message(tool_call, mock_bot)
            assert message_queue.get_buffered_final_text(1, "@1", 42) is None
            mock_bot_enqueue.assert_not_awaited()

            # Even when pane goes idle, nothing is flushed
            await update_status_message(
                mock_bot, user_id=1, window_id="@1", thread_id=42
            )
            mock_mq_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_tool_calls_still_follow_show_tool_calls_in_final_only(
        self, monkeypatch, mock_bot
    ):
        """Tool calls are still sent when CCBOT_SHOW_TOOL_CALLS=true."""
        monkeypatch.setattr(bot_module.config, "final_only", True)
        monkeypatch.setattr(bot_module.config, "show_tool_calls", True)

        narration = NewMessage(
            session_id="sess-1",
            text="Checking...",
            is_complete=True,
            content_type="text",
            role="assistant",
        )
        tool_call = NewMessage(
            session_id="sess-1",
            text="**Read**(app.py)",
            is_complete=True,
            content_type="tool_use",
            tool_use_id="t1",
            tool_name="Read",
            role="assistant",
        )

        with (
            patch.object(
                bot_module.session_manager,
                "find_users_for_session",
                new_callable=AsyncMock,
                return_value=[(1, "@1", 42)],
            ),
            patch.object(
                bot_module.session_manager,
                "resolve_session_for_window",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "ccbot.bot.enqueue_content_message", new_callable=AsyncMock
            ) as mock_enqueue,
        ):
            await bot_module.handle_new_message(narration, mock_bot)
            await bot_module.handle_new_message(tool_call, mock_bot)

        assert message_queue.get_buffered_final_text(1, "@1", 42) is None
        mock_enqueue.assert_awaited_once()
        assert mock_enqueue.call_args.kwargs["content_type"] == "tool_use"

    @pytest.mark.asyncio
    async def test_text_then_end_turn_sent_once(self, monkeypatch, mock_bot, chrome):
        """Intermediate text followed by end_turn text sends only the final text once."""
        monkeypatch.setattr(bot_module.config, "final_only", True)

        draft = NewMessage(
            session_id="sess-1",
            text="Intermediate thought",
            is_complete=True,
            content_type="text",
            role="assistant",
            stop_reason=None,
        )
        final = NewMessage(
            session_id="sess-1",
            text="Here is the final answer.",
            is_complete=True,
            content_type="text",
            role="assistant",
            stop_reason="end_turn",
        )

        mock_window = MagicMock(window_id="@1")
        idle_pane = f"● Here is the final answer.\n{chrome}"

        with (
            patch.object(
                bot_module.session_manager,
                "find_users_for_session",
                new_callable=AsyncMock,
                return_value=[(1, "@1", 42)],
            ),
            patch.object(
                bot_module.session_manager,
                "resolve_session_for_window",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "ccbot.bot.enqueue_content_message", new_callable=AsyncMock
            ) as mock_bot_enqueue,
            patch(
                "ccbot.handlers.message_queue.enqueue_content_message",
                new_callable=AsyncMock,
            ) as mock_mq_enqueue,
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
        ):
            mock_sm_poll.window_states = {}
            mock_tmux.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux.capture_pane = AsyncMock(return_value=idle_pane)

            await bot_module.handle_new_message(draft, mock_bot)
            mock_bot_enqueue.assert_not_awaited()

            await bot_module.handle_new_message(final, mock_bot)
            mock_bot_enqueue.assert_awaited_once()
            assert (
                mock_bot_enqueue.call_args.kwargs["text"] == "Here is the final answer."
            )
            assert message_queue.get_buffered_final_text(1, "@1", 42) is None

            # Subsequent idle poll does not resend
            await update_status_message(
                mock_bot, user_id=1, window_id="@1", thread_id=42
            )
            mock_mq_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_two_texts_then_idle_sends_only_last(
        self, monkeypatch, mock_bot, chrome, sample_pane_status_line
    ):
        """Two texts without end_turn: stay buffered while busy; idle sends only last."""
        monkeypatch.setattr(bot_module.config, "final_only", True)

        first = NewMessage(
            session_id="sess-1",
            text="First update",
            is_complete=True,
            content_type="text",
            role="assistant",
            stop_reason=None,
        )
        second = NewMessage(
            session_id="sess-1",
            text="Second and final answer",
            is_complete=True,
            content_type="text",
            role="assistant",
            stop_reason=None,
        )

        mock_window = MagicMock(window_id="@1")
        idle_pane = f"● Second and final answer\n{chrome}"

        with (
            patch.object(
                bot_module.session_manager,
                "find_users_for_session",
                new_callable=AsyncMock,
                return_value=[(1, "@1", 42)],
            ),
            patch(
                "ccbot.bot.enqueue_content_message", new_callable=AsyncMock
            ) as mock_bot_enqueue,
            patch(
                "ccbot.handlers.message_queue.enqueue_content_message",
                new_callable=AsyncMock,
            ) as mock_mq_enqueue,
            patch(
                "ccbot.handlers.status_polling.enqueue_status_update",
                new_callable=AsyncMock,
            ),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
        ):
            mock_sm_poll.window_states = {}
            mock_tmux.find_window_by_id = AsyncMock(return_value=mock_window)

            await bot_module.handle_new_message(first, mock_bot)
            await bot_module.handle_new_message(second, mock_bot)
            mock_bot_enqueue.assert_not_awaited()

            # Busy pane -> must NOT flush yet
            mock_tmux.capture_pane = AsyncMock(return_value=sample_pane_status_line)
            await update_status_message(
                mock_bot, user_id=1, window_id="@1", thread_id=42
            )
            mock_mq_enqueue.assert_not_awaited()

            # Idle pane -> flushes ONLY the second text
            mock_tmux.capture_pane = AsyncMock(return_value=idle_pane)
            await update_status_message(
                mock_bot, user_id=1, window_id="@1", thread_id=42
            )
            mock_mq_enqueue.assert_awaited_once()
            assert mock_mq_enqueue.call_args.kwargs["text"] == "Second and final answer"
            assert message_queue.get_buffered_final_text(1, "@1", 42) is None

            # Second idle tick -> nothing sent again
            await update_status_message(
                mock_bot, user_id=1, window_id="@1", thread_id=42
            )
            assert mock_mq_enqueue.await_count == 1

    @pytest.mark.asyncio
    async def test_safety_timeout_flushes_after_120s(
        self, monkeypatch, mock_bot, sample_pane_status_line
    ):
        """Buffered text older than 120s flushes even if pane still shows status line."""
        monkeypatch.setattr(bot_module.config, "final_only", True)

        old_time = time.monotonic() - (message_queue.FINAL_TEXT_FLUSH_TIMEOUT + 5.0)
        message_queue.buffer_final_text(1, "@1", 42, "Timed out answer", now=old_time)

        mock_window = MagicMock(window_id="@1")

        with (
            patch(
                "ccbot.handlers.message_queue.enqueue_content_message",
                new_callable=AsyncMock,
            ) as mock_mq_enqueue,
            patch(
                "ccbot.handlers.status_polling.enqueue_status_update",
                new_callable=AsyncMock,
            ),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
        ):
            mock_sm_poll.window_states = {}
            mock_tmux.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux.capture_pane = AsyncMock(return_value=sample_pane_status_line)

            await update_status_message(
                mock_bot, user_id=1, window_id="@1", thread_id=42
            )

        mock_mq_enqueue.assert_awaited_once()
        assert mock_mq_enqueue.call_args.kwargs["text"] == "Timed out answer"
        assert message_queue.get_buffered_final_text(1, "@1", 42) is None

    @pytest.mark.asyncio
    async def test_interactive_ui_from_poller_flushes_buffer_first(
        self, monkeypatch, mock_bot, sample_pane_permission
    ):
        """Before sending a poller-detected interactive UI, buffered text flushes first."""
        monkeypatch.setattr(bot_module.config, "final_only", True)
        message_queue.buffer_final_text(
            1, "@1", 42, "I need permission to run this command."
        )

        call_order: list[str] = []

        async def record_enqueue(**kwargs):
            call_order.append(f"text:{kwargs['text']}")

        async def record_send_message(**kwargs):
            call_order.append(f"ui:{kwargs['text'].splitlines()[0].strip()}")
            sent = MagicMock()
            sent.message_id = 888
            return sent

        mock_bot.send_message = AsyncMock(side_effect=record_send_message)
        mock_window = MagicMock(window_id="@1")

        with (
            patch(
                "ccbot.handlers.message_queue.enqueue_content_message",
                side_effect=record_enqueue,
            ),
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux_poll,
            patch("ccbot.handlers.interactive_ui.tmux_manager") as mock_tmux_ui,
            patch("ccbot.handlers.interactive_ui.session_manager") as mock_sm_ui,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
        ):
            mock_sm_poll.window_states = {}
            mock_tmux_poll.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux_poll.capture_pane = AsyncMock(return_value=sample_pane_permission)
            mock_tmux_ui.find_window_by_id = AsyncMock(return_value=mock_window)
            mock_tmux_ui.capture_pane = AsyncMock(return_value=sample_pane_permission)
            mock_sm_ui.resolve_chat_id.return_value = 100

            await update_status_message(
                mock_bot, user_id=1, window_id="@1", thread_id=42
            )

        assert call_order == [
            "text:I need permission to run this command.",
            "ui:Do you want to proceed?",
        ]
        assert message_queue.get_buffered_final_text(1, "@1", 42) is None

    @pytest.mark.asyncio
    async def test_interactive_tool_jsonl_flushes_buffer_first(
        self, monkeypatch, mock_bot
    ):
        """Before AskUserQuestion interactive UI, buffered question text flushes first."""
        monkeypatch.setattr(bot_module.config, "final_only", True)

        question_intro = NewMessage(
            session_id="sess-1",
            text="Which option do you prefer?",
            is_complete=True,
            content_type="text",
            role="assistant",
            stop_reason="tool_use",
        )
        ask_tool = NewMessage(
            session_id="sess-1",
            text="**AskUserQuestion**(Option?)",
            is_complete=True,
            content_type="tool_use",
            tool_use_id="t1",
            tool_name="AskUserQuestion",
            role="assistant",
        )

        call_order: list[str] = []

        async def record_enqueue(**kwargs):
            call_order.append(f"text:{kwargs['text']}")

        async def record_ui(*_args, **_kwargs):
            call_order.append("interactive_ui")
            return True

        with (
            patch.object(
                bot_module.session_manager,
                "find_users_for_session",
                new_callable=AsyncMock,
                return_value=[(1, "@1", 42)],
            ),
            patch.object(
                bot_module.session_manager,
                "resolve_session_for_window",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "ccbot.handlers.message_queue.enqueue_content_message",
                side_effect=record_enqueue,
            ),
            patch("ccbot.bot.handle_interactive_ui", side_effect=record_ui),
            patch("ccbot.bot.asyncio.sleep", new_callable=AsyncMock),
        ):
            await bot_module.handle_new_message(question_intro, mock_bot)
            assert call_order == []

            await bot_module.handle_new_message(ask_tool, mock_bot)

        assert call_order == ["text:Which option do you prefer?", "interactive_ui"]
        assert message_queue.get_buffered_final_text(1, "@1", 42) is None

    @pytest.mark.asyncio
    async def test_cleanup_clears_buffer_on_topic_close_window_close_and_suspend(
        self, monkeypatch, mock_bot
    ):
        """Topic close, missing window, and idle suspend all discard buffered text."""
        # 1. Topic close via clear_topic_state
        message_queue.buffer_final_text(1, "@1", 42, "stale topic text")
        await cleanup.clear_topic_state(1, 42, mock_bot)
        assert message_queue.get_buffered_final_text(1, "@1", 42) is None

        # 2. Window gone during status polling
        message_queue.buffer_final_text(1, "@2", 43, "stale gone window text")
        with (
            patch("ccbot.handlers.status_polling.tmux_manager") as mock_tmux,
            patch("ccbot.handlers.status_polling.session_manager") as mock_sm_poll,
            patch(
                "ccbot.handlers.status_polling.enqueue_status_update",
                new_callable=AsyncMock,
            ),
        ):
            mock_sm_poll.window_states = {}
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            await update_status_message(
                mock_bot, user_id=1, window_id="@2", thread_id=43
            )
        assert message_queue.get_buffered_final_text(1, "@2", 43) is None

        # 3. Idle suspend via idle_stop.check_idle_windows
        monkeypatch.setattr(idle_stop.config, "idle_timeout", 60)
        message_queue.buffer_final_text(1, "@3", 44, "stale suspended text")
        ws = MagicMock(suspended=False, session_id="s3", cwd="/tmp/p")
        live_win = MagicMock(window_id="@3")
        with (
            patch.object(
                idle_stop.tmux_manager,
                "list_windows",
                new_callable=AsyncMock,
                return_value=[live_win],
            ),
            patch.object(
                idle_stop.tmux_manager,
                "capture_pane",
                new_callable=AsyncMock,
                return_value="",
            ),
            patch.object(
                idle_stop.tmux_manager,
                "kill_window",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                idle_stop.session_manager,
                "iter_thread_bindings",
                return_value=[(1, 44, "@3")],
            ),
            patch.object(idle_stop.session_manager, "window_states", {"@3": ws}),
            patch.object(
                idle_stop.session_manager,
                "get_window_last_activity",
                return_value=100.0,
            ),
            patch.object(idle_stop.session_manager, "suspend_window"),
            patch.object(
                idle_stop.session_manager,
                "remove_session_map_entry",
                new_callable=AsyncMock,
            ),
            patch.object(
                idle_stop.session_manager, "get_display_name", return_value="win3"
            ),
        ):
            suspended = await idle_stop.check_idle_windows(now=1000.0)
        assert suspended == ["@3"]
        assert message_queue.get_buffered_final_text(1, "@3", 44) is None

    @pytest.mark.asyncio
    async def test_end_to_end_jsonl_turn_only_sends_final_answer(
        self,
        tmp_path,
        monkeypatch,
        mock_bot,
        make_jsonl_entry,
        make_text_block,
        make_thinking_block,
        make_tool_use_block,
        make_tool_result_block,
    ):
        """Full SessionMonitor -> handle_new_message turn emits only final text."""
        monkeypatch.setattr(bot_module.config, "show_thinking", False)
        monkeypatch.setattr(bot_module.config, "show_tool_calls", False)
        monkeypatch.setattr(bot_module.config, "final_only", True)

        project_dir = tmp_path / "projects" / "-tmp-test"
        project_dir.mkdir(parents=True)
        jsonl_file = project_dir / "sess-e2e.jsonl"

        # Seed file with initial user line so monitor tracks from offset 0 -> end
        initial = make_jsonl_entry(
            "user",
            [make_text_block("check logs")],
            session_id="sess-e2e",
            cwd="/tmp/test",
        )
        jsonl_file.write_text(json.dumps(initial) + "\n", encoding="utf-8")

        monitor = SessionMonitor(
            projects_path=tmp_path / "projects",
            state_file=tmp_path / "monitor_state.json",
        )

        mock_win = MagicMock(cwd="/tmp/test")

        with patch("ccbot.session_monitor.tmux_manager") as mock_tmux:
            mock_tmux.list_windows = AsyncMock(return_value=[mock_win])
            # First poll initializes tracking at current EOF
            assert await monitor.check_for_updates({"sess-e2e"}) == []

            # Append full Claude Code turn: thinking -> narration -> tool_use ->
            # tool_result -> thinking -> final answer (end_turn)
            turn_entries = [
                make_jsonl_entry(
                    "assistant",
                    [make_thinking_block("I should inspect the log file.")],
                    session_id="sess-e2e",
                    stop_reason="tool_use",
                ),
                make_jsonl_entry(
                    "assistant",
                    [make_text_block("Let me check the logs...")],
                    session_id="sess-e2e",
                    stop_reason="tool_use",
                ),
                make_jsonl_entry(
                    "assistant",
                    [make_tool_use_block("t1", "Bash", {"command": "tail app.log"})],
                    session_id="sess-e2e",
                    stop_reason="tool_use",
                ),
                make_jsonl_entry(
                    "user",
                    [make_tool_result_block("t1", "ERROR: disk full")],
                    session_id="sess-e2e",
                ),
                make_jsonl_entry(
                    "assistant",
                    [make_thinking_block("Found the root cause.")],
                    session_id="sess-e2e",
                    stop_reason="end_turn",
                ),
                make_jsonl_entry(
                    "assistant",
                    [make_text_block("The disk is full.")],
                    session_id="sess-e2e",
                    stop_reason="end_turn",
                ),
            ]
            jsonl_file.write_text(
                jsonl_file.read_text(encoding="utf-8")
                + "".join(json.dumps(entry) + "\n" for entry in turn_entries),
                encoding="utf-8",
            )

            # Ensure mtime/size check sees the update
            monitor._file_mtimes["sess-e2e"] = 0.0
            new_messages = await monitor.check_for_updates({"sess-e2e"})

        sent_texts: list[str] = []

        async def record_enqueue(**kwargs):
            sent_texts.append(kwargs["text"])

        with (
            patch.object(
                bot_module.session_manager,
                "find_users_for_session",
                new_callable=AsyncMock,
                return_value=[(1, "@1", 42)],
            ),
            patch.object(
                bot_module.session_manager,
                "resolve_session_for_window",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch("ccbot.bot.enqueue_content_message", side_effect=record_enqueue),
        ):
            for msg in new_messages:
                await bot_module.handle_new_message(msg, mock_bot)

        assert sent_texts == ["The disk is full."]
        assert message_queue.get_buffered_final_text(1, "@1", 42) is None
