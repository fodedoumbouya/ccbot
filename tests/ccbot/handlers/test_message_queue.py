"""Tests for message_queue status-line suppression via config.show_status.

Verifies enqueue_status_update and _check_and_send_status respect
config.show_status while keeping status_clear working.
"""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from ccbot.handlers import message_queue
from ccbot.handlers.message_queue import (
    MessageTask,
    _check_and_send_status,
    enqueue_status_update,
)


@pytest.fixture
def _clean_queue_state():
    """Ensure status tracking and flood control state are clean per test."""
    message_queue._status_msg_info.clear()
    message_queue._flood_until.clear()
    yield
    message_queue._status_msg_info.clear()
    message_queue._flood_until.clear()


@pytest.mark.usefixtures("_clean_queue_state")
class TestShowStatusSwitch:
    @pytest.mark.asyncio
    async def test_enqueue_status_update_disabled_enqueues_nothing(self, monkeypatch):
        """When show_status is False, status_update tasks are not enqueued."""
        monkeypatch.setattr(message_queue.config, "show_status", False)
        bot = AsyncMock()
        queue: asyncio.Queue[MessageTask] = asyncio.Queue()

        with patch(
            "ccbot.handlers.message_queue.get_or_create_queue", return_value=queue
        ) as mock_get_queue:
            await enqueue_status_update(
                bot,
                user_id=1,
                window_id="@1",
                status_text="Sautéed for 2s",
                thread_id=42,
            )

        mock_get_queue.assert_not_called()
        assert queue.empty()

    @pytest.mark.asyncio
    async def test_enqueue_status_update_enabled_enqueues_task(self, monkeypatch):
        """When show_status is True, status_update tasks are enqueued normally."""
        monkeypatch.setattr(message_queue.config, "show_status", True)
        bot = AsyncMock()
        queue: asyncio.Queue[MessageTask] = asyncio.Queue()

        with patch(
            "ccbot.handlers.message_queue.get_or_create_queue", return_value=queue
        ) as mock_get_queue:
            await enqueue_status_update(
                bot, user_id=1, window_id="@1", status_text="Working...", thread_id=42
            )

        mock_get_queue.assert_called_once_with(bot, 1)
        assert queue.qsize() == 1
        task = queue.get_nowait()
        assert task.task_type == "status_update"
        assert task.text == "Working..."
        assert task.window_id == "@1"
        assert task.thread_id == 42

    @pytest.mark.asyncio
    async def test_enqueue_status_clear_still_works_when_disabled(self, monkeypatch):
        """When show_status is False, status_clear (status_text=None) still enqueues."""
        monkeypatch.setattr(message_queue.config, "show_status", False)
        bot = AsyncMock()
        queue: asyncio.Queue[MessageTask] = asyncio.Queue()

        with patch(
            "ccbot.handlers.message_queue.get_or_create_queue", return_value=queue
        ) as mock_get_queue:
            await enqueue_status_update(
                bot, user_id=1, window_id="@1", status_text=None, thread_id=42
            )

        mock_get_queue.assert_called_once_with(bot, 1)
        assert queue.qsize() == 1
        task = queue.get_nowait()
        assert task.task_type == "status_clear"
        assert task.thread_id == 42

    @pytest.mark.asyncio
    async def test_check_and_send_status_disabled_is_noop(self, monkeypatch):
        """When show_status is False, _check_and_send_status does not send status."""
        monkeypatch.setattr(message_queue.config, "show_status", False)
        bot = AsyncMock()

        with (
            patch("ccbot.handlers.message_queue.tmux_manager") as mock_tmux,
            patch(
                "ccbot.handlers.message_queue._do_send_status_message",
                new_callable=AsyncMock,
            ) as mock_send,
        ):
            await _check_and_send_status(bot, user_id=1, window_id="@1", thread_id=42)

        mock_tmux.find_window_by_id.assert_not_called()
        mock_send.assert_not_awaited()
