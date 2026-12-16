"""Tests for video_handler — video download and forwarding to Claude Code.

Verifies size limit checks, extension resolution from filename/MIME type,
BadRequest handling on get_file(), and message formatting passed to _deliver_or_hold.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import BadRequest


def _make_update(
    *,
    video=None,
    video_note=None,
    animation=None,
    document=None,
    caption: str | None = None,
    user_id: int = 1,
    thread_id: int = 42,
) -> MagicMock:
    """Build a minimal mock Update carrying video media in a forum topic."""
    update = MagicMock()
    update.effective_user = MagicMock()
    update.effective_user.id = user_id
    update.message = MagicMock()
    update.message.video = video
    update.message.video_note = video_note
    update.message.animation = animation
    update.message.document = document
    update.message.caption = caption
    update.message.message_thread_id = thread_id
    update.message.chat = MagicMock()
    update.message.chat.type = "supergroup"
    update.message.chat.id = 100
    update.message.chat.send_action = AsyncMock()
    return update


def _make_context() -> MagicMock:
    """Build a minimal mock context."""
    context = MagicMock()
    context.bot = AsyncMock()
    context.user_data = {}
    return context


class TestVideoHandler:
    @pytest.mark.asyncio
    async def test_video_too_big_replies_warning_and_skips_delivery(self):
        """A 25 MB video gets the 'too big' reply and never calls _deliver_or_hold."""
        video = SimpleNamespace(
            file_size=25 * 1024 * 1024,
            file_unique_id="bigvid1",
            file_name="huge.mp4",
            mime_type="video/mp4",
            duration=60,
            get_file=AsyncMock(),
        )
        update = _make_update(video=video)
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot._get_thread_id", return_value=42),
            patch("ccbot.bot.session_manager") as mock_sm,
            patch("ccbot.bot.ack_message", new_callable=AsyncMock) as mock_ack,
            patch("ccbot.bot._deliver_or_hold", new_callable=AsyncMock) as mock_deliver,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
        ):
            mock_sm.get_window_for_thread.return_value = "@5"

            from ccbot.bot import video_handler

            await video_handler(update, context)

            mock_reply.assert_awaited_once_with(
                update.message,
                "⚠ Video too big (25.0 MB). Telegram bots can only download up to 20 MB. Send a shorter or compressed video, or a link.",
            )
            mock_ack.assert_not_awaited()
            mock_deliver.assert_not_awaited()
            video.get_file.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_small_video_with_caption_and_duration_delivers_path(
        self, tmp_path: Path
    ):
        """A small video with caption 'hi' and duration 12 forwards formatted text."""
        tg_file = AsyncMock()
        tg_file.download_to_drive = AsyncMock()
        video = SimpleNamespace(
            file_size=1 * 1024 * 1024,
            file_unique_id="smallvid1",
            file_name=None,
            mime_type="video/mp4",
            duration=12,
            get_file=AsyncMock(return_value=tg_file),
        )
        update = _make_update(video=video, caption="hi")
        context = _make_context()

        with (
            patch("ccbot.bot._VIDEOS_DIR", tmp_path),
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot._get_thread_id", return_value=42),
            patch("ccbot.bot.session_manager") as mock_sm,
            patch("ccbot.bot.ack_message", new_callable=AsyncMock) as mock_ack,
            patch(
                "ccbot.bot._ensure_window_or_resume",
                new_callable=AsyncMock,
                return_value=("@5", False),
            ),
            patch("ccbot.bot.clear_status_msg_info"),
            patch(
                "ccbot.bot._deliver_or_hold",
                new_callable=AsyncMock,
                return_value=(True, False, "ok"),
            ) as mock_deliver,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
        ):
            mock_sm.get_window_for_thread.return_value = "@5"

            from ccbot.bot import video_handler

            await video_handler(update, context)

            mock_ack.assert_awaited_once_with(update.message)
            downloaded_path: Path = tg_file.download_to_drive.await_args.args[0]
            assert downloaded_path.parent == tmp_path
            assert downloaded_path.name.endswith("_smallvid1.mp4")

            mock_deliver.assert_awaited_once()
            sent_text = mock_deliver.await_args.args[4]
            assert sent_text == f"hi\n\n(video attached: {downloaded_path}, 12 s)"
            mock_reply.assert_awaited_once_with(
                update.message, "🎬 Video sent to Claude Code."
            )

    @pytest.mark.asyncio
    async def test_video_document_preserves_original_suffix(self, tmp_path: Path):
        """A video document with file_name 'clip.MOV' is saved with suffix '.MOV'."""
        tg_file = AsyncMock()
        tg_file.download_to_drive = AsyncMock()
        document = SimpleNamespace(
            file_size=2 * 1024 * 1024,
            file_unique_id="docvid1",
            file_name="clip.MOV",
            mime_type="video/quicktime",
            get_file=AsyncMock(return_value=tg_file),
        )
        update = _make_update(document=document)
        context = _make_context()

        with (
            patch("ccbot.bot._VIDEOS_DIR", tmp_path),
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot._get_thread_id", return_value=42),
            patch("ccbot.bot.session_manager") as mock_sm,
            patch("ccbot.bot.ack_message", new_callable=AsyncMock),
            patch(
                "ccbot.bot._ensure_window_or_resume",
                new_callable=AsyncMock,
                return_value=("@5", False),
            ),
            patch("ccbot.bot.clear_status_msg_info"),
            patch(
                "ccbot.bot._deliver_or_hold",
                new_callable=AsyncMock,
                return_value=(True, False, "ok"),
            ) as mock_deliver,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock),
        ):
            mock_sm.get_window_for_thread.return_value = "@5"

            from ccbot.bot import video_handler

            await video_handler(update, context)

            downloaded_path: Path = tg_file.download_to_drive.await_args.args[0]
            assert downloaded_path.parent == tmp_path
            assert downloaded_path.suffix == ".MOV"
            assert downloaded_path.name.endswith("_docvid1.MOV")

            sent_text = mock_deliver.await_args.args[4]
            assert sent_text == f"(video attached: {downloaded_path})"

    @pytest.mark.asyncio
    async def test_get_file_bad_request_too_big_replies_with_question_mark(self):
        """BadRequest containing 'too big' with unknown file_size replies with '? MB'."""
        video = SimpleNamespace(
            file_size=None,
            file_unique_id="unknownsize1",
            file_name="clip.mp4",
            mime_type="video/mp4",
            duration=30,
            get_file=AsyncMock(side_effect=BadRequest("File is too big")),
        )
        update = _make_update(video=video)
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot._get_thread_id", return_value=42),
            patch("ccbot.bot.session_manager") as mock_sm,
            patch("ccbot.bot.ack_message", new_callable=AsyncMock),
            patch(
                "ccbot.bot._ensure_window_or_resume",
                new_callable=AsyncMock,
                return_value=("@5", False),
            ),
            patch("ccbot.bot._deliver_or_hold", new_callable=AsyncMock) as mock_deliver,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
        ):
            mock_sm.get_window_for_thread.return_value = "@5"

            from ccbot.bot import video_handler

            await video_handler(update, context)

            mock_reply.assert_awaited_once_with(
                update.message,
                "⚠ Video too big (? MB). Telegram bots can only download up to 20 MB. Send a shorter or compressed video, or a link.",
            )
            mock_deliver.assert_not_awaited()
