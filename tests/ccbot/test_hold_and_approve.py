"""Tests for holding messages during open prompts and Approve/Deny/More callbacks.

Covers:
  - Holding messages in text_handler, forward_command_handler, voice_handler when
    an interactive UI is open (single hold notice per episode, FIFO order).
  - Waiting for Claude's ready prompt after window creation (default_dir and
    _create_and_bind_window), holding instead of sending if TrustFolder appears.
  - Clearing held messages when a topic is closed.
  - Approve, Deny, and More callback queries in callback_handler.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import CallbackQuery, User

from ccbot.handlers.callback_data import (
    CB_ASK_APPROVE,
    CB_ASK_DENY,
    CB_ASK_MORE,
    CB_ASK_OPTION,
)
from ccbot.handlers.interactive_ui import (
    get_pending_messages,
    has_pending_messages,
    hold_pending_message,
    is_awaiting_free_text,
    is_interactive_expanded,
)
from ccbot.session import SessionManager
from ccbot.tmux_manager import TmuxWindow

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

_PERM_PANE = (
    " Do you want to proceed?\n"
    " ❯ 1. Yes\n"
    "   2. Yes, and don't ask again for this command\n"
    "   3. No, and tell Claude what to do differently (esc)\n"
    " Esc to cancel\n"
)

_PERM_NO_DENY_OPT = (
    " Do you want to proceed?\n"
    " ❯ 1. Yes\n"
    "   2. Yes, allow all edits during this session\n"
    " Esc to cancel\n"
)


@pytest.fixture(autouse=True)
def _clean_interactive_state():
    """Reset interactive UI & pending-message globals around every test."""
    from ccbot.handlers.interactive_ui import (
        _awaiting_free_text,
        _interactive_expanded,
        _interactive_mode,
        _interactive_msgs,
        _pending_messages,
    )

    _interactive_mode.clear()
    _interactive_msgs.clear()
    _interactive_expanded.clear()
    _pending_messages.clear()
    _awaiting_free_text.clear()
    yield
    _interactive_mode.clear()
    _interactive_msgs.clear()
    _interactive_expanded.clear()
    _pending_messages.clear()
    _awaiting_free_text.clear()


@pytest.fixture
def isolated_sm(monkeypatch, tmp_path) -> SessionManager:
    import ccbot.session as session_mod

    monkeypatch.setattr(session_mod.config, "state_file", tmp_path / "state.json")
    monkeypatch.setattr(
        session_mod.config, "session_map_file", tmp_path / "session_map.json"
    )
    monkeypatch.setattr(session_mod.config, "claude_projects_path", tmp_path)
    return SessionManager()


def _make_text_update(text: str, user_id: int = 1, thread_id: int = 42) -> MagicMock:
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


def _make_cb_update(
    cb_data: str, user_id: int = 1, thread_id: int = 42
) -> tuple[MagicMock, MagicMock]:
    update = MagicMock()
    update.effective_user = MagicMock()
    update.effective_user.id = user_id
    update.message = None
    query = MagicMock()
    query.data = cb_data
    query.answer = AsyncMock()
    query.message = MagicMock()
    query.message.message_thread_id = thread_id
    update.callback_query = query
    update.effective_chat = MagicMock()
    update.effective_chat.type = "supergroup"
    update.effective_chat.id = -100123
    return update, query


def _make_context() -> MagicMock:
    context = MagicMock()
    context.bot = AsyncMock()
    context.user_data = {}
    return context


# ── Change 1: Hold messages while a prompt is open ──────────────────────


class TestHoldMessagesOnOpenPrompt:
    @pytest.mark.asyncio
    async def test_text_handler_holds_messages_and_notifies_once(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sm.bind_thread(1, 42, "@5", window_name="proj")

        context = _make_context()
        update1 = _make_text_update("first message")
        update2 = _make_text_update("second message")

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.enqueue_status_update", new_callable=AsyncMock),
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_ui,
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_TRUST_PANE)

            from ccbot.bot import text_handler

            await text_handler(update1, context)
            await text_handler(update2, context)

        mock_send.assert_not_called()
        assert get_pending_messages(1, 42) == ["first message", "second message"]
        assert mock_ui.call_count == 2
        # Hold notice sent only once for the episode
        mock_reply.assert_called_once_with(
            update1.message,
            "⏸ Answer the prompt above first; your message will be sent after.",
        )

    @pytest.mark.asyncio
    async def test_forward_command_holds_when_prompt_open(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sm.bind_thread(1, 42, "@5", window_name="proj")

        update = _make_text_update("/compact")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_ui,
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_PERM_PANE)

            from ccbot.bot import forward_command_handler

            await forward_command_handler(update, context)

        mock_send.assert_not_called()
        mock_ui.assert_called_once_with(context.bot, 1, "@5", 42)
        assert get_pending_messages(1, 42) == ["/compact"]
        mock_reply.assert_called_once_with(
            update.message,
            "⏸ Answer the prompt above first; your message will be sent after.",
        )

    @pytest.mark.asyncio
    async def test_voice_handler_holds_when_prompt_open(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sm.bind_thread(1, 42, "@5", window_name="proj")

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
                return_value="deploy now",
            ),
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_ui,
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.openai_api_key = "sk-test"
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_PERM_PANE)

            from ccbot.bot import voice_handler

            await voice_handler(update, context)

        mock_send.assert_not_called()
        mock_ui.assert_called_once_with(context.bot, 1, "@5", 42)
        assert get_pending_messages(1, 42) == ["deploy now"]
        mock_reply.assert_called_once_with(
            update.message,
            "⏸ Answer the prompt above first; your message will be sent after.",
        )

    @pytest.mark.asyncio
    async def test_default_dir_creation_waits_for_ready_then_sends(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        update = _make_text_update("build it")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock),
            patch("ccbot.bot._READY_POLL_INTERVAL", 0.01),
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
            mock_tmux.list_windows = AsyncMock(return_value=[])
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window", "default", "@15")
            )
            # Starting up -> still booting -> ready
            mock_tmux.capture_pane = AsyncMock(
                side_effect=["", "Starting Claude...\n", _READY_PANE]
            )

            from ccbot.bot import text_handler

            await text_handler(update, context)

        assert mock_tmux.capture_pane.call_count == 3
        mock_send.assert_called_once_with("@15", "build it")
        assert has_pending_messages(1, 42) is False

    @pytest.mark.asyncio
    async def test_default_dir_creation_holds_on_trust_dialog(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        update = _make_text_update("build it")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.config") as mock_cfg,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_ui,
            patch("ccbot.bot._READY_POLL_INTERVAL", 0.01),
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_cfg.default_dir = "/workspace/untrusted"
            mock_tmux.list_windows = AsyncMock(return_value=[])
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window", "untrusted", "@15")
            )
            mock_tmux.capture_pane = AsyncMock(side_effect=["", _TRUST_PANE])

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_send.assert_not_called()
        mock_ui.assert_called_once_with(context.bot, 1, "@15", 42)
        assert get_pending_messages(1, 42) == ["build it"]
        mock_reply.assert_any_call(
            update.message,
            "⏸ Answer the prompt above first; your message will be sent after.",
        )

    @pytest.mark.asyncio
    async def test_create_and_bind_window_holds_on_trust_dialog(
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
        user = MagicMock(spec=User)
        user.id = 1

        with (
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_edit", new_callable=AsyncMock),
            patch("ccbot.bot.safe_send", new_callable=AsyncMock) as mock_safe_send,
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_ui,
            patch("ccbot.bot._READY_POLL_INTERVAL", 0.01),
            patch.object(
                sm,
                "wait_for_session_map_entry",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_tmux.create_window = AsyncMock(
                return_value=(True, "Created window", "proj", "@21")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_TRUST_PANE)

            from ccbot.bot import _create_and_bind_window

            await _create_and_bind_window(query, context, user, "/proj", 42)

        mock_send.assert_not_called()
        mock_ui.assert_called_once_with(context.bot, 1, "@21", 42)
        assert get_pending_messages(1, 42) == ["hello from picker"]
        mock_safe_send.assert_called_once()
        assert (
            mock_safe_send.call_args.args[2]
            == "⏸ Answer the prompt above first; your message will be sent after."
        )

    @pytest.mark.asyncio
    async def test_topic_closed_clears_held_messages(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sm.bind_thread(1, 42, "@5", window_name="proj")
        hold_pending_message(1, 42, "never send me")

        update = _make_text_update("")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
        ):
            mock_tmux.find_window_by_id = AsyncMock(return_value=None)
            mock_tmux.kill_window = AsyncMock()

            from ccbot.bot import topic_closed_handler

            await topic_closed_handler(update, context)

        assert has_pending_messages(1, 42) is False


# ── Change 2: Approve / Deny / More callbacks ───────────────────────────


class TestApproveDenyCallbacks:
    @pytest.mark.asyncio
    async def test_approve_trust_folder_sends_down_and_enter(self) -> None:
        update, query = _make_cb_update(f"{CB_ASK_APPROVE}@5")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=False,
            ) as mock_ui,
            patch(
                "ccbot.bot.clear_interactive_msg", new_callable=AsyncMock
            ) as mock_clear,
            patch("ccbot.bot.asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_TRUST_PANE)
            mock_tmux.send_keys = AsyncMock(return_value=True)

            from ccbot.bot import callback_handler

            await callback_handler(update, context)

        assert mock_tmux.send_keys.call_args_list == [
            (("@5", "Down"), {"enter": False, "literal": False}),
            (("@5", "Enter"), {"enter": False, "literal": False}),
        ]
        mock_ui.assert_called_once_with(context.bot, 1, "@5", 42)
        mock_clear.assert_called_once_with(1, context.bot, 42)
        query.answer.assert_called_once_with("✅ Approved")

    @pytest.mark.asyncio
    async def test_deny_permission_prompt_sends_down_down_enter(self) -> None:
        update, query = _make_cb_update(f"{CB_ASK_DENY}@5")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "ccbot.bot.clear_interactive_msg", new_callable=AsyncMock
            ) as mock_clear,
            patch("ccbot.bot.asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_PERM_PANE)
            mock_tmux.send_keys = AsyncMock(return_value=True)

            from ccbot.bot import callback_handler

            await callback_handler(update, context)

        assert mock_tmux.send_keys.call_args_list == [
            (("@5", "Down"), {"enter": False, "literal": False}),
            (("@5", "Down"), {"enter": False, "literal": False}),
            (("@5", "Enter"), {"enter": False, "literal": False}),
        ]
        mock_clear.assert_called_once_with(1, context.bot, 42)
        query.answer.assert_called_once_with("❌ Denied")

    @pytest.mark.asyncio
    async def test_deny_without_no_option_sends_escape_and_clears(self) -> None:
        update, query = _make_cb_update(f"{CB_ASK_DENY}@5")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch(
                "ccbot.bot.clear_interactive_msg", new_callable=AsyncMock
            ) as mock_clear,
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_PERM_NO_DENY_OPT)
            mock_tmux.send_keys = AsyncMock(return_value=True)

            from ccbot.bot import callback_handler

            await callback_handler(update, context)

        mock_tmux.send_keys.assert_called_once_with(
            "@5", "Escape", enter=False, literal=False
        )
        mock_clear.assert_called_once_with(1, context.bot, 42)
        query.answer.assert_called_once_with("❌ Denied")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix", [CB_ASK_APPROVE, CB_ASK_DENY])
    async def test_parse_failure_does_nothing_and_guides_to_more(
        self, prefix: str
    ) -> None:
        update, query = _make_cb_update(f"{prefix}@5")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value="unrecognized pane text\n")
            mock_tmux.send_keys = AsyncMock()

            from ccbot.bot import callback_handler

            await callback_handler(update, context)

        mock_tmux.send_keys.assert_not_called()
        query.answer.assert_called_once_with("Could not read the prompt; use ⋯ More")

    @pytest.mark.asyncio
    async def test_more_button_toggles_expanded_and_refreshes_ui(self) -> None:
        update, query = _make_cb_update(f"{CB_ASK_MORE}@5")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_ui,
        ):
            from ccbot.bot import callback_handler

            assert is_interactive_expanded(1, 42) is False
            await callback_handler(update, context)
            assert is_interactive_expanded(1, 42) is True

            await callback_handler(update, context)
            assert is_interactive_expanded(1, 42) is False

        assert mock_ui.call_count == 2
        assert query.answer.call_count == 2


# ── AskUserQuestion option buttons & Type something else flow ────────────

_ASK_USER_WITH_TYPE_SOMETHING = (
    "  Ask · New dinner\n"
    "  │ Which easy dinner should replace Crousti tacos au bœuf & avocat in Coach\n"
    "  │ Lun, Coach Mer and Coach Jeu (Mon, Wed, Thu)?\n"
    "  ❯ 1. Poulet & riz sauté aux légumes\n"
    "       One pan, 9 min.\n"
    "    2. Classic Cheeseburger\n"
    "       Your earlier pick.\n"
    "    3. Other (tell me the recipe)\n"
    "       Send the Jow recipe name or link you want.\n"
    "    4. Type something else\n"
    "  ↑/↓ to navigate · enter to select · esc to cancel\n"
)

_ASK_USER_WITHOUT_FREE_TEXT = (
    "  Ask · Deploy target\n"
    "  │ Which environment?\n"
    "  ❯ 1. Staging\n"
    "    2. Production\n"
    "  ↑/↓ to navigate · enter to select · esc to cancel\n"
)


class TestAskUserOptionCallbacksAndFreeText:
    @pytest.mark.asyncio
    async def test_option_button_sends_down_and_enter(self) -> None:
        update, query = _make_cb_update(f"{CB_ASK_OPTION}2:@5")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=False,
            ) as mock_ui,
            patch(
                "ccbot.bot.clear_interactive_msg", new_callable=AsyncMock
            ) as mock_clear,
            patch("ccbot.bot.asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(
                return_value=_ASK_USER_WITH_TYPE_SOMETHING
            )
            mock_tmux.send_keys = AsyncMock(return_value=True)

            from ccbot.bot import callback_handler

            await callback_handler(update, context)

        assert mock_tmux.send_keys.call_args_list == [
            (("@5", "Down"), {"enter": False, "literal": False}),
            (("@5", "Enter"), {"enter": False, "literal": False}),
        ]
        mock_ui.assert_called_once_with(context.bot, 1, "@5", 42)
        mock_clear.assert_called_once_with(1, context.bot, 42)
        query.answer.assert_called_once_with("Selected #2")

    @pytest.mark.asyncio
    async def test_tapping_type_something_else_then_sending_text_delivers_directly(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sm.bind_thread(1, 42, "@5", window_name="proj")

        cb_update, query = _make_cb_update(f"{CB_ASK_OPTION}4:@5")
        text_update = _make_text_update("Pasta carbonara")
        context = _make_context()

        # Pane stays in AskUserQuestion inline-input mode after tapping #4
        inline_input_pane = (
            "  Ask · New dinner\n"
            "  │ Which easy dinner should replace Crousti tacos?\n"
            "  ❯ 4. Type something else\n"
            "  esc to cancel\n"
        )

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.enqueue_status_update", new_callable=AsyncMock),
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("ccbot.bot.asyncio.sleep", new_callable=AsyncMock),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(
                side_effect=[_ASK_USER_WITH_TYPE_SOMETHING, inline_input_pane]
            )
            mock_tmux.send_keys = AsyncMock(return_value=True)

            from ccbot.bot import callback_handler, text_handler

            await callback_handler(cb_update, context)
            assert is_awaiting_free_text(1, "@5", 42) is True
            assert mock_tmux.send_keys.call_args_list == [
                (("@5", "Down"), {"enter": False, "literal": False}),
                (("@5", "Down"), {"enter": False, "literal": False}),
                (("@5", "Down"), {"enter": False, "literal": False}),
                (("@5", "Enter"), {"enter": False, "literal": False}),
            ]
            query.answer.assert_called_once_with("Selected #4")

            mock_tmux.send_keys.reset_mock()
            await text_handler(text_update, context)

        # Next text message is delivered directly — NOT held, and NO extra navigation
        mock_tmux.send_keys.assert_not_called()
        mock_send.assert_called_once_with("@5", "Pasta carbonara")
        assert has_pending_messages(1, 42) is False
        assert is_awaiting_free_text(1, "@5", 42) is False
        mock_reply.assert_not_called()

    @pytest.mark.asyncio
    async def test_text_without_tapping_selects_type_something_else_then_sends(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sm.bind_thread(1, 42, "@5", window_name="proj")

        update = _make_text_update("Salmon poke bowl")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.enqueue_status_update", new_callable=AsyncMock),
            patch("ccbot.bot.asyncio.sleep", new_callable=AsyncMock),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(
                return_value=_ASK_USER_WITH_TYPE_SOMETHING
            )
            mock_tmux.send_keys = AsyncMock(return_value=True)

            from ccbot.bot import text_handler

            await text_handler(update, context)

        assert mock_tmux.send_keys.call_args_list == [
            (("@5", "Down"), {"enter": False, "literal": False}),
            (("@5", "Down"), {"enter": False, "literal": False}),
            (("@5", "Down"), {"enter": False, "literal": False}),
            (("@5", "Enter"), {"enter": False, "literal": False}),
        ]
        mock_send.assert_called_once_with("@5", "Salmon poke bowl")
        assert has_pending_messages(1, 42) is False
        mock_reply.assert_not_called()

    @pytest.mark.asyncio
    async def test_text_held_when_ask_user_has_no_free_text_option(
        self, isolated_sm: SessionManager
    ) -> None:
        sm = isolated_sm
        sm.bind_thread(1, 42, "@5", window_name="proj")

        update = _make_text_update("something else")
        context = _make_context()

        with (
            patch("ccbot.bot.is_user_allowed", return_value=True),
            patch("ccbot.bot.session_manager", sm),
            patch("ccbot.bot.tmux_manager") as mock_tmux,
            patch("ccbot.bot.safe_reply", new_callable=AsyncMock) as mock_reply,
            patch("ccbot.bot.enqueue_status_update", new_callable=AsyncMock),
            patch(
                "ccbot.bot.handle_interactive_ui",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(
                sm, "send_to_window", new_callable=AsyncMock, return_value=(True, "ok")
            ) as mock_send,
        ):
            mock_tmux.find_window_by_id = AsyncMock(
                return_value=TmuxWindow("@5", "proj", "/proj")
            )
            mock_tmux.capture_pane = AsyncMock(return_value=_ASK_USER_WITHOUT_FREE_TEXT)
            mock_tmux.send_keys = AsyncMock(return_value=True)

            from ccbot.bot import text_handler

            await text_handler(update, context)

        mock_tmux.send_keys.assert_not_called()
        mock_send.assert_not_called()
        assert get_pending_messages(1, 42) == ["something else"]
        mock_reply.assert_called_once_with(
            update.message,
            "⏸ Answer the prompt above first; your message will be sent after.",
        )
