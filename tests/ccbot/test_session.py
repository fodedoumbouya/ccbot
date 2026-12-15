"""Tests for SessionManager pure dict operations."""

import json
import logging

import pytest

import ccbot.session as session_mod
from ccbot.session import SessionManager
from ccbot.tmux_manager import TmuxWindow


@pytest.fixture
def mgr(monkeypatch) -> SessionManager:
    monkeypatch.setattr(SessionManager, "_load_state", lambda self: None)
    monkeypatch.setattr(SessionManager, "_save_state", lambda self: None)
    return SessionManager()


class TestThreadBindings:
    def test_bind_and_get(self, mgr: SessionManager) -> None:
        mgr.bind_thread(100, 1, "@1")
        assert mgr.get_window_for_thread(100, 1) == "@1"

    def test_bind_unbind_get_returns_none(self, mgr: SessionManager) -> None:
        mgr.bind_thread(100, 1, "@1")
        mgr.unbind_thread(100, 1)
        assert mgr.get_window_for_thread(100, 1) is None

    def test_unbind_nonexistent_returns_none(self, mgr: SessionManager) -> None:
        assert mgr.unbind_thread(100, 999) is None

    def test_iter_thread_bindings(self, mgr: SessionManager) -> None:
        mgr.bind_thread(100, 1, "@1")
        mgr.bind_thread(100, 2, "@2")
        mgr.bind_thread(200, 3, "@3")
        result = set(mgr.iter_thread_bindings())
        assert result == {(100, 1, "@1"), (100, 2, "@2"), (200, 3, "@3")}


class TestGroupChatId:
    """Tests for group chat_id routing (supergroup forum topic support).

    IMPORTANT: These tests protect against regression. The group_chat_ids
    mapping is required for Telegram supergroup forum topics — without it,
    all outbound messages fail with "Message thread not found". This was
    erroneously removed once (26cb81f) and restored in PR #23. Do NOT
    delete these tests or the underlying functionality.
    """

    def test_resolve_with_stored_group_id(self, mgr: SessionManager) -> None:
        """resolve_chat_id returns stored group chat_id for known thread."""
        mgr.set_group_chat_id(100, 1, -1001234567890)
        assert mgr.resolve_chat_id(100, 1) == -1001234567890

    def test_resolve_without_group_id_falls_back_to_user_id(
        self, mgr: SessionManager
    ) -> None:
        """resolve_chat_id falls back to user_id when no group_id stored."""
        assert mgr.resolve_chat_id(100, 1) == 100

    def test_resolve_none_thread_id_falls_back_to_user_id(
        self, mgr: SessionManager
    ) -> None:
        """resolve_chat_id returns user_id when thread_id is None (private chat)."""
        mgr.set_group_chat_id(100, 1, -1001234567890)
        assert mgr.resolve_chat_id(100) == 100

    def test_set_group_chat_id_overwrites(self, mgr: SessionManager) -> None:
        """set_group_chat_id updates the stored value on change."""
        mgr.set_group_chat_id(100, 1, -999)
        mgr.set_group_chat_id(100, 1, -888)
        assert mgr.resolve_chat_id(100, 1) == -888

    def test_multiple_threads_independent(self, mgr: SessionManager) -> None:
        """Different threads for the same user store independent group chat_ids."""
        mgr.set_group_chat_id(100, 1, -111)
        mgr.set_group_chat_id(100, 2, -222)
        assert mgr.resolve_chat_id(100, 1) == -111
        assert mgr.resolve_chat_id(100, 2) == -222

    def test_multiple_users_independent(self, mgr: SessionManager) -> None:
        """Different users store independent group chat_ids."""
        mgr.set_group_chat_id(100, 1, -111)
        mgr.set_group_chat_id(200, 1, -222)
        assert mgr.resolve_chat_id(100, 1) == -111
        assert mgr.resolve_chat_id(200, 1) == -222

    def test_set_group_chat_id_with_none_thread(self, mgr: SessionManager) -> None:
        """set_group_chat_id handles None thread_id (mapped to 0)."""
        mgr.set_group_chat_id(100, None, -999)
        # thread_id=None in resolve falls back to user_id (by design)
        assert mgr.resolve_chat_id(100, None) == 100
        # The stored key is "100:0", only accessible with explicit thread_id=0
        assert mgr.group_chat_ids.get("100:0") == -999


class TestWindowState:
    def test_get_creates_new(self, mgr: SessionManager) -> None:
        state = mgr.get_window_state("@0")
        assert state.session_id == ""
        assert state.cwd == ""

    def test_get_returns_existing(self, mgr: SessionManager) -> None:
        state = mgr.get_window_state("@1")
        state.session_id = "abc"
        assert mgr.get_window_state("@1").session_id == "abc"

    def test_clear_window_session(self, mgr: SessionManager) -> None:
        state = mgr.get_window_state("@1")
        state.session_id = "abc"
        mgr.clear_window_session("@1")
        assert mgr.get_window_state("@1").session_id == ""


class TestResolveWindowForThread:
    def test_none_thread_id_returns_none(self, mgr: SessionManager) -> None:
        assert mgr.resolve_window_for_thread(100, None) is None

    def test_unbound_thread_returns_none(self, mgr: SessionManager) -> None:
        assert mgr.resolve_window_for_thread(100, 42) is None

    def test_bound_thread_returns_window(self, mgr: SessionManager) -> None:
        mgr.bind_thread(100, 42, "@3")
        assert mgr.resolve_window_for_thread(100, 42) == "@3"


class TestDisplayNames:
    def test_get_display_name_fallback(self, mgr: SessionManager) -> None:
        """get_display_name returns window_id when no display name is set."""
        assert mgr.get_display_name("@99") == "@99"

    def test_set_and_get_display_name(self, mgr: SessionManager) -> None:
        mgr.bind_thread(100, 1, "@1", window_name="myproject")
        assert mgr.get_display_name("@1") == "myproject"

    def test_set_display_name_update(self, mgr: SessionManager) -> None:
        mgr.bind_thread(100, 1, "@1", window_name="old-name")
        mgr.window_display_names["@1"] = "new-name"
        assert mgr.get_display_name("@1") == "new-name"

    def test_bind_thread_sets_display_name(self, mgr: SessionManager) -> None:
        mgr.bind_thread(100, 1, "@1", window_name="proj")
        assert mgr.get_display_name("@1") == "proj"

    def test_bind_thread_without_name_no_display(self, mgr: SessionManager) -> None:
        mgr.bind_thread(100, 1, "@1")
        # No display name set, fallback to window_id
        assert mgr.get_display_name("@1") == "@1"


class TestIsWindowId:
    def test_valid_ids(self, mgr: SessionManager) -> None:
        assert mgr._is_window_id("@0") is True
        assert mgr._is_window_id("@12") is True
        assert mgr._is_window_id("@999") is True

    def test_invalid_ids(self, mgr: SessionManager) -> None:
        assert mgr._is_window_id("myproject") is False
        assert mgr._is_window_id("@") is False
        assert mgr._is_window_id("") is False
        assert mgr._is_window_id("@abc") is False


class TestMigrateOldFormatMap:
    """Pure-function tests for _migrate_old_format_map (session:name -> session:@id)."""

    def test_migrates_name_to_window_id(self, mgr: SessionManager) -> None:
        session_map = {
            "ccbot:ccmux": {"session_id": "sid-1", "cwd": "/proj"},
        }
        changed = mgr._migrate_old_format_map(session_map, {"ccmux": "@4"})
        assert changed is True
        assert "ccbot:ccmux" not in session_map
        assert session_map["ccbot:@4"] == {
            "session_id": "sid-1",
            "cwd": "/proj",
            "window_name": "ccmux",  # backfilled
        }

    def test_drops_orphan_without_live_window(self, mgr: SessionManager) -> None:
        session_map = {"ccbot:gone": {"session_id": "sid-2", "cwd": "/x"}}
        changed = mgr._migrate_old_format_map(session_map, {})
        assert changed is True
        assert session_map == {}

    def test_prefers_existing_window_id_key(self, mgr: SessionManager) -> None:
        session_map = {
            "ccbot:ccmux": {"session_id": "old-sid", "cwd": "/proj"},
            "ccbot:@4": {"session_id": "new-sid", "cwd": "/proj"},
        }
        changed = mgr._migrate_old_format_map(session_map, {"ccmux": "@4"})
        assert changed is True
        # @id entry wins; old-format key discarded
        assert session_map == {"ccbot:@4": {"session_id": "new-sid", "cwd": "/proj"}}

    def test_noop_for_window_id_keys(self, mgr: SessionManager) -> None:
        session_map = {"ccbot:@4": {"session_id": "sid", "cwd": "/proj"}}
        changed = mgr._migrate_old_format_map(session_map, {"ccmux": "@4"})
        assert changed is False
        assert session_map == {"ccbot:@4": {"session_id": "sid", "cwd": "/proj"}}

    def test_ignores_other_tmux_sessions(self, mgr: SessionManager) -> None:
        # Keys for other tmux sessions (different prefix) are left untouched.
        session_map = {"0:2.1.76": {"session_id": "sid", "cwd": "/other"}}
        changed = mgr._migrate_old_format_map(session_map, {"2.1.76": "@9"})
        assert changed is False
        assert session_map == {"0:2.1.76": {"session_id": "sid", "cwd": "/other"}}


class TestResolveStaleIds:
    """Regression tests for startup re-resolution after tmux server restart.

    IMPORTANT: window IDs reset when the tmux server restarts; thread
    bindings MUST survive by re-resolving through display names. A previous
    bug popped window_display_names entries while migrating window_states,
    so the thread_bindings loop could no longer resolve the same stale ID
    and silently dropped every topic binding.
    """

    def _setup(self, mgr: SessionManager, monkeypatch, tmp_path, live) -> None:
        async def fake_list_windows() -> list[TmuxWindow]:
            return live

        monkeypatch.setattr(session_mod.tmux_manager, "list_windows", fake_list_windows)
        # Point session_map at a nonexistent file so the trailing
        # session_map cleanup steps are no-ops
        monkeypatch.setattr(
            session_mod.config, "session_map_file", tmp_path / "no_map.json"
        )

    @pytest.mark.asyncio
    async def test_tmux_restart_remaps_bindings_and_offsets(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        """All state keyed by a stale window_id follows it to the new id."""
        state = mgr.get_window_state("@5")
        state.session_id = "sid-1"
        state.cwd = "/proj"
        state.window_name = "proj"
        mgr.window_display_names["@5"] = "proj"
        mgr.bind_thread(100, 42, "@5", window_name="proj")
        mgr.user_window_offsets = {100: {"@5": 123}}

        # tmux restarted: same window name, new id
        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@1", "proj", "/proj")])
        await mgr.resolve_stale_ids()

        assert mgr.get_window_for_thread(100, 42) == "@1"
        assert mgr.window_states["@1"].session_id == "sid-1"
        assert "@5" not in mgr.window_states
        assert mgr.user_window_offsets[100] == {"@1": 123}
        assert mgr.get_display_name("@1") == "proj"

    @pytest.mark.asyncio
    async def test_binding_without_window_state_still_remaps(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        """Bindings resolve via display names even with no window_state entry."""
        mgr.window_display_names["@7"] = "other"
        mgr.bind_thread(100, 9, "@7", window_name="other")

        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@2", "other", "/o")])
        await mgr.resolve_stale_ids()

        assert mgr.get_window_for_thread(100, 9) == "@2"

    @pytest.mark.asyncio
    async def test_unmatched_binding_dropped(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        """A stale binding with no live window of the same name is dropped."""
        mgr.window_display_names["@5"] = "gone"
        mgr.bind_thread(100, 42, "@5", window_name="gone")

        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@1", "unrelated", "/u")])
        await mgr.resolve_stale_ids()

        assert mgr.get_window_for_thread(100, 42) is None

    @pytest.mark.asyncio
    async def test_live_ids_untouched(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        """Bindings pointing at still-live window IDs are kept as-is."""
        mgr.window_display_names["@3"] = "keep"
        mgr.bind_thread(100, 7, "@3", window_name="keep")
        state = mgr.get_window_state("@3")
        state.session_id = "sid-keep"

        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@3", "keep", "/k")])
        await mgr.resolve_stale_ids()

        assert mgr.get_window_for_thread(100, 7) == "@3"
        assert mgr.window_states["@3"].session_id == "sid-keep"

    @pytest.mark.asyncio
    async def test_suspended_windows_never_remapped_to_same_name_live_window(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        """Production regression: suspended windows sharing a display name with
        a live window must stay on their old IDs and never collide onto the live ID.
        """
        u = 100
        ws_live = mgr.get_window_state("@78")
        ws_live.session_id = "session-A"
        ws_live.cwd = "/gym"
        ws_live.window_name = "topics-2"
        ws_live.suspended = False

        ws_susp1 = mgr.get_window_state("@77")
        ws_susp1.session_id = "session-B"
        ws_susp1.cwd = "/fe-social"
        ws_susp1.window_name = "topics-2"
        ws_susp1.suspended = True

        ws_susp2 = mgr.get_window_state("@49")
        ws_susp2.session_id = "session-C"
        ws_susp2.cwd = "/topics"
        ws_susp2.window_name = "topics-2"
        ws_susp2.suspended = True

        mgr.bind_thread(u, 286, "@78", window_name="topics-2")
        mgr.bind_thread(u, 119, "@77", window_name="topics-2")
        mgr.bind_thread(u, 201, "@49", window_name="topics-2")
        mgr.user_window_offsets = {u: {"@78": 100, "@77": 200, "@49": 300}}

        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@78", "topics-2", "/gym")])
        await mgr.resolve_stale_ids()

        # Thread bindings remain distinct and unchanged
        assert mgr.get_window_for_thread(u, 286) == "@78"
        assert mgr.get_window_for_thread(u, 119) == "@77"
        assert mgr.get_window_for_thread(u, 201) == "@49"

        # All three window_states preserved with their own session_id/cwd/suspended
        assert set(mgr.window_states.keys()) == {"@78", "@77", "@49"}
        assert mgr.window_states["@78"].session_id == "session-A"
        assert mgr.window_states["@78"].cwd == "/gym"
        assert mgr.window_states["@78"].suspended is False
        assert mgr.window_states["@77"].session_id == "session-B"
        assert mgr.window_states["@77"].cwd == "/fe-social"
        assert mgr.window_states["@77"].suspended is True
        assert mgr.window_states["@49"].session_id == "session-C"
        assert mgr.window_states["@49"].cwd == "/topics"
        assert mgr.window_states["@49"].suspended is True

        # Offsets and display names preserved without remap
        assert mgr.user_window_offsets[u] == {"@78": 100, "@77": 200, "@49": 300}
        assert mgr.window_display_names["@78"] == "topics-2"
        assert mgr.window_display_names["@77"] == "topics-2"
        assert mgr.window_display_names["@49"] == "topics-2"

    @pytest.mark.asyncio
    async def test_ambiguous_non_suspended_stale_ids_none_remapped(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        """Two non-suspended stale IDs matching one live window name: neither is
        remapped; entries with session_id+cwd are suspended, others are dropped.
        """
        u = 100
        ws1 = mgr.get_window_state("@5")
        ws1.session_id = "sid-1"
        ws1.cwd = "/proj-a"
        ws1.window_name = "proj"

        ws2 = mgr.get_window_state("@6")
        ws2.session_id = "sid-2"
        ws2.cwd = "/proj-b"
        ws2.window_name = "proj"

        ws3 = mgr.get_window_state("@7")
        ws3.session_id = ""  # missing session_id -> should be dropped
        ws3.cwd = "/proj-c"
        ws3.window_name = "proj"

        mgr.bind_thread(u, 1, "@5", window_name="proj")
        mgr.bind_thread(u, 2, "@6", window_name="proj")
        mgr.bind_thread(u, 3, "@7", window_name="proj")
        mgr.user_window_offsets = {u: {"@5": 10, "@6": 20, "@7": 30}}

        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@10", "proj", "/proj-a")])
        await mgr.resolve_stale_ids()

        # None remapped to @10
        assert "@10" not in mgr.window_states
        # @5 and @6 kept as suspended under their old IDs
        assert mgr.window_states["@5"].suspended is True
        assert mgr.window_states["@5"].session_id == "sid-1"
        assert mgr.window_states["@6"].suspended is True
        assert mgr.window_states["@6"].session_id == "sid-2"
        assert mgr.get_window_for_thread(u, 1) == "@5"
        assert mgr.get_window_for_thread(u, 2) == "@6"
        # @7 lacked session_id -> dropped
        assert "@7" not in mgr.window_states
        assert mgr.get_window_for_thread(u, 3) is None
        assert mgr.user_window_offsets[u] == {"@5": 10, "@6": 20}

    @pytest.mark.asyncio
    async def test_non_suspended_stale_id_never_overwrites_occupied_live_window(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        """A non-suspended stale ID matching an already-occupied live window is
        not remapped and never overwrites the live window's state.
        """
        u = 100
        ws_live = mgr.get_window_state("@78")
        ws_live.session_id = "session-A"
        ws_live.cwd = "/gym"
        ws_live.window_name = "topics-2"

        ws_stale = mgr.get_window_state("@77")
        ws_stale.session_id = "session-B"
        ws_stale.cwd = "/fe-social"
        ws_stale.window_name = "topics-2"

        mgr.bind_thread(u, 286, "@78", window_name="topics-2")
        mgr.bind_thread(u, 119, "@77", window_name="topics-2")

        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@78", "topics-2", "/gym")])
        await mgr.resolve_stale_ids()

        assert mgr.window_states["@78"].session_id == "session-A"
        assert mgr.window_states["@77"].session_id == "session-B"
        assert mgr.window_states["@77"].suspended is True
        assert mgr.get_window_for_thread(u, 286) == "@78"
        assert mgr.get_window_for_thread(u, 119) == "@77"

    @pytest.mark.asyncio
    async def test_uniqueness_enforcement_keeps_unchanged_binding(
        self, mgr: SessionManager, monkeypatch, tmp_path, caplog
    ) -> None:
        """If two threads of the same user end up bound to the same live window,
        keep the unchanged binding, unbind the remapped one, and log a WARNING.
        """
        u = 100
        # @78 is live and bound to thread 286, with no window_state entry;
        # @77 is stale with the same display name and bound to thread 119.
        mgr.bind_thread(u, 286, "@78", window_name="topics-2")
        mgr.bind_thread(u, 119, "@77", window_name="topics-2")

        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@78", "topics-2", "/gym")])
        with caplog.at_level(logging.WARNING, logger="ccbot.session"):
            await mgr.resolve_stale_ids()

        assert mgr.get_window_for_thread(u, 286) == "@78"
        assert mgr.get_window_for_thread(u, 119) is None
        assert any(
            rec.levelno == logging.WARNING and "119" in rec.getMessage()
            for rec in caplog.records
        )

    @pytest.mark.asyncio
    async def test_uniqueness_enforcement_deduplicates_preexisting_duplicates(
        self, mgr: SessionManager, monkeypatch, tmp_path, caplog
    ) -> None:
        """Pre-existing duplicate bindings to the same live window are deduplicated
        with a WARNING.
        """
        u = 100
        mgr.thread_bindings[u] = {286: "@78", 119: "@78"}

        self._setup(mgr, monkeypatch, tmp_path, [TmuxWindow("@78", "topics-2", "/gym")])
        with caplog.at_level(logging.WARNING, logger="ccbot.session"):
            await mgr.resolve_stale_ids()

        assert list(mgr.thread_bindings[u].values()) == ["@78"]
        assert len(mgr.thread_bindings[u]) == 1
        assert any(rec.levelno == logging.WARNING for rec in caplog.records)


class TestLoadSessionMapMigration:
    """load_session_map self-heals old-format keys at runtime and fills window_states."""

    def _mock_windows(self, monkeypatch, windows: list[TmuxWindow]) -> None:
        async def fake_list_windows() -> list[TmuxWindow]:
            return windows

        monkeypatch.setattr(session_mod.tmux_manager, "list_windows", fake_list_windows)

    @pytest.mark.asyncio
    async def test_old_format_key_populates_window_state(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        map_file = tmp_path / "session_map.json"
        map_file.write_text(
            json.dumps({"ccbot:ccmux": {"session_id": "sid-1", "cwd": "/proj"}})
        )
        monkeypatch.setattr(session_mod.config, "session_map_file", map_file)
        self._mock_windows(monkeypatch, [TmuxWindow("@4", "ccmux", "/proj")])

        await mgr.load_session_map()

        # Delivery path can now resolve @4 -> sid-1
        state = mgr.get_window_state("@4")
        assert state.session_id == "sid-1"
        assert state.cwd == "/proj"
        # File was rewritten to the @window_id form
        rewritten = json.loads(map_file.read_text())
        assert "ccbot:ccmux" not in rewritten
        assert rewritten["ccbot:@4"]["session_id"] == "sid-1"

    @pytest.mark.asyncio
    async def test_no_tmux_lookup_when_no_old_keys(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        map_file = tmp_path / "session_map.json"
        map_file.write_text(
            json.dumps({"ccbot:@4": {"session_id": "sid-1", "cwd": "/proj"}})
        )
        monkeypatch.setattr(session_mod.config, "session_map_file", map_file)

        async def boom() -> list[TmuxWindow]:
            raise AssertionError("list_windows should not be called without old keys")

        monkeypatch.setattr(session_mod.tmux_manager, "list_windows", boom)

        await mgr.load_session_map()
        assert mgr.get_window_state("@4").session_id == "sid-1"


class TestSuspendedPersistence:
    """Tests for WindowState.suspended persistence, migration, and activity tracking."""

    def test_suspended_round_trip_to_state_file(self, monkeypatch, tmp_path) -> None:
        state_file = tmp_path / "state.json"
        monkeypatch.setattr(session_mod.config, "state_file", state_file)

        mgr = SessionManager()
        ws = mgr.get_window_state("@4")
        ws.session_id = "11111111-2222-3333-4444-555555555555"
        ws.cwd = "/proj"
        ws.window_name = "proj"
        mgr.bind_thread(100, 42, "@4", window_name="proj")
        mgr.suspend_window("@4")

        # Reload from disk into a fresh SessionManager
        mgr2 = SessionManager()
        reloaded = mgr2.window_states["@4"]
        assert reloaded.suspended is True
        assert reloaded.session_id == "11111111-2222-3333-4444-555555555555"
        assert reloaded.cwd == "/proj"
        assert reloaded.window_name == "proj"
        assert mgr2.get_window_for_thread(100, 42) == "@4"

    def test_load_old_state_file_without_suspended_field(
        self, monkeypatch, tmp_path
    ) -> None:
        state_file = tmp_path / "state.json"
        state_file.write_text(
            json.dumps(
                {
                    "window_states": {
                        "@2": {
                            "session_id": "aaaa1111-2222-3333-4444-555555555555",
                            "cwd": "/old/proj",
                            "window_name": "old",
                        }
                    },
                    "user_window_offsets": {},
                    "thread_bindings": {"100": {"7": "@2"}},
                    "window_display_names": {"@2": "old"},
                    "group_chat_ids": {},
                }
            )
        )
        monkeypatch.setattr(session_mod.config, "state_file", state_file)

        mgr = SessionManager()
        ws = mgr.window_states["@2"]
        assert ws.suspended is False
        assert ws.session_id == "aaaa1111-2222-3333-4444-555555555555"
        assert ws.cwd == "/old/proj"

    @pytest.mark.asyncio
    async def test_resolve_stale_ids_preserves_suspended(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        ws = mgr.get_window_state("@8")
        ws.session_id = "sid-susp"
        ws.cwd = "/proj"
        ws.window_name = "proj"
        ws.suspended = True
        mgr.bind_thread(100, 55, "@8", window_name="proj")
        mgr.user_window_offsets = {100: {"@8": 999}}

        async def fake_list_windows() -> list[TmuxWindow]:
            return []

        monkeypatch.setattr(session_mod.tmux_manager, "list_windows", fake_list_windows)
        monkeypatch.setattr(
            session_mod.config, "session_map_file", tmp_path / "no_map.json"
        )

        await mgr.resolve_stale_ids()

        assert "@8" in mgr.window_states
        assert mgr.window_states["@8"].suspended is True
        assert mgr.get_window_for_thread(100, 55) == "@8"
        assert mgr.user_window_offsets[100]["@8"] == 999

    @pytest.mark.asyncio
    async def test_load_session_map_preserves_suspended_window_state(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        ws = mgr.get_window_state("@8")
        ws.session_id = "sid-susp"
        ws.cwd = "/proj"
        ws.suspended = True

        map_file = tmp_path / "session_map.json"
        map_file.write_text(json.dumps({}))
        monkeypatch.setattr(session_mod.config, "session_map_file", map_file)

        await mgr.load_session_map()

        assert "@8" in mgr.window_states
        assert mgr.window_states["@8"].suspended is True

    def test_get_window_last_activity_uses_newest_of_jsonl_and_sent(
        self, mgr: SessionManager, monkeypatch, tmp_path
    ) -> None:
        import os

        monkeypatch.setattr(session_mod.config, "claude_projects_path", tmp_path)
        cwd = "/tmp/my_proj"
        sid = "11111111-2222-3333-4444-555555555555"
        encoded = mgr._encode_cwd(cwd)
        proj_dir = tmp_path / encoded
        proj_dir.mkdir()
        jsonl = proj_dir / f"{sid}.jsonl"
        jsonl.write_text("{}\n")
        os.utime(jsonl, (1000.0, 1000.0))

        ws = mgr.get_window_state("@3")
        ws.session_id = sid
        ws.cwd = cwd

        assert mgr.get_window_last_activity("@3") == 1000.0

        # Newer sent message wins
        mgr.record_window_activity("@3", timestamp=1500.0)
        assert mgr.get_window_last_activity("@3") == 1500.0

        # Newer JSONL mtime wins
        os.utime(jsonl, (2000.0, 2000.0))
        assert mgr.get_window_last_activity("@3") == 2000.0
