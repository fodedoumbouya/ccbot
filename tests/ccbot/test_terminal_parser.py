"""Tests for terminal_parser — regex-based detection of Claude Code UI elements."""

import pytest

from ccbot.terminal_parser import (
    extract_bash_output,
    extract_interactive_content,
    find_free_text_option,
    is_claude_ready,
    is_free_text_option_title,
    is_interactive_ui,
    parse_numbered_options,
    parse_status_line,
    plan_choice,
    plan_option,
    strip_pane_chrome,
)

# ── parse_status_line ────────────────────────────────────────────────────


class TestParseStatusLine:
    @pytest.mark.parametrize(
        ("spinner", "rest", "expected"),
        [
            ("·", "Working on task", "Working on task"),
            ("✻", "  Reading file  ", "Reading file"),
            ("✽", "Thinking deeply", "Thinking deeply"),
            ("✶", "Analyzing code", "Analyzing code"),
            ("✳", "Processing input", "Processing input"),
            ("✢", "Building project", "Building project"),
        ],
    )
    def test_spinner_chars(self, spinner: str, rest: str, expected: str, chrome: str):
        pane = f"some output\n{spinner}{rest}\n{chrome}"
        assert parse_status_line(pane) == expected

    @pytest.mark.parametrize(
        "pane",
        [
            pytest.param("just normal text\nno spinners here\n", id="no_spinner"),
            pytest.param("", id="empty"),
        ],
    )
    def test_returns_none(self, pane: str):
        assert parse_status_line(pane) is None

    def test_no_chrome_returns_none(self):
        """Without chrome separator, status can't be determined."""
        pane = "output\n✻ Doing work\nno chrome here\n"
        assert parse_status_line(pane) is None

    def test_blank_line_between_status_and_chrome(self, chrome: str):
        """Status line with blank lines before separator."""
        pane = f"output\n✻ Doing work\n\n{chrome}"
        assert parse_status_line(pane) == "Doing work"

    def test_idle_no_status(self, chrome: str):
        """Idle pane (no status line above chrome) returns None."""
        pane = f"some output\n● Tool result\n{chrome}"
        assert parse_status_line(pane) is None

    def test_false_positive_bullet(self, chrome: str):
        """· in regular output must NOT be detected as status."""
        pane = f"· bullet point one\n· bullet point two\nsome result\n{chrome}"
        assert parse_status_line(pane) is None

    def test_uses_fixture(self, sample_pane_status_line: str):
        assert parse_status_line(sample_pane_status_line) == "Reading file src/main.py"


# ── extract_interactive_content ──────────────────────────────────────────


class TestExtractInteractiveContent:
    def test_exit_plan_mode(self, sample_pane_exit_plan: str):
        result = extract_interactive_content(sample_pane_exit_plan)
        assert result is not None
        assert result.name == "ExitPlanMode"
        assert "Would you like to proceed?" in result.content
        assert "ctrl-g to edit in" in result.content

    def test_exit_plan_mode_variant(self):
        pane = (
            "  Claude has written up a plan\n  ─────\n  Details here\n  Esc to cancel\n"
        )
        result = extract_interactive_content(pane)
        assert result is not None
        assert result.name == "ExitPlanMode"
        assert "Claude has written up a plan" in result.content

    def test_ask_user_multi_tab(self, sample_pane_ask_user_multi_tab: str):
        result = extract_interactive_content(sample_pane_ask_user_multi_tab)
        assert result is not None
        assert result.name == "AskUserQuestion"
        assert "←" in result.content

    def test_ask_user_single_tab(self, sample_pane_ask_user_single_tab: str):
        result = extract_interactive_content(sample_pane_ask_user_single_tab)
        assert result is not None
        assert result.name == "AskUserQuestion"
        assert "Enter to select" in result.content

    def test_permission_prompt(self, sample_pane_permission: str):
        result = extract_interactive_content(sample_pane_permission)
        assert result is not None
        assert result.name == "PermissionPrompt"
        assert "Do you want to proceed?" in result.content

    def test_restore_checkpoint(self):
        pane = (
            "  Restore the code to a previous state?\n"
            "  ─────\n"
            "  Some details\n"
            "  Enter to continue\n"
        )
        result = extract_interactive_content(pane)
        assert result is not None
        assert result.name == "RestoreCheckpoint"
        assert "Restore the code" in result.content

    def test_settings(self):
        pane = "  Settings: press tab to cycle\n  ─────\n  Option 1\n  Esc to cancel\n"
        result = extract_interactive_content(pane)
        assert result is not None
        assert result.name == "Settings"
        assert "Settings:" in result.content

    def test_settings_model_picker(self, sample_pane_settings: str):
        result = extract_interactive_content(sample_pane_settings)
        assert result is not None
        assert result.name == "Settings"
        assert "Select model" in result.content
        assert "Sonnet" in result.content
        assert "Enter to confirm" in result.content

    def test_settings_esc_to_cancel_bottom(self):
        pane = (
            "  Settings: press tab to cycle\n"
            "  ─────\n"
            "  Model\n"
            "  ─────\n"
            "  ● claude-sonnet-4-20250514\n"
            "  ○ claude-opus-4-20250514\n"
            "  Esc to cancel\n"
        )
        result = extract_interactive_content(pane)
        assert result is not None
        assert result.name == "Settings"
        assert "Esc to cancel" in result.content

    def test_settings_esc_to_exit_bottom(self):
        pane = (
            "  Settings: press tab to cycle\n"
            "  ─────\n"
            "  Model\n"
            "  ─────\n"
            "  ● Default (Opus 4.6)\n"
            "  ○ claude-sonnet-4-20250514\n"
            "\n"
            "  Enter to confirm · Esc to exit\n"
        )
        result = extract_interactive_content(pane)
        assert result is not None
        assert result.name == "Settings"
        assert "Enter to confirm" in result.content

    def test_trust_folder_dialog(self):
        pane = (
            " Quick safety check: Is this a project you created or one you trust? (Like your\n"
            " own code, a well-known open source project, or work from your team). If not,\n"
            " take a moment to review what's in this folder first.\n"
            " Claude Code'll be able to read, edit, and execute files here.\n"
            " Security guide\n"
            " ❯ No, exit\n"
            "   Yes, I trust this folder\n"
            " Enter to confirm · Esc to cancel\n"
        )
        assert is_interactive_ui(pane) is True
        result = extract_interactive_content(pane)
        assert result is not None
        assert result.name == "TrustFolder"
        assert "Is this a project you created or one you trust?" in result.content
        assert "No, exit" in result.content
        assert "Yes, I trust this folder" in result.content
        assert "Enter to confirm · Esc to cancel" in result.content

    def test_trust_folder_fallback_without_header(self):
        pane = (
            " ❯ No, exit\n"
            "   Yes, I trust this folder\n"
            " Enter to confirm · Esc to cancel\n"
        )
        assert is_interactive_ui(pane) is True
        result = extract_interactive_content(pane)
        assert result is not None
        assert result.name == "TrustFolder"
        assert "Yes, I trust this folder" in result.content

    @pytest.mark.parametrize(
        "pane",
        [
            pytest.param("$ echo hello\nhello\n$\n", id="no_ui"),
            pytest.param("", id="empty"),
        ],
    )
    def test_returns_none(self, pane: str):
        assert extract_interactive_content(pane) is None

    def test_min_gap_too_small_returns_none(self):
        pane = "  Do you want to proceed?\n  Esc to cancel\n"
        assert extract_interactive_content(pane) is None


# ── is_interactive_ui ────────────────────────────────────────────────────


class TestIsInteractiveUI:
    def test_true_when_ui_present(self, sample_pane_exit_plan: str):
        assert is_interactive_ui(sample_pane_exit_plan) is True

    def test_false_when_no_ui(self, sample_pane_no_ui: str):
        assert is_interactive_ui(sample_pane_no_ui) is False

    def test_settings_is_interactive(self, sample_pane_settings: str):
        assert is_interactive_ui(sample_pane_settings) is True

    def test_false_for_empty_string(self):
        assert is_interactive_ui("") is False


# ── strip_pane_chrome ───────────────────────────────────────────────────


class TestStripPaneChrome:
    def test_strips_from_separator(self):
        lines = [
            "some output",
            "more output",
            "─" * 30,
            "❯",
            "─" * 30,
            "  [Opus 4.6] Context: 34%",
        ]
        assert strip_pane_chrome(lines) == ["some output", "more output"]

    def test_no_separator_returns_all(self):
        lines = ["line 1", "line 2", "line 3"]
        assert strip_pane_chrome(lines) == lines

    def test_short_separator_not_triggered(self):
        lines = ["output", "─" * 10, "more output"]
        assert strip_pane_chrome(lines) == lines

    def test_only_searches_last_10_lines(self):
        # Separator at line 0 with 15 lines total — outside the last-10 window
        lines = ["─" * 30] + [f"line {i}" for i in range(14)]
        assert strip_pane_chrome(lines) == lines


# ── extract_bash_output ─────────────────────────────────────────────────


class TestExtractBashOutput:
    def test_extracts_command_output(self):
        pane = "some context\n! echo hello\n⎿ hello\n"
        result = extract_bash_output(pane, "echo hello")
        assert result is not None
        assert "! echo hello" in result
        assert "hello" in result

    def test_command_not_found_returns_none(self):
        pane = "some context\njust normal output\n"
        assert extract_bash_output(pane, "echo hello") is None

    def test_chrome_stripped(self):
        pane = (
            "some context\n"
            "! ls\n"
            "⎿ file.txt\n"
            + "─" * 30
            + "\n"
            + "❯\n"
            + "─" * 30
            + "\n"
            + "  [Opus 4.6] Context: 34%\n"
        )
        result = extract_bash_output(pane, "ls")
        assert result is not None
        assert "file.txt" in result
        assert "Opus" not in result

    def test_prefix_match_long_command(self):
        pane = "! long_comma…\n⎿ output\n"
        result = extract_bash_output(pane, "long_command_that_gets_truncated")
        assert result is not None
        assert "output" in result

    def test_trailing_blank_lines_stripped(self):
        pane = "! echo hi\n⎿ hi\n\n\n"
        result = extract_bash_output(pane, "echo hi")
        assert result is not None
        assert not result.endswith("\n")


# ── is_claude_ready ──────────────────────────────────────────────────────


class TestIsClaudeReady:
    def test_realistic_claude_pane_is_ready(self):
        pane = (
            " ╭─── Claude Code v2.1.39 ───────────────────────────────────────╮\n"
            " │ Welcome back!                                                 │\n"
            " │ /Users/dev/project                                            │\n"
            " ╰───────────────────────────────────────────────────────────────╯\n"
            "\n"
            "──────────────────────────────────────────────────────────────────\n"
            '❯ Try "refactor <filepath>"\n'
            "──────────────────────────────────────────────────────────────────\n"
            "  [Opus 4.6] Context: 12% · ? for shortcuts\n"
        )
        assert is_claude_ready(pane) is True

    def test_idle_prompt_with_trailing_blank_lines(self, chrome: str):
        pane = f"● Done.\n\n{chrome}\n\n"
        assert is_claude_ready(pane) is True

    def test_status_line_pane_is_ready(self, sample_pane_status_line: str):
        assert is_claude_ready(sample_pane_status_line) is True

    @pytest.mark.parametrize(
        "pane",
        [
            pytest.param("", id="empty"),
            pytest.param("$ exec claude\n", id="shell_starting"),
            pytest.param("Loading Claude Code...\n", id="loading"),
            pytest.param("────────────────────\n❯ \n", id="missing_bottom_separator"),
            pytest.param("❯ \n", id="bare_prompt_no_separators"),
        ],
    )
    def test_not_ready(self, pane: str):
        assert is_claude_ready(pane) is False

    def test_false_when_trust_folder_open(self):
        pane = (
            " Quick safety check: Is this a project you created or one you trust?\n"
            " ❯ No, exit\n"
            "   Yes, I trust this folder\n"
            " Enter to confirm · Esc to cancel\n"
        )
        assert is_claude_ready(pane) is False

    def test_false_when_permission_prompt_open(self, sample_pane_permission: str):
        assert is_claude_ready(sample_pane_permission) is False


# ── plan_choice ──────────────────────────────────────────────────────────


class TestPlanChoice:
    def test_trust_folder_dialog(self):
        pane = (
            " ❯ No, exit\n"
            "   Yes, I trust this folder\n"
            " Enter to confirm · Esc to cancel\n"
        )
        assert plan_choice(pane, "yes") == ["Down", "Enter"]
        assert plan_choice(pane, "no") == ["Enter"]

    def test_trust_folder_full_with_header(self):
        pane = (
            " Quick safety check: Is this a project you created or one you trust?\n"
            " Claude Code'll be able to read, edit, and execute files here.\n"
            " Security guide\n"
            " ❯ No, exit\n"
            "   Yes, I trust this folder\n"
            " Enter to confirm · Esc to cancel\n"
        )
        assert plan_choice(pane, "yes") == ["Down", "Enter"]
        assert plan_choice(pane, "no") == ["Enter"]

    def test_trust_folder_highlighted_on_yes(self):
        pane = (
            "   No, exit\n"
            " ❯ Yes, I trust this folder\n"
            " Enter to confirm · Esc to cancel\n"
        )
        assert plan_choice(pane, "yes") == ["Enter"]
        assert plan_choice(pane, "no") == ["Up", "Enter"]

    def test_permission_prompt(self):
        pane = (
            " Do you want to proceed?\n"
            " ❯ 1. Yes\n"
            "   2. Yes, and don't ask again for this command\n"
            "   3. No, and tell Claude what to do differently (esc)\n"
        )
        assert plan_choice(pane, "yes") == ["Enter"]
        assert plan_choice(pane, "no") == ["Down", "Down", "Enter"]

    def test_permission_prompt_cursor_on_second_option(self):
        pane = (
            " Do you want to proceed?\n"
            "   1. Yes\n"
            " ❯ 2. Yes, and don't ask again for this command\n"
            "   3. No, and tell Claude what to do differently (esc)\n"
            " Esc to cancel\n"
        )
        assert plan_choice(pane, "yes") == ["Up", "Enter"]
        assert plan_choice(pane, "no") == ["Down", "Enter"]

    def test_bash_approval_prompt(self):
        pane = (
            " Bash command\n"
            "\n"
            "   pytest -q\n"
            "   Run test suite\n"
            "\n"
            " Do you want to proceed?\n"
            " ❯ 1. Yes\n"
            "   2. Yes, and don't ask again for pytest commands\n"
            "   3. No\n"
            "\n"
            " Esc to cancel\n"
        )
        assert plan_choice(pane, "yes") == ["Enter"]
        assert plan_choice(pane, "no") == ["Down", "Down", "Enter"]

    def test_deny_falls_back_to_escape_when_no_option_absent(self):
        pane = (
            " Do you want to proceed?\n"
            " ❯ 1. Yes\n"
            "   2. Yes, allow all edits during this session\n"
            " Esc to cancel\n"
        )
        assert plan_choice(pane, "yes") == ["Enter"]
        assert plan_choice(pane, "no") == ["Escape"]

    def test_unparseable_returns_none(self, sample_pane_settings: str):
        assert plan_choice("", "yes") is None
        assert plan_choice("", "no") is None
        assert plan_choice("plain text\nno prompt here\n", "yes") is None
        assert plan_choice("plain text\nno prompt here\n", "no") is None
        # Settings picker has no Yes/No options — must not falsely send Escape
        assert plan_choice(sample_pane_settings, "yes") is None
        assert plan_choice(sample_pane_settings, "no") is None


# ── New AskUserQuestion layout & plan_option ─────────────────────────────

_SAMPLE_ASK_USER_NEW = (
    "  Ask · New dinner\n"
    "  │ Which easy dinner should replace Crousti tacos au bœuf & avocat in Coach\n"
    "  │ Lun, Coach Mer and Coach Jeu (Mon, Wed, Thu)?\n"
    "  ❯ 1. Poulet & riz sauté aux légumes\n"
    "       One pan, 9 min. Already in Coach Mar and Coach Ven (Tue, Fri). 557\n"
    "       kcal, 22 g fat per portion.\n"
    "    2. Classic Cheeseburger\n"
    "       Your earlier pick. Burger bun, not one pan. 663 kcal per portion.\n"
    "    3. Other (tell me the recipe)\n"
    "       Send the Jow recipe name or link you want. I will check it before\n"
    "       adding.\n"
    "    4. Type something else\n"
    "  ↑/↓ to navigate · enter to select · esc to cancel\n"
)


class TestNewAskUserQuestionLayout:
    def test_detects_new_ask_layout_and_blocks_ready(self):
        assert is_interactive_ui(_SAMPLE_ASK_USER_NEW) is True
        assert is_claude_ready(_SAMPLE_ASK_USER_NEW) is False

    def test_extracts_question_without_bar_and_options_with_descriptions(self):
        result = extract_interactive_content(_SAMPLE_ASK_USER_NEW)
        assert result is not None
        assert result.name == "AskUserQuestion"
        assert "Ask · New dinner" in result.content
        assert "│" not in result.content
        assert (
            "Which easy dinner should replace Crousti tacos au bœuf & avocat in Coach "
            "Lun, Coach Mer and Coach Jeu (Mon, Wed, Thu)?"
        ) in result.content
        assert "1. Poulet & riz sauté aux légumes" in result.content
        assert (
            "One pan, 9 min. Already in Coach Mar and Coach Ven (Tue, Fri). 557 "
            "kcal, 22 g fat per portion."
        ) in result.content
        assert "2. Classic Cheeseburger" in result.content
        assert (
            "Your earlier pick. Burger bun, not one pan. 663 kcal per portion."
        ) in result.content
        assert "3. Other (tell me the recipe)" in result.content
        assert (
            "Send the Jow recipe name or link you want. I will check it before adding."
        ) in result.content
        assert "4. Type something else" in result.content

    def test_detects_esc_to_cancel_only_footer(self):
        pane = (
            "  Ask · Confirm\n"
            "  │ Proceed with deployment?\n"
            "  ❯ 1. Yes\n"
            "    2. No\n"
            "  esc to cancel\n"
        )
        result = extract_interactive_content(pane)
        assert result is not None
        assert result.name == "AskUserQuestion"
        assert "Proceed with deployment?" in result.content
        assert "│" not in result.content

    def test_parse_numbered_options_extracts_all_with_descriptions(self):
        opts = parse_numbered_options(_SAMPLE_ASK_USER_NEW)
        assert len(opts) == 4
        assert opts[0].number == 1
        assert opts[0].title == "Poulet & riz sauté aux légumes"
        assert opts[0].is_highlighted is True
        assert len(opts[0].description) == 2
        assert opts[1].number == 2
        assert opts[1].title == "Classic Cheeseburger"
        assert opts[1].is_highlighted is False
        assert opts[1].description == (
            "Your earlier pick. Burger bun, not one pan. 663 kcal per portion.",
        )
        assert opts[2].number == 3
        assert opts[2].title == "Other (tell me the recipe)"
        assert len(opts[2].description) == 2
        assert opts[3].number == 4
        assert opts[3].title == "Type something else"
        assert opts[3].description == ()

    def test_parse_numbered_options_when_cursor_on_third_option(self):
        pane = _SAMPLE_ASK_USER_NEW.replace("  ❯ 1. Poulet", "    1. Poulet").replace(
            "    3. Other", "  ❯ 3. Other"
        )
        opts = parse_numbered_options(pane)
        assert [o.number for o in opts] == [1, 2, 3, 4]
        assert [o.is_highlighted for o in opts] == [False, False, True, False]
        assert opts[0].description == (
            "One pan, 9 min. Already in Coach Mar and Coach Ven (Tue, Fri). 557",
            "kcal, 22 g fat per portion.",
        )
        assert opts[1].description == (
            "Your earlier pick. Burger bun, not one pan. 663 kcal per portion.",
        )
        assert opts[2].description == (
            "Send the Jow recipe name or link you want. I will check it before",
            "adding.",
        )


class TestPlanOption:
    def test_exact_sample_from_option_one(self):
        assert plan_option(_SAMPLE_ASK_USER_NEW, 1) == ["Enter"]
        assert plan_option(_SAMPLE_ASK_USER_NEW, 2) == ["Down", "Enter"]
        assert plan_option(_SAMPLE_ASK_USER_NEW, 3) == ["Down", "Down", "Enter"]
        assert plan_option(_SAMPLE_ASK_USER_NEW, 4) == ["Down", "Down", "Down", "Enter"]

    def test_navigates_up_and_down_from_option_three(self):
        pane = _SAMPLE_ASK_USER_NEW.replace("  ❯ 1. Poulet", "    1. Poulet").replace(
            "    3. Other", "  ❯ 3. Other"
        )
        assert plan_option(pane, 1) == ["Up", "Up", "Enter"]
        assert plan_option(pane, 2) == ["Up", "Enter"]
        assert plan_option(pane, 3) == ["Enter"]
        assert plan_option(pane, 4) == ["Down", "Enter"]

    def test_out_of_range_and_unparseable_return_none(self, chrome: str):
        assert plan_option(_SAMPLE_ASK_USER_NEW, 0) is None
        assert plan_option(_SAMPLE_ASK_USER_NEW, 5) is None
        assert plan_option("", 1) is None
        assert plan_option("plain text\nno options here\n", 1) is None
        assert plan_option(f"● Done\n{chrome}", 1) is None
        # Unnumbered prompt must not match plan_option
        trust = " ❯ No, exit\n   Yes, I trust this folder\n Enter to confirm\n"
        assert plan_option(trust, 1) is None

    def test_find_free_text_option(self):
        # Sample has both "Other (tell me the recipe)" and "Type something else":
        # prefers "Type something else" (#4)
        assert find_free_text_option(_SAMPLE_ASK_USER_NEW) == 4
        assert is_free_text_option_title("Type something else") is True
        assert is_free_text_option_title("Other (tell me the recipe)") is True
        assert is_free_text_option_title("Classic Cheeseburger") is False

        other_only = (
            "  Ask · Choice\n"
            "  │ Pick one?\n"
            "  ❯ 1. Alpha\n"
            "    2. Other\n"
            "  ↑/↓ to navigate · enter to select · esc to cancel\n"
        )
        assert find_free_text_option(other_only) == 2

        no_free_text = (
            "  Ask · Choice\n"
            "  │ Pick one?\n"
            "  ❯ 1. Alpha\n"
            "    2. Beta\n"
            "  ↑/↓ to navigate · enter to select · esc to cancel\n"
        )
        assert find_free_text_option(no_free_text) is None
