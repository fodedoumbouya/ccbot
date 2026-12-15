"""Terminal output parser — detects Claude Code UI elements in pane text.

Parses captured tmux pane content to detect:
  - Interactive UIs (AskUserQuestion, ExitPlanMode, Permission Prompt,
    RestoreCheckpoint) via regex-based UIPattern matching with top/bottom
    delimiters.
  - Status line (spinner characters + working text) by scanning from bottom up.

All Claude Code text patterns live here. To support a new UI type or
a changed Claude Code version, edit UI_PATTERNS / STATUS_SPINNERS.

Key functions: is_interactive_ui(), extract_interactive_content(),
is_claude_ready(), plan_choice(), plan_option(), parse_numbered_options(),
find_free_text_option(), is_free_text_option_title(), parse_status_line(),
strip_pane_chrome(), extract_bash_output().
"""

import re
from dataclasses import dataclass
from typing import Literal


@dataclass
class InteractiveUIContent:
    """Content extracted from an interactive UI."""

    content: str  # The extracted display content
    name: str = ""  # Pattern name that matched (e.g. "AskUserQuestion")


@dataclass(frozen=True)
class UIPattern:
    """A text-marker pair that delimits an interactive UI region.

    Extraction scans lines top-down: the first line matching any `top` pattern
    marks the start, the first subsequent line matching any `bottom` pattern
    marks the end.  Both boundary lines are included in the extracted content.

    ``top`` and ``bottom`` are tuples of compiled regexes — any single match
    is sufficient.  This accommodates wording changes across Claude Code
    versions (e.g. a reworded confirmation prompt).
    """

    name: str  # Descriptive label (not used programmatically)
    top: tuple[re.Pattern[str], ...]
    bottom: tuple[re.Pattern[str], ...]
    min_gap: int = 2  # minimum lines between top and bottom (inclusive)


# ── UI pattern definitions (order matters — first match wins) ────────────

UI_PATTERNS: list[UIPattern] = [
    UIPattern(
        name="ExitPlanMode",
        top=(
            re.compile(r"^\s*Would you like to proceed\?"),
            # v2.1.29+: longer prefix that may wrap across lines
            re.compile(r"^\s*Claude has written up a plan"),
        ),
        bottom=(
            re.compile(r"^\s*ctrl-g to edit in "),
            re.compile(r"^\s*Esc to (cancel|exit)"),
        ),
    ),
    UIPattern(
        name="AskUserQuestion",
        top=(re.compile(r"^\s*Ask\s+·\s+"),),
        bottom=(
            re.compile(r"enter to select", re.IGNORECASE),
            re.compile(r"esc to cancel", re.IGNORECASE),
        ),
        min_gap=2,
    ),
    UIPattern(
        name="AskUserQuestion",
        top=(re.compile(r"^\s*←\s+[☐✔☒]"),),  # Multi-tab: no bottom needed
        bottom=(),
        min_gap=1,
    ),
    UIPattern(
        name="AskUserQuestion",
        top=(re.compile(r"^\s*[☐✔☒]"),),  # Single-tab: bottom required
        bottom=(re.compile(r"^\s*Enter to select"),),
        min_gap=1,
    ),
    UIPattern(
        name="PermissionPrompt",
        top=(
            re.compile(r"^\s*Do you want to proceed\?"),
            re.compile(r"^\s*Do you want to make this edit"),
            re.compile(r"^\s*Do you want to create \S"),
            re.compile(r"^\s*Do you want to delete \S"),
        ),
        bottom=(re.compile(r"^\s*Esc to cancel"),),
    ),
    UIPattern(
        name="TrustFolder",
        top=(
            re.compile(r"Is this a project you created or one you trust"),
            re.compile(r"Yes, I trust this folder"),
        ),
        bottom=(
            re.compile(r"Enter to confirm"),
            re.compile(r"Esc to (cancel|exit)"),
        ),
        min_gap=1,
    ),
    UIPattern(
        # Permission menu with numbered choices (no "Esc to cancel" line)
        name="PermissionPrompt",
        top=(re.compile(r"^\s*❯\s*1\.\s*Yes"),),
        bottom=(),
        min_gap=2,
    ),
    UIPattern(
        # Bash command approval
        name="BashApproval",
        top=(
            re.compile(r"^\s*Bash command\s*$"),
            re.compile(r"^\s*This command requires approval"),
        ),
        bottom=(re.compile(r"^\s*Esc to cancel"),),
    ),
    UIPattern(
        name="RestoreCheckpoint",
        top=(re.compile(r"^\s*Restore the code"),),
        bottom=(re.compile(r"^\s*Enter to continue"),),
    ),
    UIPattern(
        name="Settings",
        top=(
            re.compile(r"^\s*Settings:.*tab to cycle"),
            re.compile(r"^\s*Select model"),
        ),
        bottom=(
            re.compile(r"Esc to cancel"),
            re.compile(r"Esc to exit"),
            re.compile(r"Enter to confirm"),
            re.compile(r"^\s*Type to filter"),
        ),
    ),
]


# ── Post-processing ──────────────────────────────────────────────────────

_RE_LONG_DASH = re.compile(r"^─{5,}$")
_RE_ASK_HEADER = re.compile(r"^\s*Ask\s+·\s+")
_RE_QUESTION_BAR = re.compile(r"^\s*│\s?(.*)$")


def _shorten_separators(text: str) -> str:
    """Replace lines of 5+ ─ characters with exactly ─────."""
    return "\n".join(
        "─────" if _RE_LONG_DASH.match(line) else line for line in text.split("\n")
    )


def _format_ask_question(region_lines: list[str]) -> str:
    """Format the ``Ask · <topic>`` layout cleanly for mobile Telegram display.

    Strips the leading ``│`` bar from question lines and formats each numbered
    option with its wrapped description lines so the owner can read it easily.
    Falls back to bar-stripped raw lines if no numbered options are parsed.
    """
    header = region_lines[0].strip()
    body_lines = region_lines[1:]
    # Drop trailing footer hint line (e.g. "↑/↓ to navigate · enter to select · esc to cancel")
    if body_lines and (
        re.search(r"enter to select|esc to cancel", body_lines[-1], re.IGNORECASE)
    ):
        body_lines = body_lines[:-1]

    question_paragraphs: list[str] = []
    current_para: list[str] = []
    for line in body_lines:
        m = _RE_QUESTION_BAR.match(line)
        if m:
            piece = m.group(1).strip()
            if piece:
                current_para.append(piece)
            elif current_para:
                question_paragraphs.append(" ".join(current_para))
                current_para = []
    if current_para:
        question_paragraphs.append(" ".join(current_para))

    options = parse_numbered_options("\n".join(body_lines))
    if not options:
        cleaned = [header]
        for line in body_lines:
            m = _RE_QUESTION_BAR.match(line)
            cleaned.append(m.group(1) if m else line)
        return _shorten_separators("\n".join(cleaned).rstrip())

    sections: list[str] = [header]
    if question_paragraphs:
        sections.append("\n".join(question_paragraphs))

    opt_blocks: list[str] = []
    for opt in options:
        prefix = "❯ " if opt.is_highlighted else ""
        opt_text = f"{prefix}{opt.number}. {opt.title}"
        if opt.description:
            opt_text += "\n  " + " ".join(opt.description)
        opt_blocks.append(opt_text)
    sections.append("\n\n".join(opt_blocks))

    return "\n\n".join(sections)


# ── Core extraction ──────────────────────────────────────────────────────


def _try_extract(lines: list[str], pattern: UIPattern) -> InteractiveUIContent | None:
    """Try to extract content matching a single UI pattern.

    When ``pattern.bottom`` is empty, the region extends from the top marker
    to the last non-empty line (used for multi-tab AskUserQuestion where the
    bottom delimiter varies by tab).
    """
    top_idx: int | None = None
    bottom_idx: int | None = None

    for i, line in enumerate(lines):
        if top_idx is None:
            if any(p.search(line) for p in pattern.top):
                top_idx = i
        elif pattern.bottom and any(p.search(line) for p in pattern.bottom):
            bottom_idx = i
            break

    if top_idx is None:
        return None

    # No bottom patterns → use last non-empty line as boundary
    if not pattern.bottom:
        for i in range(len(lines) - 1, top_idx, -1):
            if lines[i].strip():
                bottom_idx = i
                break

    if bottom_idx is None or bottom_idx - top_idx < pattern.min_gap:
        return None

    region = lines[top_idx : bottom_idx + 1]
    if pattern.name == "AskUserQuestion" and _RE_ASK_HEADER.match(region[0]):
        return InteractiveUIContent(
            content=_format_ask_question(region), name=pattern.name
        )

    content = "\n".join(region).rstrip()
    return InteractiveUIContent(content=_shorten_separators(content), name=pattern.name)


# ── Public API ───────────────────────────────────────────────────────────


def extract_interactive_content(pane_text: str) -> InteractiveUIContent | None:
    """Extract content from an interactive UI in terminal output.

    Tries each UI pattern in declaration order; first match wins.
    Returns None if no recognizable interactive UI is found.
    """
    if not pane_text:
        return None

    lines = pane_text.strip().split("\n")
    for pattern in UI_PATTERNS:
        result = _try_extract(lines, pattern)
        if result:
            return result
    return None


def is_interactive_ui(pane_text: str) -> bool:
    """Check if terminal currently shows an interactive UI."""
    return extract_interactive_content(pane_text) is not None


# ── Readiness detection & Approve/Deny / Option choice planning ─────────

_RE_HIGHLIGHTED_OPTION = re.compile(r"^(\s*)❯(\s+)(\S.*)$")
_RE_NUMBERED_OPTION = re.compile(r"^(\d+)\.\s+(.+)$")
_RE_OPTION_NUMBER_PREFIX = re.compile(r"^\d+\.\s*")
_RE_UI_FOOTER = re.compile(
    r"^\s*(?:Enter to |Esc to |Tab to |ctrl-|↑/↓)", re.IGNORECASE
)
_RE_OPT_YES = re.compile(r"^yes(?:\b|$)", re.IGNORECASE)
_RE_OPT_NO = re.compile(r"^no(?:\b|$)", re.IGNORECASE)
_RE_OPT_TYPE_SOMETHING = re.compile(r"^type\s+something\b", re.IGNORECASE)
_RE_OPT_OTHER = re.compile(r"^other(?:\b|$)", re.IGNORECASE)


@dataclass(frozen=True)
class PromptOption:
    """A numbered option parsed from an interactive terminal prompt."""

    number: int
    title: str
    description: tuple[str, ...] = ()
    is_highlighted: bool = False


def _is_separator_line(line: str, min_len: int = 4) -> bool:
    """Return True if *line* consists solely of at least *min_len* ``─`` chars."""
    stripped = line.strip()
    return len(stripped) >= min_len and all(c == "─" for c in stripped)


def is_claude_ready(pane_text: str) -> bool:
    """Return True if the pane shows Claude Code's ready input box.

    Detects a line starting with ``❯`` sandwiched between two horizontal
    ``────`` separator lines near the bottom of the pane.  Returns False
    while an interactive UI is open.
    """
    if not pane_text or is_interactive_ui(pane_text):
        return False

    lines = pane_text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    tail = lines[-15:]
    sep_indices = [i for i, line in enumerate(tail) if _is_separator_line(line)]
    if len(sep_indices) < 2:
        return False

    for idx in range(len(sep_indices) - 2, -1, -1):
        top_sep = sep_indices[idx]
        bot_sep = sep_indices[idx + 1]
        if bot_sep - top_sep > 6:
            continue
        for line in tail[top_sep + 1 : bot_sep]:
            if line.lstrip().startswith("❯"):
                return True
    return False


def _is_option_boundary(line: str) -> bool:
    """Return True if *line* terminates a contiguous option block."""
    if not line.strip():
        return True
    if _is_separator_line(line):
        return True
    return _RE_UI_FOOTER.match(line) is not None


def _leading_spaces(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def plan_choice(pane_text: str, want: Literal["yes", "no"]) -> list[str] | None:
    """Plan tmux key names to select a Yes/No option in an interactive prompt.

    Parses the contiguous option list around the bottom-most highlighted
    ``❯ <option>`` line.  Option lines may optionally be prefixed by a number
    such as ``1.``.

    - ``want="yes"``: navigates to the first option starting with ``Yes``
      (case-insensitive) and presses ``Enter``.
    - ``want="no"``: navigates to the first option starting with ``No``
      (case-insensitive) and presses ``Enter``, or returns ``["Escape"]`` if
      no ``No`` option is present in a recognized Yes/No prompt.

    Returns ``None`` if the prompt cannot be parsed reliably.
    """
    if not pane_text:
        return None

    lines = pane_text.splitlines()

    # Locate the bottom-most highlighted option line (active prompt cursor)
    hi_idx: int | None = None
    hi_match: re.Match[str] | None = None
    for i in range(len(lines) - 1, -1, -1):
        m = _RE_HIGHLIGHTED_OPTION.match(lines[i])
        if m:
            hi_idx = i
            hi_match = m
            break

    if hi_idx is None or hi_match is None:
        return None

    marker_indent = len(hi_match.group(1))
    text_col = marker_indent + 1 + len(hi_match.group(2))
    hi_raw = hi_match.group(3).strip()
    hi_is_numbered = _RE_NUMBERED_OPTION.match(hi_raw) is not None

    def _collect_direction(indices: range) -> list[str]:
        collected: list[str] = []
        for idx in indices:
            line = lines[idx]
            if _is_option_boundary(line):
                break
            indent = _leading_spaces(line)
            if indent <= marker_indent:
                break
            stripped = line.strip()
            if hi_is_numbered:
                if _RE_NUMBERED_OPTION.match(stripped):
                    collected.append(stripped)
                elif indent > text_col:
                    # Wrapped continuation line of a numbered option
                    continue
                else:
                    break
            else:
                collected.append(stripped)
        return collected

    above = list(reversed(_collect_direction(range(hi_idx - 1, -1, -1))))
    below = _collect_direction(range(hi_idx + 1, len(lines)))

    raw_options = [*above, hi_raw, *below]
    hi_pos = len(above)

    clean_options = [
        _RE_OPTION_NUMBER_PREFIX.sub("", opt).strip() for opt in raw_options
    ]

    yes_idx = next(
        (i for i, opt in enumerate(clean_options) if _RE_OPT_YES.match(opt)), None
    )
    no_idx = next(
        (i for i, opt in enumerate(clean_options) if _RE_OPT_NO.match(opt)), None
    )

    if yes_idx is None and no_idx is None:
        return None

    if want == "yes":
        if yes_idx is None:
            return None
        target = yes_idx
    else:
        if no_idx is None:
            return ["Escape"]
        target = no_idx

    delta = target - hi_pos
    if delta > 0:
        return ["Down"] * delta + ["Enter"]
    if delta < 0:
        return ["Up"] * (-delta) + ["Enter"]
    return ["Enter"]


def parse_numbered_options(pane_text: str) -> list[PromptOption]:
    """Parse the contiguous numbered option list around the highlighted ``❯`` line.

    Locates the bottom-most highlighted numbered option (``❯ <n>. <title>``) and
    collects sibling numbered options above and below it, attaching indented
    description lines to their preceding option.

    Returns an empty list if no highlighted numbered option is found.
    """
    if not pane_text:
        return []

    lines = pane_text.splitlines()

    hi_idx: int | None = None
    hi_match: re.Match[str] | None = None
    hi_num_match: re.Match[str] | None = None
    for i in range(len(lines) - 1, -1, -1):
        m = _RE_HIGHLIGHTED_OPTION.match(lines[i])
        if m:
            nm = _RE_NUMBERED_OPTION.match(m.group(3).strip())
            if nm:
                hi_idx = i
                hi_match = m
                hi_num_match = nm
                break

    if hi_idx is None or hi_match is None or hi_num_match is None:
        return []

    marker_indent = len(hi_match.group(1))
    text_col = marker_indent + 1 + len(hi_match.group(2))

    # Scan upwards from hi_idx - 1; description lines appear below their option
    # in the pane, so when scanning up they precede their owning option line.
    above: list[PromptOption] = []
    pending_desc: list[str] = []
    for idx in range(hi_idx - 1, -1, -1):
        line = lines[idx]
        if _is_option_boundary(line):
            break
        indent = _leading_spaces(line)
        if indent <= marker_indent:
            break
        stripped = line.strip()
        nm = _RE_NUMBERED_OPTION.match(stripped)
        if nm:
            above.append(
                PromptOption(
                    number=int(nm.group(1)),
                    title=nm.group(2).strip(),
                    description=tuple(reversed(pending_desc)),
                    is_highlighted=False,
                )
            )
            pending_desc = []
        elif indent > text_col:
            pending_desc.append(stripped)
        else:
            break
    above.reverse()

    # Scan downwards from hi_idx + 1; description lines immediately following
    # hi_idx belong to the highlighted option itself.
    hi_desc_lines: list[str] = []
    below_items: list[tuple[int, str, list[str]]] = []
    active_desc: list[str] = hi_desc_lines
    for idx in range(hi_idx + 1, len(lines)):
        line = lines[idx]
        if _is_option_boundary(line):
            break
        indent = _leading_spaces(line)
        if indent <= marker_indent:
            break
        stripped = line.strip()
        nm = _RE_NUMBERED_OPTION.match(stripped)
        if nm:
            desc_bucket: list[str] = []
            below_items.append((int(nm.group(1)), nm.group(2).strip(), desc_bucket))
            active_desc = desc_bucket
        elif indent > text_col:
            active_desc.append(stripped)
        else:
            break

    hi_opt = PromptOption(
        number=int(hi_num_match.group(1)),
        title=hi_num_match.group(2).strip(),
        description=tuple(hi_desc_lines),
        is_highlighted=True,
    )
    below_opts = [
        PromptOption(
            number=num,
            title=title,
            description=tuple(desc),
            is_highlighted=False,
        )
        for num, title, desc in below_items
    ]
    return [*above, hi_opt, *below_opts]


def plan_option(pane_text: str, n: int) -> list[str] | None:
    """Plan tmux key names to select numbered option *n* in an interactive prompt.

    Computes the vertical navigation (``Down`` / ``Up``) from the currently
    highlighted ``❯`` option to the option numbered *n*, followed by ``Enter``.
    Returns ``None`` if the prompt cannot be parsed or option *n* is absent.
    """
    if n < 1:
        return None
    options = parse_numbered_options(pane_text)
    if not options:
        return None

    hi_pos = next((i for i, opt in enumerate(options) if opt.is_highlighted), None)
    target = next((i for i, opt in enumerate(options) if opt.number == n), None)
    if hi_pos is None or target is None:
        return None

    delta = target - hi_pos
    if delta > 0:
        return ["Down"] * delta + ["Enter"]
    if delta < 0:
        return ["Up"] * (-delta) + ["Enter"]
    return ["Enter"]


def is_free_text_option_title(title: str) -> bool:
    """Return True if an option title represents a free-text input choice."""
    stripped = title.strip()
    return bool(_RE_OPT_TYPE_SOMETHING.match(stripped) or _RE_OPT_OTHER.match(stripped))


def find_free_text_option(pane_text: str) -> int | None:
    """Return the option number for ``Type something else`` / ``Other``, or None.

    Prefers ``Type something ...`` over ``Other ...`` when both are present.
    """
    options = parse_numbered_options(pane_text)
    if not options:
        return None
    for opt in options:
        if _RE_OPT_TYPE_SOMETHING.match(opt.title):
            return opt.number
    for opt in options:
        if _RE_OPT_OTHER.match(opt.title):
            return opt.number
    return None


# ── Status line parsing ─────────────────────────────────────────────────

# Spinner characters Claude Code uses in its status line
STATUS_SPINNERS = frozenset(["·", "✻", "✽", "✶", "✳", "✢"])


def parse_status_line(pane_text: str) -> str | None:
    """Extract the Claude Code status line from terminal output.

    The status line (spinner + working text) appears immediately above
    the chrome separator (a full line of ``─`` characters).  We locate
    the separator first, then check the line just above it — this avoids
    false positives from ``·`` bullets in Claude's regular output.

    Returns the text after the spinner, or None if no status line found.
    """
    if not pane_text:
        return None

    lines = pane_text.split("\n")

    # Find the chrome separator: topmost ──── line in the last 10 lines
    chrome_idx: int | None = None
    search_start = max(0, len(lines) - 10)
    for i in range(search_start, len(lines)):
        stripped = lines[i].strip()
        if len(stripped) >= 20 and all(c == "─" for c in stripped):
            chrome_idx = i
            break

    if chrome_idx is None:
        return None  # No chrome visible — can't determine status

    # Check lines just above the separator (skip blanks, up to 4 lines)
    for i in range(chrome_idx - 1, max(chrome_idx - 5, -1), -1):
        line = lines[i].strip()
        if not line:
            continue
        if line[0] in STATUS_SPINNERS:
            return line[1:].strip()
        # First non-empty line above separator isn't a spinner → no status
        return None
    return None


# ── Pane chrome stripping & bash output extraction ─────────────────────


def strip_pane_chrome(lines: list[str]) -> list[str]:
    """Strip Claude Code's bottom chrome (prompt area + status bar).

    The bottom of the pane looks like::

        ────────────────────────  (separator)
        ❯                        (prompt)
        ────────────────────────  (separator)
          [Opus 4.6] Context: 34%
          ⏵⏵ bypass permissions…

    This function finds the topmost ``────`` separator in the last 10 lines
    and strips everything from there down.
    """
    search_start = max(0, len(lines) - 10)
    for i in range(search_start, len(lines)):
        stripped = lines[i].strip()
        if len(stripped) >= 20 and all(c == "─" for c in stripped):
            return lines[:i]
    return lines


def extract_bash_output(pane_text: str, command: str) -> str | None:
    """Extract ``!`` command output from a captured tmux pane.

    Searches from the bottom for the ``! <command>`` echo line, then
    returns that line and everything below it (including the ``⎿`` output).
    Returns *None* if the command echo wasn't found.
    """
    lines = strip_pane_chrome(pane_text.splitlines())

    # Find the last "! <command>" echo line (search from bottom).
    # Match on the first 10 chars of the command in case the line is truncated.
    cmd_idx: int | None = None
    match_prefix = command[:10]
    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].strip()
        if stripped.startswith(f"! {match_prefix}") or stripped.startswith(
            f"!{match_prefix}"
        ):
            cmd_idx = i
            break

    if cmd_idx is None:
        return None

    # Include the command echo line and everything after it
    raw_output = lines[cmd_idx:]

    # Strip trailing empty lines
    while raw_output and not raw_output[-1].strip():
        raw_output.pop()

    if not raw_output:
        return None

    return "\n".join(raw_output).strip()


# ── Usage modal parsing ──────────────────────────────────────────────────────────


@dataclass
class UsageInfo:
    """Parsed output from Claude Code's /usage modal."""

    raw_text: str  # Full captured pane text
    parsed_lines: list[str]  # Cleaned content lines from the modal


def parse_usage_output(pane_text: str) -> UsageInfo | None:
    """Extract usage information from Claude Code's /usage settings tab.

    The /usage modal shows a Settings overlay with a "Usage" tab containing
    progress bars and reset times.  This parser looks for the Settings header
    line, then collects all content until "Esc to cancel".

    Returns UsageInfo with cleaned lines, or None if not detected.
    """
    if not pane_text:
        return None

    lines = pane_text.strip().split("\n")

    # Find the Settings header that indicates we're in the usage modal
    start_idx: int | None = None
    end_idx: int | None = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if start_idx is None:
            # The usage tab header line
            if "Settings:" in stripped and "Usage" in stripped:
                start_idx = i + 1  # skip the header itself
        else:
            if stripped.startswith("Esc to"):
                end_idx = i
                break

    if start_idx is None:
        return None
    if end_idx is None:
        end_idx = len(lines)

    # Collect content lines, stripping progress bar characters and whitespace
    cleaned: list[str] = []
    for line in lines[start_idx:end_idx]:
        # Strip the line but preserve meaningful content
        stripped = line.strip()
        if not stripped:
            continue
        # Remove progress bar block characters but keep the rest
        # Progress bars are like: █████▋   38% used
        # Strip leading block chars, keep the percentage
        stripped = re.sub(r"^[\u2580-\u259f\s]+", "", stripped).strip()
        if stripped:
            cleaned.append(stripped)

    if cleaned:
        return UsageInfo(raw_text=pane_text, parsed_lines=cleaned)

    return None
