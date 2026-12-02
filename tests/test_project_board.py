"""Consistency guards for the docs/PROJECT.md board mirror.

docs/PROJECT.md is a readable mirror of the GitHub issue backlog. Cards move
from the "Ready to start" table into per-epic "(in progress)" markers as work
is picked up; these tests keep the two representations from disagreeing (a
card advertised as ready while a PR for it is already open invites duplicate
work).
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_MD = REPO_ROOT / "docs" / "PROJECT.md"

READY_HEADING = "## Status: Ready to start"
# Issue numbers are only matched in leading table cells ("| #12 | ...") so
# prose references such as "(#64, #62, and #63)" never count as listings.
ROW_ISSUE_RE = re.compile(r"^\| *#(\d+) *\|")


def _read() -> str:
    assert PROJECT_MD.is_file(), "docs/PROJECT.md is missing"
    return PROJECT_MD.read_text(encoding="utf-8")


def _ready_section(text: str) -> str:
    assert READY_HEADING in text, "docs/PROJECT.md lost its Ready-to-start section"
    rest = text.split(READY_HEADING, 1)[1]
    nxt = rest.find("\n## ")
    return rest if nxt == -1 else rest[:nxt]


def _row_issues(section_text: str) -> set[int]:
    return {
        int(m.group(1))
        for line in section_text.splitlines()
        if (m := ROW_ISSUE_RE.match(line))
    }


def _in_progress_issues(text: str) -> set[int]:
    """Issues whose table row carries an "(in progress)" marker."""
    found = set()
    for line in text.splitlines():
        if "(in progress)" in line and (m := ROW_ISSUE_RE.match(line)):
            found.add(int(m.group(1)))
    return found


def test_ready_table_excludes_in_progress_cards() -> None:
    """No card may be advertised as ready while marked in progress elsewhere."""
    text = _read()
    ready = _row_issues(_ready_section(text))
    in_progress = _in_progress_issues(text)
    overlap = ready & in_progress
    assert not overlap, (
        f"cards marked '(in progress)' still listed under 'Ready to start': "
        f"{sorted(overlap)} — move them out of the ready table"
    )


def test_ready_cards_are_tracked_in_a_phase_table() -> None:
    """Every ready card must also appear in an epic or standalone table."""
    text = _read()
    ready = _row_issues(_ready_section(text))
    assert ready, "Ready-to-start table is unexpectedly empty"
    outside_ready = text.replace(_ready_section(text), "", 1)
    orphans = ready - _row_issues(outside_ready)
    assert not orphans, (
        f"ready cards missing from every epic/standalone table: {sorted(orphans)}"
    )


def test_in_progress_cards_are_not_double_listed_as_ready_and_blocked() -> None:
    """An in-progress card's epic-table row must not also say '— (ready)'."""
    text = _read()
    for line in text.splitlines():
        if "(in progress)" in line and ROW_ISSUE_RE.match(line):
            assert "— (ready)" not in line, (
                f"row is marked both in progress and ready: {line.strip()}"
            )


def test_ready_section_explains_moved_cards() -> None:
    """Cards moved out of the ready table must leave a pointer, not vanish."""
    text = _read()
    section = _ready_section(text)
    moved = [
        issue
        for issue in _in_progress_issues(text)
        if f"#{issue} " in section or f"#{issue}," in section or f"#{issue}\n" in section
    ]
    # Only enforced once at least one card has actually been moved out.
    ready = _row_issues(section)
    if any(issue not in ready for issue in _in_progress_issues(text)):
        assert "open PR" in section or "in progress" in section, (
            "cards were moved out of the Ready-to-start table without a note "
            "saying where they went"
        )
        assert moved or "#" in section.split("| --- |")[-1], (
            "the Ready-to-start note no longer names any moved card"
        )
