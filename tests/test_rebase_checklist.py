"""Guards for ``docs/REBASE_CHECKLIST.md``.

The Phase 4 PR chain is stacked, so merging it back onto a moved ``main``
has a handful of known follow-ups (examples index row, version metadata,
packaging guards). The checklist records them for the maintainer; these
tests keep the checklist honest and act as tripwires once the rebase lands.
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKLIST = REPO_ROOT / "docs" / "REBASE_CHECKLIST.md"
CONTRIBUTING = REPO_ROOT / "CONTRIBUTING.md"
EXAMPLES_README = REPO_ROOT / "examples" / "README.md"
CHUNKWISE = REPO_ROOT / "kda" / "chunkwise.py"
BENCHMARK = REPO_ROOT / "examples" / "benchmark.py"

PENDING_MARKER = "Status: PENDING"


def _text():
    assert CHECKLIST.is_file(), "docs/REBASE_CHECKLIST.md is missing"
    return CHECKLIST.read_text(encoding="utf-8")


def test_checklist_is_linked_from_contributing():
    """The checklist must be discoverable from the contributor docs."""
    text = CONTRIBUTING.read_text(encoding="utf-8")
    assert "docs/REBASE_CHECKLIST.md" in text, (
        "CONTRIBUTING.md no longer links docs/REBASE_CHECKLIST.md"
    )


def test_checklist_records_stack_scope():
    """The two pre-existing files the stack touches must stay documented."""
    text = _text()
    for needle in ("docs/PROJECT.md", "kda/__init__.py", "kda.variants"):
        assert needle in text, f"checklist dropped the {needle!r} scope note"


def test_checklist_names_followups_while_pending():
    """Before the rebase, every known follow-up must stay listed."""
    if CHUNKWISE.exists():
        pytest.skip("rebase has landed; the follow-up section is rewritten")
    text = _text()
    assert PENDING_MARKER in text, "checklist lost its PENDING status line"
    for needle in ("benchmark.py", "pyproject.toml", "0.2.0", "test_packaging.py"):
        assert needle in text, f"checklist dropped the {needle!r} follow-up"


def test_pending_marker_cleared_after_rebase():
    """Once ``kda/chunkwise.py`` exists in this tree, main has been merged
    or rebased in — the checklist must no longer claim PENDING."""
    if CHUNKWISE.exists():
        assert PENDING_MARKER not in _text(), (
            "kda/chunkwise.py is present but docs/REBASE_CHECKLIST.md still "
            "says PENDING — update the checklist (status + follow-ups)"
        )
    else:
        assert PENDING_MARKER in _text(), (
            "kda/chunkwise.py is absent but the PENDING marker is gone — "
            "the checklist's status line was changed prematurely"
        )


def test_benchmark_example_indexed_when_present():
    """Tripwire for follow-up 1: main's ``examples/benchmark.py`` must be
    indexed in ``examples/README.md`` as soon as it exists in this tree."""
    if BENCHMARK.exists():
        text = EXAMPLES_README.read_text(encoding="utf-8")
        assert "`benchmark.py`" in text, (
            "examples/benchmark.py exists but is not indexed in "
            "examples/README.md — see docs/REBASE_CHECKLIST.md follow-up 1"
        )
