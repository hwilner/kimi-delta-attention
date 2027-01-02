"""Guards for ``docs/REBASE_CHECKLIST.md``.

The Phase 4 PR chain is stacked, so merging it back onto a moved ``main``
has a handful of known follow-ups (examples index row, version metadata,
packaging guards). The checklist records them for the maintainer; these
tests keep the checklist honest and act as tripwires once the rebase lands.
"""

import re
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


def _stack_scope_section():
    """The checklist's ``## What the stack changes`` section."""
    text = _text()
    m = re.search(r"^## What the stack changes\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert m, "checklist lost its '## What the stack changes' section"
    return m.group(1)


def test_checklist_records_stack_scope():
    """All pre-existing files the stack touches must stay documented in the
    stack-scope section (not merely mentioned elsewhere in the checklist)."""
    section = _stack_scope_section()
    assert "three pre-existing files" in section, (
        "checklist still describes the wrong number of pre-existing stack files"
    )
    for needle in ("docs/PROJECT.md", "kda/__init__.py", "CONTRIBUTING.md", "kda.variants"):
        assert needle in section, f"checklist dropped the {needle!r} scope note"
    assert "main has not touched" not in section, (
        "checklist still claims main leaves docs/PROJECT.md untouched; "
        "current main edits the board file"
    )


def test_checklist_names_followups_while_pending():
    """Before the rebase, every known follow-up must stay listed."""
    if CHUNKWISE.exists():
        pytest.skip("rebase has landed; the follow-up section is rewritten")
    text = _text()
    assert PENDING_MARKER in text, "checklist lost its PENDING status line"
    for needle in (
        "benchmark.py",
        "pyproject.toml",
        "0.2.0",
        "test_packaging.py",
        "docs/PROJECT.md",
        "CONTRIBUTING.md",
        "KDADPLRChunkwise",
        "BlockScaledFP8State",
    ):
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



def test_checklist_records_current_main_docs_overlap():
    """Pre-rebase guard for the 2026-12-24 main movement: the checklist must
    record that current main now overlaps docs/PROJECT.md and adds
    docs/RESULTS.md, so maintainers do not apply the older take-ours guidance."""
    if CHUNKWISE.exists():
        pytest.skip("rebase has landed; the overlap section is rewritten")
    text = _text()
    m = re.search(r"^## What main changed .*?\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert m, "checklist lost its 'What main changed' section"
    section = m.group(1)
    for needle in (
        "docs/PROJECT.md",
        "`docs/RESULTS.md` at `e86f971`",
        "README.md",
        "semantic 3-way merge",
        "`CONTRIBUTING.md`: main extends the CI-equivalent bullet",
    ):
        assert needle in section, f"checklist dropped the current-main {needle!r} note"


def _merge_order_section():
    """The checklist's ``## Merge order`` section, up to the next heading."""
    text = _text()
    m = re.search(r"^## Merge order\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert m, "checklist lost its '## Merge order' section"
    return m.group(1)


def _merge_order_rows():
    """(PR number, branch) pairs from the merge-order table, in row order."""
    rows = []
    for line in _merge_order_section().splitlines():
        m = re.match(r"\|\s*#(\d+)\s*\|\s*`([^`]+)`\s*\|", line)
        if m:
            rows.append((int(m.group(1)), m.group(2)))
    return rows


def test_merge_order_table_matches_prose_range():
    """Every prose PR range must end at the merge-order table's last PR —
    the intro's '(#39, #43-#NN)' and the section's '#43 through #NN'."""
    rows = _merge_order_rows()
    assert rows, "merge-order table has no PR rows"
    last = max(pr for pr, _ in rows)
    intro = re.search(r"\(#39, #43\S+#(\d+)\)", _text())
    assert intro, "checklist intro lost its '(#39, #43–#NN)' stack range"
    through = re.search(r"#43 through #(\d+)", _merge_order_section())
    assert through, "merge-order prose lost its '#43 through #NN' range"
    assert int(intro.group(1)) == last, (
        f"intro range ends at #{intro.group(1)} but the merge-order table's "
        f"last PR is #{last} — update one of them"
    )
    assert int(through.group(1)) == last, (
        f"merge-order prose ends at #{through.group(1)} but the table's "
        f"last PR is #{last} — update one of them"
    )


def test_merge_order_table_is_contiguous_sorted_and_unique():
    """The table is the full chain: #39, then #43..NN with no gaps, no
    duplicates, ascending merge order."""
    prs = [pr for pr, _ in _merge_order_rows()]
    assert prs, "merge-order table has no PR rows"
    assert prs == sorted(prs), "merge-order rows are not in ascending order"
    assert len(prs) == len(set(prs)), "a PR appears twice in the merge order"
    expected = [39] + list(range(43, max(prs) + 1))
    assert prs == expected, (
        f"merge-order table skips PRs: expected {expected}, found {prs} — "
        "either a stacked PR forgot to append its row, or the chain changed"
    )


def test_merge_order_rows_name_research_branches():
    """Every merge-order row names the ``research/`` branch that carries it,
    and the documented #40-#42 gap note survives."""
    rows = _merge_order_rows()
    assert rows, "merge-order table has no PR rows"
    for pr, branch in rows:
        assert branch.startswith("research/"), (
            f"merge-order row for #{pr} names {branch!r}, not a research/* "
            "branch"
        )
    assert "#40" in _merge_order_section(), (
        "merge-order section dropped the note that no PRs #40-#42 exist "
        "(the chain goes #39 -> #43)"
    )


def test_merge_order_branch_names_unique():
    """No two merge-order rows may name the same branch — a duplicated
    branch means a row was copy-pasted without updating (or two PRs were
    cut from the same tip), and the map would send both to one branch.
    PR-number uniqueness is checked separately; this is the branch side."""
    rows = _merge_order_rows()
    assert rows, "merge-order table has no PR rows"
    branches = [branch for _, branch in rows]
    dupes = sorted({b for b in branches if branches.count(b) > 1})
    assert not dupes, (
        f"merge-order table names branch(es) {dupes} on more than one row — "
        "each stacked PR carries its own research/* branch"
    )


PROJECT_MD = REPO_ROOT / "docs" / "PROJECT.md"


def _in_progress_issues():
    """Issue numbers whose PROJECT.md board row is marked '(in progress)'."""
    text = PROJECT_MD.read_text(encoding="utf-8")
    issues = set()
    for line in text.splitlines():
        if "(in progress)" not in line:
            continue
        m = re.match(r"\|\s*#(\d+)\s*\|", line)
        if m:
            issues.add(int(m.group(1)))
    return issues


def _merge_order_lands_issues():
    """Issue numbers named in the merge-order table's 'Lands' column only
    (the PR-number and branch cells are excluded)."""
    lands = set()
    for line in _merge_order_section().splitlines():
        cells = [c.strip() for c in line.split("|")]
        # "| #39 | `branch` | lands |" -> cells[3] is the Lands column
        if len(cells) >= 4 and re.fullmatch(r"#\d+", cells[1]):
            lands.update(int(n) for n in re.findall(r"#(\d+)", cells[3]))
    return lands


def test_merge_order_covers_in_progress_issues():
    """Cross-doc consistency: every issue the PROJECT.md board marks
    '(in progress)' must appear in the merge-order table's 'Lands' column —
    an in-progress card without a stacked PR (or a PR missing from the map)
    means one of the two files is stale."""
    in_progress = _in_progress_issues()
    assert in_progress, "PROJECT.md board marks no issues in progress"
    lands = _merge_order_lands_issues()
    missing = sorted(in_progress - lands)
    assert not missing, (
        f"board marks {missing} in progress but the merge-order table never "
        "names them in its 'Lands' column — either the board is stale or a "
        "stacked PR forgot to append its row"
    )


def test_merge_order_lands_issues_are_live_board_cards():
    """Reverse direction of the coverage guard: every issue number named in
    the 'Lands' column that is not itself a stacked PR in the table must be
    a live board card marked '(in progress)' — otherwise the map points at a
    closed or non-existent card. PR numbers are legitimate Lands references
    too (rows reference e.g. #50/#52 for their regime grids), so table rows
    are excluded; together with the coverage guard above this pins the two
    files to agree exactly on the live in-progress set."""
    rows = _merge_order_rows()
    assert rows, "merge-order table has no PR rows"
    prs = {pr for pr, _ in rows}
    in_progress = _in_progress_issues()
    assert in_progress, "PROJECT.md board marks no issues in progress"
    lands = _merge_order_lands_issues()
    dangling = sorted(n for n in lands - prs if n not in in_progress)
    assert not dangling, (
        f"merge-order 'Lands' column names {dangling}, which the PROJECT.md "
        "board does not mark '(in progress)' — either the reference is stale "
        "or the board row lost its status"
    )


def _merge_order_full_rows():
    """(PR number, branch, Lands cell) triples from the merge-order table."""
    rows = []
    for line in _merge_order_section().splitlines():
        cells = [c.strip() for c in line.split("|")]
        # "| #39 | `branch` | lands |" -> cells[1..3]
        if (
            len(cells) >= 4
            and re.fullmatch(r"#\d+", cells[1])
            and re.fullmatch(r"`[^`]+`", cells[2])
        ):
            rows.append((int(cells[1][1:]), cells[2][1:-1], cells[3]))
    return rows


def test_maintenance_branch_slugs_are_non_empty_and_descriptive():
    """A maintenance branch must carry a real feature slug after
    ``-prNN-row-``. Without that check, a copy-pasted branch such as
    ``research/phase4-checklist-pr74-row`` would pass the row/slug guards
    vacuously (there are no descriptive words to cross-check), while telling
    maintainers nothing about the guard the branch carries."""
    rows = _merge_order_full_rows()
    assert rows, "merge-order table has no PR rows"
    checked = 0
    for pr, branch, _lands in rows:
        marker = re.search(r"-pr(\d+)-row(?:-|$)", branch)
        if not marker:
            continue
        checked += 1
        slug = branch[marker.end() :]
        assert slug, (
            f"maintenance branch for row #{pr} stops at '-row-': add a "
            "short slug naming the guard the branch carries"
        )
        words = [w for w in re.split(r"[^a-z0-9]+", slug.lower()) if len(w) >= 4]
        descriptive = [w for w in words if w != "guard"]
        assert descriptive, (
            f"maintenance branch for row #{pr} has no descriptive slug beyond "
            f"'guard': {branch!r}"
        )
    assert checked, (
        "no research/*-prNN-row-* maintenance branches in the merge-order "
        "table — the descriptive-slug guard silently checks nothing"
    )


def test_maintenance_rows_describe_their_branch_slug():
    """Self-referential maintenance rows: a branch named
    ``research/phase4-checklist-prNN-row-<slug>`` belongs to the PR that
    appends the merge-order row for #NN, so its Lands cell must say
    "merge-order row for #NN" and mention every distinctive word of the
    branch's <slug> — a mismatch means the row was appended for the wrong
    PR or describes the wrong guard (copy-paste drift)."""
    rows = _merge_order_full_rows()
    assert rows, "merge-order table has no PR rows"
    checked = 0
    for pr, branch, lands in rows:
        marker = re.search(r"-pr(\d+)-row(?:-|$)", branch)
        if not marker:
            continue
        checked += 1
        nn = int(marker.group(1))
        assert f"merge-order row for #{nn}" in lands, (
            f"row for #{pr} (branch {branch!r}) must say 'merge-order row "
            f"for #{nn}' in its Lands cell, found {lands!r}"
        )
        slug_words = {
            w
            for w in re.split(r"[^a-z0-9]+", branch[marker.end():].lower())
            if len(w) >= 4 and w != "guard"
        }
        lands_words = set(re.split(r"[^a-z0-9]+", lands.lower()))
        missing = sorted(
            w
            for w in slug_words
            if not any(lw.startswith(w[:4]) for lw in lands_words)
        )
        assert not missing, (
            f"row for #{pr}: Lands cell {lands!r} does not mention "
            f"{missing} from its branch slug {branch[marker.end()]!r} — the "
            "row describes something other than what its branch carries"
        )
    assert checked, (
        "no research/*-prNN-row-* maintenance branches in the merge-order "
        "table — the self-referential row convention changed, so this guard "
        "silently checks nothing"
    )


def test_maintenance_rows_append_their_immediate_predecessor():
    """Chain invariant for maintenance rows: a row whose branch is
    ``research/…-prNN-row-…`` belongs to the PR that appends the merge-order
    row for #NN, and the stack advances one PR at a time, so the row's own PR
    number must be exactly NN + 1. A larger gap means a maintenance PR was
    skipped (its row never appended) or two rows were folded into one PR; a
    smaller gap (NN >= the row's PR) means the table references a PR that did
    not exist yet when the row was written. The prose-range and contiguity
    guards pin the table as a whole; this guard pins the per-row step size."""
    rows = _merge_order_full_rows()
    assert rows, "merge-order table has no PR rows"
    checked = 0
    for pr, branch, _lands in rows:
        marker = re.search(r"-pr(\d+)-row(?:-|$)", branch)
        if not marker:
            continue
        checked += 1
        nn = int(marker.group(1))
        assert pr == nn + 1, (
            f"merge-order row for #{pr} is carried by branch {branch!r}, "
            f"which names #{nn}: expected NN = {pr - 1} — each maintenance "
            "PR appends the row of its immediate predecessor"
        )
    assert checked, (
        "no research/*-prNN-row-* maintenance branches in the merge-order "
        "table — the per-row step-size guard silently checks nothing"
    )


def test_merge_order_rows_reference_only_earlier_numbers():
    """No merge-order row may reference, in its Lands cell, a PR or issue
    number greater than or equal to its own: rows are appended in merge
    order, so when a row was written the referenced card did not exist yet
    (and a self-reference would be meaningless). A forward reference means
    the row was copy-pasted from a later PR or the table was edited out of
    order. The live-card guard already checks that referenced cards exist
    on the board; this guard checks the direction of the reference."""
    rows = _merge_order_full_rows()
    assert rows, "merge-order table has no PR rows"
    for pr, _branch, lands in rows:
        forward = sorted({int(n) for n in re.findall(r"#(\d+)", lands) if int(n) >= pr})
        assert not forward, (
            f"merge-order row for #{pr} references {forward} in its Lands "
            f"cell {lands!r}, which did not exist yet when the row was "
            "appended — rows are written in merge order and cannot name "
            "later PRs (or themselves)"
        )


def test_verification_notes_are_chronological():
    """The dated verification notes at the top of the checklist are the
    audit trail of main-movement checks: each maintenance slice re-verifies
    that ``main`` has not moved (or records the movement), and notes are
    appended over time. They must therefore appear in chronological
    (non-decreasing) order — an out-of-order note means one was pasted into
    the wrong paragraph, which would mislead the maintainer about which
    stack tip was checked against which main."""
    flat = re.sub(r"\s+", " ", _text())
    dates = [
        m.group(1)
        for m in re.finditer(
            r"\b(?:re-)?verified\b[^.]*?\bon\s+(\d{4}-\d{2}-\d{2})",
            flat,
            re.IGNORECASE,
        )
    ]
    assert len(dates) >= 2, (
        "checklist lost its dated verification notes — the chronological "
        "guard silently checks nothing"
    )
    assert dates == sorted(dates), (
        f"verification notes are out of order: {dates} — notes are "
        "appended over time, so a later date must never precede an "
        "earlier one"
    )
