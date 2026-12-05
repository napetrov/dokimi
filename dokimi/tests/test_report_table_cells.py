# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A table cell holding a pipe or a line break stays one cell: the row keeps its column count."""

from __future__ import annotations

import re

from dokimi.report.generator import ReportGenerator

_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


def _unescaped_pipes(text: str) -> int:
    """The pipes that split a row: one with an even number of backslashes right before it."""
    return sum(len(m) % 2 == 1 for m in re.findall(r"\\*\|", text))


def _tables(md: str) -> list[list[str]]:
    """Each Markdown table as its lines: a header row, its separator row, then the body rows."""
    tables: list[list[str]] = []
    lines = md.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.startswith("|") and lines[i + 1].startswith("|---"):
            table = [line, lines[i + 1]]
            for body in lines[i + 2:]:
                if not body.startswith("|"):
                    break
                table.append(body)
            tables.append(table)
    return tables


def _report(question_text: str, topic: str) -> str:
    evals = [
        {"question_id": f"q{n}", "question_text": question_text if n == 1 else f"plain {n}", "delta": 20 - n,
         "with_docs": {"aggregate": 80 - n}, "without_docs": {"aggregate": 60}}
        for n in (1, 2)
    ]
    questions = [
        {"id": "q1", "topics": [topic], "personas": ["expert"]},
        {"id": "q2", "topics": ["plain"], "personas": ["expert"]},
    ]
    return ReportGenerator().generate_report({"evaluations": evals}, {"questions": questions})


def test_question_text_and_topic_with_pipe_and_newline_keep_every_row_whole():
    md = _report("How is a|b split\nacross lines?", "ranges|x")

    tables = _tables(md)
    assert tables, "the report has tables"
    for table in tables:
        width = len(_UNESCAPED_PIPE.findall(table[0]))
        for row in table[1:]:
            assert len(_UNESCAPED_PIPE.findall(row)) == width, row

    assert r"How is a\|b split across lines?" in md
    assert r"ranges\|x" in md


def test_question_id_with_pipe_is_escaped():
    evals = [
        {"question_id": qid, "question_text": f"plain {qid}", "delta": 20 - n,
         "with_docs": {"aggregate": 80 - n}, "without_docs": {"aggregate": 60}}
        for n, qid in enumerate(["q|1", "q2"])
    ]
    questions = [{"id": "q|1"}, {"id": "q2"}]
    md = ReportGenerator().generate_report({"evaluations": evals}, {"questions": questions})

    assert r"| q\|1 |" in md
    for table in _tables(md):
        width = len(_UNESCAPED_PIPE.findall(table[0]))
        assert all(len(_UNESCAPED_PIPE.findall(row)) == width for row in table[1:])


def test_failure_rows_escape_the_label_and_evidence():
    """The Failure Analysis rows (description, diagnosis label, evidence) keep a pipe inside its cell."""
    from dokimi.report.generator import _md_failures

    failure_summary = {
        "counts": {},
        "total": 1,
        "failures": [{
            "question_id": "q|1",
            "delta": -2,
            "diagnosis": {"label": "a|b", "evidence": {"note": "x|y"}},
        }],
    }
    rows = [line for line in _md_failures(failure_summary) if line.startswith("| q")]
    assert rows == [r"| q\|1 | **-2.0** | a\|b | note=x\|y |"], rows


def test_cell_keeps_a_backslash_before_a_pipe_and_the_pipe_escaped():
    """A backslash right before a pipe is doubled, so the pipe stays escaped and the backslash prints."""
    from dokimi.report import fmt

    cell = fmt.cell("a\\|b")
    assert cell == "a\\\\\\|b"
    assert _unescaped_pipes(f"| {cell} | z |") == 3  # two cells: the leading, middle and trailing pipes only


def test_carriage_return_is_a_space_in_every_table_cell_helper():
    from dokimi.report import fmt
    from dokimi.report.arms_report import _md_cell as arms_md_cell
    from dokimi.report.matrix_rollup_report import _md_cell as rollup_md_cell
    from dokimi.report.task_runs_report import _md_cell as task_md_cell

    for helper in (fmt.cell, arms_md_cell, task_md_cell, rollup_md_cell):
        assert helper("a\rb") == "a b", helper.__module__


def test_code_span_keeps_a_backtick_inside_and_escapes_a_pipe():
    from dokimi.report import fmt

    assert fmt.code("arm") == "`arm`"
    assert fmt.code("a`b") == "``a`b``"
    assert fmt.code("`x`") == "`` `x` ``"
    assert fmt.code("a|b") == "`a\\|b`"
    assert fmt.code("a``b") == "```a``b```"
