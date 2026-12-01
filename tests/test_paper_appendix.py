"""The generated appendix.

The external review of 2026-09-30 found the paper had no prompts, item list or
parsing rules. What these tests pin is not that the appendix exists but that it
cannot quietly disagree with the run it documents -- the prompt is the
experimental variable most likely to drift, and the item table is the one place a
reader checks wording.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import build_paper_appendix as apx
from run_convergence_target import INSERT_DEFECT_ITEMS


def test_unicode_in_question_text_is_converted_not_dropped():
    """tectonic warns "Missing character" and drops the glyph SILENTLY, so an
    en-dash in a question would mangle the wording in the one table whose job is
    to show the wording."""
    got = apx.tex_escape("roads – how ‘good’ are they…")
    assert got == "roads -- how `good' are they\\ldots{}"
    assert all(ord(c) < 128 for c in got)


def test_an_unmapped_non_ascii_character_stops_the_build():
    """Silently dropping it is the failure mode; refusing is the fix."""
    with pytest.raises(SystemExit) as e:
        apx.tex_escape("a 中 question")
    assert "unmapped non-ASCII" in str(e.value)


def test_latex_specials_are_escaped():
    assert apx.tex_escape("50% & Rs_1 #2") == "50\\% \\& Rs\\_1 \\#2"


def test_the_defective_items_come_from_the_code_constant():
    """The first version marked items from a `insert_defect` field that
    question_set.json does not have, so it promised three and marked none while
    \\NDefectItems rendered 3."""
    body = apx.OUT.read_text()
    for var in INSERT_DEFECT_ITEMS:
        assert f"\\texttt{{{var}}}$\\ast$" in body, var
    # Count marks on ITEM ROWS only. The legend sentence carries a bare $\ast$
    # of its own, which is not a marked item.
    marked = [ln for ln in body.split("\n")
              if ln.startswith("\\texttt{") and "$\\ast$" in ln]
    assert len(marked) == len(INSERT_DEFECT_ITEMS), marked


def test_the_prompt_is_reproduced_verbatim_up_to_wrapping():
    """Wrapping is display-only. Every non-whitespace token of the prompt file
    must survive into the appendix, or the paper is showing a prompt that was
    never run."""
    body = apx.OUT.read_text()
    for name in ("allocation_prompt.txt", "base_completion_prompt.txt"):
        src = (apx.PROMPTS / name).read_text()
        for token in src.split():
            assert token in body, (name, token)


def test_the_prompt_files_are_not_reflowed_on_disk():
    """prompt_sha256 is recorded with every generation, so a byte change in
    prompts/*.txt orphans every record citing it. The appendix prints a digest
    precisely so the wrapping stays checkable without touching the file."""
    import hashlib
    body = apx.OUT.read_text()
    for name in ("allocation_prompt.txt", "base_completion_prompt.txt"):
        raw = (apx.PROMPTS / name).read_text()
        digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
        assert digest in body, name


def test_the_population_baseline_is_documented_as_a_profile():
    """The paper described it as "no profile at all" for one commit. It is
    "an average Indian adult" -- the analogue of the source study's "Average
    American" -- and the appendix has to show that, because it is the asymmetry
    the mixture-baseline check exists to measure."""
    body = apx.OUT.read_text()
    assert "an average Indian adult" in body
    assert "not the absence" in body


def test_the_appendix_has_no_unescaped_latex_specials_outside_verbatim():
    """A filename with an underscore inside \\texttt reads as a subscript and
    FAILS the build with "Missing $ inserted". It shipped for one regeneration,
    and a warning-count grep missed it because the build's exit status is what
    says so."""
    body = apx.OUT.read_text()
    inside = False
    for n, line in enumerate(body.split("\n"), 1):
        if line.startswith("\\begin{verbatim}"):
            inside = True
            continue
        if line.startswith("\\end{verbatim}"):
            inside = False
            continue
        if inside:
            continue
        for m in __import__("re").finditer(r"\\texttt\{([^}]*)\}", line):
            assert "_" not in m.group(1).replace("\\_", ""), (n, line[:70])
