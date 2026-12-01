"""The perfect-model reference of run_shift_accuracy_means, on known cells."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from run_shift_accuracy_means import cell_rows  # noqa: E402

ZERO = np.zeros(4)


def _cell(p0, pa, pb, pab):
    return [(np.asarray(p, float), ZERO) for p in (p0, pa, pb, pab)]


def test_a_model_equal_to_the_survey_scores_exactly_the_reference():
    p0, pa, pb = [.25, .25, .25, .25], [.4, .2, .2, .2], [.2, .4, .2, .2]
    pab = [.35, .35, .15, .15]
    mm = _cell(p0, pa, pb, pab)
    hh = mm[1:]
    _c1, c2, _c3, ref, ref_s = cell_rows(mm, hh)
    assert np.isclose(c2, ref) and np.isclose(c2, ref_s)
    assert ref < 0


def test_a_model_that_answers_with_one_single_scores_zero_on_ii():
    p0, pa, pb = [.25, .25, .25, .25], [.4, .2, .2, .2], [.2, .4, .2, .2]
    survey_ab = [.35, .35, .15, .15]
    mm = _cell(p0, pa, pb, pa)
    hh = _cell(p0, pa, pb, survey_ab)[1:]
    _c1, c2, _c3, ref, _ref_s = cell_rows(mm, hh)
    assert np.isclose(c2, 0.0)
    assert ref < 0
