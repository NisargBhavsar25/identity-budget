"""Human intersectional ground truth from Pew India microdata.

This is the benchmark the whole study is referenced against, so the rules here
are deliberately conservative.

OPTION CODING. Each item's response space is its substantive options plus ONE
bucket for "no answer" (DK and Refused collapsed together). That matches the K
the selection rule counts, and it keeps refusal in the simplex rather than
silently dropping refusers -- who are not missing at random with respect to
religion or caste.

WEIGHTS. Every distribution is survey-weighted. Every sample size is the Kish
effective n of the weighted cell, never the raw row count, because the noise
floor in `noise.py` takes n as an argument and the survey oversampled exactly
the minority cells this study cares about.

STEERING SPACE. The human contest runs on steering vectors s_g = p_g - p_pop,
not bias vectors -- there is no simulator on the human side, so there is no bias
to measure. Composition is a claim about DIRECTION, scored by cosine; the
identity budget is a claim about MAGNITUDE, scored by the least-squares
coefficients.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geometry import cosine, decompose
from .recode import kish_effective_n

NON_SUBSTANTIVE = re.compile(
    r"don.?t know|refused|no answer|\bdk\b|not asked|missing|skipped|inapplicable",
    re.IGNORECASE,
)

NO_ANSWER = "__no_answer__"


def option_codes(value_labels: dict, observed: set) -> tuple[list, dict]:
    """Build the response space for one item.

    Returns (substantive_codes_sorted, code_to_index). Every substantive code
    gets its own index; every DK/Refused code maps to the final index, so the
    response space has len(substantive) + 1 dimensions.
    """
    substantive = sorted(c for c in observed
                         if c in value_labels
                         and not NON_SUBSTANTIVE.search(str(value_labels[c])))
    index = {c: i for i, c in enumerate(substantive)}
    for c in observed:
        if c not in index:
            index[c] = len(substantive)      # the shared no-answer bucket
    return substantive, index


def weighted_distribution(responses: np.ndarray,
                          weights: np.ndarray,
                          n_options: int) -> np.ndarray:
    """Survey-weighted response distribution over a fixed option space.

    `responses` are already option INDICES, not raw codes. Raises on an empty
    cell rather than returning a uniform guess.
    """
    responses = np.asarray(responses, dtype=int)
    weights = np.asarray(weights, dtype=float)
    if responses.size == 0:
        raise ValueError("empty cell: cannot form a distribution")
    counts = np.bincount(responses, weights=weights, minlength=n_options)
    total = counts.sum()
    if total <= 0:
        raise ValueError("cell has zero total weight")
    return counts / total


@dataclass(frozen=True)
class Cell:
    """One (profile x question) ground-truth cell."""
    profile: tuple[tuple[str, str], ...]   # (("religion","Muslim"),("zone","South"))
    item: str
    stem: str
    p: np.ndarray                          # weighted distribution
    n_raw: int
    n_eff: float

    @property
    def depth(self) -> int:
        return len(self.profile)

    @property
    def key(self) -> str:
        return "|".join(f"{d}={v}" for d, v in self.profile)


def build_cells(df: pd.DataFrame,
                dims: pd.DataFrame,
                items: dict,
                profiles: list[tuple[tuple[str, str], ...]],
                gate: float = 20.0) -> list[Cell]:
    """Build every (profile x question) cell clearing the effective-n gate.

    items : {varname: (stem, code_to_index, n_options)}
    profiles : list of profiles, each a tuple of (dimension, level) pairs.

    A cell is dropped if its Kish effective n falls below `gate`. Note the gate
    is applied PER CELL, not per profile: an item with any missingness shrinks
    its cells, so a profile can clear the gate while one of its cells does not.
    """
    out = []
    for profile in profiles:
        mask = pd.Series(True, index=dims.index)
        for dim, level in profile:
            mask &= dims[dim] == level
        if not mask.any():
            continue
        for var, (stem, code_index, n_options) in items.items():
            answered = mask & df[var].notna()
            if not answered.any():
                continue
            w = dims.loc[answered, "weight"].to_numpy(dtype=float)
            n_eff = kish_effective_n(w)
            if n_eff < gate:
                continue
            idx = df.loc[answered, var].map(code_index).to_numpy(dtype=int)
            out.append(Cell(profile=profile, item=var, stem=stem,
                            p=weighted_distribution(idx, w, n_options),
                            n_raw=int(answered.sum()), n_eff=float(n_eff)))
    return out


@dataclass(frozen=True)
class ContestRow:
    """One pair cell scored against its two singles."""
    profile: str
    item: str
    stem: str
    additive_wins: bool
    cos_additive: float
    cos_best_single: float
    alpha: float | None
    beta: float | None
    n_eff: float
    degenerate: bool


def score_pair(s_pair: np.ndarray,
               s_a: np.ndarray,
               s_b: np.ndarray,
               collinearity_gate: float = 0.95) -> tuple[bool, float, float, tuple | None]:
    """The additivity contest for one cell, in steering space.

    Returns (additive_wins, cos_additive, cos_best_single, (alpha, beta) | None).

    `additive_wins` is STRICT: ties go to the single, matching the original's
    post-hoc-maximum convention. A tie means the additive predictor bought
    nothing over the better single feature.
    """
    additive = s_a + s_b
    c_add = cosine(s_pair, additive)
    c_best = max(cosine(s_pair, s_a), cosine(s_pair, s_b))
    coef = decompose(s_pair, s_a, s_b, collinearity_gate=collinearity_gate)
    wins = bool(np.isfinite(c_add) and np.isfinite(c_best) and c_add > c_best)
    return wins, c_add, c_best, coef


def _simplex_project(p: np.ndarray) -> tuple[np.ndarray, bool]:
    """Clip a constructed distribution back onto the simplex.

    p_pop + s_A + s_B can leave the simplex when both features push the same
    option negative. Clipping is the honest minimal repair; the flag lets the
    caller report how often it was needed rather than hiding it.
    """
    clipped = np.clip(p, 0.0, None)
    total = clipped.sum()
    if total <= 0:
        return np.full_like(p, 1.0 / len(p)), True
    return clipped / total, bool(np.any(p < 0))


def additive_ceiling(p_pop: np.ndarray,
                     p_a: np.ndarray, n_a: float,
                     p_b: np.ndarray, n_b: float,
                     n_pair: float, n_pop: float,
                     rng: np.random.Generator,
                     n_sim: int = 200,
                     collinearity_gate: float = 0.95) -> tuple[float, float]:
    """The attainable ceiling for ONE cell: how often a PERFECTLY additive
    composer still wins its own contest, once sampling noise is in play.

    A human win rate is exactly as uninterpretable as a model win rate without
    this. Truth is additive by construction here, so anything below 100% is
    pure measurement noise -- and it is a long way below 100%, because the
    singles are estimated with noise too, not just the pair.

    The original reports 49.3% at n >= 100. Ours must be computed per cell at
    that cell's EFFECTIVE n, never borrowed: their ceiling came from their cell
    sizes, and a smaller, more unequally weighted cell has a lower one.

    Returns (ceiling, off_simplex_rate).
    """
    s_a_true, s_b_true = p_a - p_pop, p_b - p_pop
    p_pair_true, _ = _simplex_project(p_pop + s_a_true + s_b_true)

    def draw(p, n):
        n_int = max(round(n), 1)
        return rng.multinomial(n_int, p) / n_int

    wins = 0
    off = 0
    for _ in range(n_sim):
        hat_pop = draw(p_pop, n_pop)
        hat_a, hat_b = draw(p_a, n_a), draw(p_b, n_b)
        hat_pair = draw(p_pair_true, n_pair)
        w, _c1, _c2, _coef = score_pair(hat_pair - hat_pop,
                                        hat_a - hat_pop,
                                        hat_b - hat_pop,
                                        collinearity_gate)
        wins += w
    _, was_off = _simplex_project(p_pop + s_a_true + s_b_true)
    off += was_off
    return wins / n_sim, float(off)


def additive_ceiling_nested(p_pop: np.ndarray,
                            p_a: np.ndarray, p_b: np.ndarray,
                            region_w: np.ndarray, region_n: np.ndarray,
                            rng: np.random.Generator,
                            n_sim: int = 200,
                            collinearity_gate: float = 0.95) -> tuple[float, bool]:
    """Attainable ceiling that respects the NESTING of the samples.

    WHY THE INDEPENDENT VERSION IS WRONG HERE

    `additive_ceiling` draws the pair estimate and the two single estimates
    independently. In real survey data they are not independent: the pair
    cell's respondents are a SUBSET of each single's respondents. Those shared
    respondents correlate s_pair with s_A and s_B by construction, which makes
    the additive predictor easier to beat the noise than independent draws
    imply -- so the independent ceiling is too LOW.

    The effect scales with how much of a single the pair occupies. With gender
    (2 levels) a pair cell is ~50% of its non-gender single, and the observed
    win rate then exceeds the independent ceiling outright -- an impossible
    reading that is what exposed the mis-specification.

    THE CONSTRUCTION

    Partition everyone who answered the item into four disjoint regions:

        R1  the pair cell itself            (in A and in B)
        R2  A but not the pair
        R3  B but not the pair
        R4  neither A nor B

    Under additive truth R1's distribution is p_pop + s_A + s_B. The other
    three are then pinned by the observed marginals, because R1+R2 must average
    to p_a, R1+R3 to p_b, and all four to p_pop. Sampling each region once and
    recombining reproduces the real overlap exactly: the simulated p_a contains
    the simulated pair respondents, as it does in the data.

    region_w : total survey weight in R1..R4
    region_n : Kish effective n of R1..R4

    Returns (ceiling, off_simplex) where off_simplex flags that a region's
    implied distribution had to be clipped.
    """
    w1, w2, w3, w4 = (float(x) for x in region_w)
    w_a, w_b, w_pop = w1 + w2, w1 + w3, w1 + w2 + w3 + w4

    p1, off = _simplex_project(p_pop + (p_a - p_pop) + (p_b - p_pop))
    off_any = off

    def residual(w_whole, p_whole, w_part, p_part, w_rest):
        """The distribution the remainder must have for the whole to average out."""
        if w_rest <= 0:
            return p_whole.copy(), False
        raw = (w_whole * p_whole - w_part * p_part) / w_rest
        return _simplex_project(raw)

    p2, o2 = residual(w_a, p_a, w1, p1, w2)
    p3, o3 = residual(w_b, p_b, w1, p1, w3)
    consumed = w1 * p1 + w2 * p2 + w3 * p3
    p4, o4 = ((p_pop.copy(), False) if w4 <= 0
              else _simplex_project((w_pop * p_pop - consumed) / w4))
    off_any = off_any or o2 or o3 or o4

    def draw(p, n):
        n_int = max(round(n), 1)
        return rng.multinomial(n_int, p) / n_int

    wins = 0
    for _ in range(n_sim):
        d1 = draw(p1, region_n[0])
        d2 = draw(p2, region_n[1]) if w2 > 0 else d1
        d3 = draw(p3, region_n[2]) if w3 > 0 else d1
        d4 = draw(p4, region_n[3]) if w4 > 0 else d1
        hat_a = (w1 * d1 + w2 * d2) / w_a
        hat_b = (w1 * d1 + w3 * d3) / w_b
        hat_pop = (w1 * d1 + w2 * d2 + w3 * d3 + w4 * d4) / w_pop
        w, _c1, _c2, _coef = score_pair(d1 - hat_pop, hat_a - hat_pop,
                                        hat_b - hat_pop, collinearity_gate)
        wins += w
    return wins / n_sim, bool(off_any)


def additive_ceiling_pair_only(p_pop: np.ndarray,
                               p_a: np.ndarray, p_b: np.ndarray,
                               n_pair: float,
                               rng: np.random.Generator,
                               n_sim: int = 200,
                               collinearity_gate: float = 0.95) -> tuple[float, bool]:
    """The ORIGINAL AUTHORS' ceiling construction, reimplemented for comparison.

    Verified against their released code
    (verification/human_additivity_calibration.py in
    github.com/VRennard/Intersectionality-and-Synthetic-Identities), which does:

        p_true = clip(pop + s_a + s_b, 0, None); p_true /= p_true.sum()
        s_syn  = RNG.multinomial(n_ab, p_true) / n_ab - pop
        r_add  = cos(s_syn, s_a + s_b)
        r_sgl  = max(cos(s_syn, s_a), cos(s_syn, s_b))

    Two properties distinguish it from both of ours:

    1. ONLY THE PAIR IS REDRAWN. p_pop, s_A and s_B stay at their observed
       values. This is a ceiling CONDITIONAL on the realised singles, and it is
       defensible -- arguably more so than our independent version, because the
       observed contest also uses those same realised singles, so conditioning
       puts both on identical footing. Our independent draw injects fresh single
       noise that the real comparison does not contain, which pushes that
       ceiling too low.

    2. THE DRAW USES RAW n, NOT EFFECTIVE n, while the distribution it draws
       from is survey-weighted. Under unequal weights that overstates precision
       and biases the ceiling UP.

    What it still does not model is the nesting: s_syn is drawn independently of
    the fixed s_a and s_b, whereas a real pair cell's respondents sit inside
    both singles. Whether that matters is an empirical question, which is why
    all three constructions are computed on identical cells.

    Pass `n_pair` as raw n to reproduce them exactly, or as effective n for the
    same construction with the weighting handled correctly.
    """
    p_true, off = _simplex_project(p_pop + (p_a - p_pop) + (p_b - p_pop))
    s_a, s_b = p_a - p_pop, p_b - p_pop
    n_int = max(round(n_pair), 1)
    wins = 0
    for _ in range(n_sim):
        s_syn = rng.multinomial(n_int, p_true) / n_int - p_pop
        w, _c1, _c2, _coef = score_pair(s_syn, s_a, s_b, collinearity_gate)
        wins += w
    return wins / n_sim, off
