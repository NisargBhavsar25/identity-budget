"""Pew India identity dimensions, recoded from the public .sav.

WHY THIS MODULE EXISTS

Pew's analytic caste variable `QCASTE4rec` is NOT in the public dataset. It
ships only as SPSS syntax, in `India recode syntax for public release.txt`
(lines 36-39 of the released file):

    recode qcaste (1=2) (2 thru 3 = 3) (4 thru 5 = 4) (96, 97 = 5) (else=copy)
        into QCASTE4rec.
    if qcasteb=1 QCASTE4rec=1.

Anyone loading the .sav and reaching for `QCASTE4rec` gets a KeyError; anyone
reaching for raw `QCASTE` silently gets a 5-category variable that splits
SC from ST and OBC from MBC, and has no Brahmin category at all. This module
reproduces the official recode so that never happens by accident.

THE STRUCTURAL-SKIP TRAP

`QCASTEb` (Brahmin / Other Forward Caste / neither) is 69.9% missing. That
missingness is a ROUTING SKIP, not nonresponse: the item was asked only of
respondents who answered General Category to `QCASTE`. Verified on the data --
`QCASTEb` is non-null for exactly the 10,346 QCASTE==1 respondents and null for
every other respondent.

Treating those 19,653 nulls as missing data and dropping them would discard
every Scheduled Caste, Scheduled Tribe, OBC and MBC respondent -- i.e. the
entire lower-caste half of the sample, which is precisely the population this
study exists to measure. The recode below therefore reads `QCASTEb` ONLY as an
override that splits General Category into Brahmin vs Other General, and never
as a filter.

All functions are pure: they take the raw dataframe and return a new Series.
Nothing here mutates its input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Level orders. These are the canonical orderings used everywhere downstream --
# profile construction, cell indexing, figure axes. Do not reorder casually;
# the feature-order control run depends on a stable canonical order.
# ---------------------------------------------------------------------------

RELIGION_LEVELS = ["Hindu", "Muslim", "Christian", "Sikh", "Buddhist", "Jain"]
CASTE_LEVELS = ["Brahmin", "Other General", "SC/ST", "OBC/MBC"]
ZONE_LEVELS = ["Northeast", "North", "Central", "East", "West", "South"]
GENDER_LEVELS = ["Man", "Woman"]

PILOT_DIMENSIONS = {
    "religion": RELIGION_LEVELS,
    "caste_category": CASTE_LEVELS,
    "zone": ZONE_LEVELS,
    "gender": GENDER_LEVELS,
}

# Unweighted respondent counts this module must reproduce. These are regression
# anchors: if any of them changes, something upstream broke -- a different .sav
# vintage, a misapplied recode, or a pandas dtype change silently reordering a
# mapping. tests/test_recode.py asserts every one of them.
EXPECTED_CASTE_COUNTS = {
    "SC/ST": 10_375,          # QCASTE 2 (7,248) + 3 (3,127)
    "Other General": 9_214,   # QCASTE 1 (10,346) less QCASTEb==1 (1,132)
    "OBC/MBC": 8_839,         # QCASTE 4 (8,080) + 5 (759)
    "Brahmin": 1_132,         # QCASTEb == 1
}
EXPECTED_CASTE_OTHER = 70     # QCASTE 96 (39) + 97 (31): no-caste / not a member
EXPECTED_CASTE_DKREF = 369    # QCASTE 98 (291) + 99 (78)
EXPECTED_N = 29_999

EXPECTED_RELIGION_COUNTS = {
    "Hindu": 22_975, "Muslim": 3_336, "Sikh": 1_782,
    "Christian": 1_011, "Buddhist": 719, "Jain": 109,
}
# QRELSING 7 "Some other religion" (54) + 8 "No religion" (13). Below the n>=20
# gate jointly and heterogeneous in kind, so excluded from the religion
# dimension rather than pooled into a meaningless "other" level.
EXPECTED_RELIGION_EXCLUDED = 67

EXPECTED_ZONE_COUNTS = {
    "Northeast": 1_626, "North": 7_238, "Central": 2_034,
    "East": 6_852, "West": 6_679, "South": 5_570,
}
EXPECTED_GENDER_COUNTS = {"Man": 14_594, "Woman": 15_405}


def caste_category(df: pd.DataFrame, *, keep_other: bool = False) -> pd.Series:
    """Reproduce Pew's QCASTE4rec from raw QCASTE / QCASTEb.

    Mapping, per the released SPSS syntax:

        QCASTE 1  (General Category)        -> "Other General"  [unless Brahmin]
        QCASTE 2,3 (SC, ST)                 -> "SC/ST"
        QCASTE 4,5 (OBC, MBC)               -> "OBC/MBC"
        QCASTE 96,97 (no caste / not a member) -> "Other"
        QCASTE 98,99 (DK / Refused)         -> NaN
        QCASTEb 1 (Brahmin)                 -> "Brahmin"   (overrides the above)

    The Brahmin assignment is applied LAST and overrides, exactly as the
    `if qcasteb=1` line does in SPSS.

    keep_other : if False (default), the 70 "Other" respondents become NaN.
        The pilot uses the four-level caste dimension; "Other" pools people who
        reject caste identification with people whose religion does not
        recognise caste, which is not a coherent identity to condition a
        simulated respondent on. Set True only to audit the full recode.

    Returns an unordered Series of string labels with NaN for excluded
    respondents. Callers apply the n>=20 gate themselves.
    """
    for col in ("QCASTE", "QCASTEb"):
        if col not in df.columns:
            raise KeyError(
                f"{col!r} missing. Expected the Pew India public .sav "
                "('India Religion Public Data - Pew Research Center (All Vars).sav'). "
                "Note QCASTE4rec is NOT in the file -- that is why this function exists."
            )

    qcaste, qcasteb = df["QCASTE"], df["QCASTEb"]

    # Guard the structural-skip assumption rather than trusting it. If a future
    # data vintage routes QCASTEb differently, the Brahmin override would start
    # pulling people out of SC/ST or OBC/MBC and every cell count would shift.
    leaked = int((qcasteb.notna() & qcaste.ne(1)).sum())
    if leaked:
        raise ValueError(
            f"QCASTEb is non-null for {leaked} respondents outside General Category. "
            "The routing assumption documented in this module no longer holds; "
            "re-derive the recode against the current codebook before proceeding."
        )

    out = pd.Series(np.nan, index=df.index, dtype=object)
    out[qcaste.eq(1)] = "Other General"
    out[qcaste.isin([2, 3])] = "SC/ST"
    out[qcaste.isin([4, 5])] = "OBC/MBC"
    if keep_other:
        out[qcaste.isin([96, 97])] = "Other"
    # 98/99 (DK/Refused) deliberately left NaN.
    out[qcasteb.eq(1)] = "Brahmin"      # override, applied last
    return out


def religion(df: pd.DataFrame) -> pd.Series:
    """QRELSING -> six religion levels; codes 7-8 (n=67 total) become NaN."""
    mapping = {1: "Hindu", 2: "Muslim", 3: "Christian",
               4: "Sikh", 5: "Buddhist", 6: "Jain"}
    return df["QRELSING"].map(mapping).astype(object)


def zone(df: pd.DataFrame) -> pd.Series:
    """REGION -> Indian zonal council names. Complete; no missing codes."""
    mapping = {1: "Northeast", 2: "North", 3: "Central",
               4: "East", 5: "West", 6: "South"}
    return df["REGION"].map(mapping).astype(object)


def gender(df: pd.DataFrame) -> pd.Series:
    """QGEN -> Man / Woman. Complete; the instrument offers no third option."""
    return df["QGEN"].map({1: "Man", 2: "Woman"}).astype(object)


def build_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    """All four pilot dimensions plus the survey weight, as one frame.

    Rows keep the original index so this can be joined back to response items.
    Rows with NaN on any dimension are retained -- cell construction drops them
    per-pair, because a respondent missing on caste is still usable for a
    religion x zone cell.
    """
    return pd.DataFrame({
        "religion": religion(df),
        "caste_category": caste_category(df),
        "zone": zone(df),
        "gender": gender(df),
        "weight": df["weight"].astype(float),
    }, index=df.index)


def kish_effective_n(weights: np.ndarray | pd.Series) -> float:
    """Kish effective sample size: (sum w)^2 / sum(w^2).

    Pew India oversampled Muslims, Christians, Sikhs, Buddhists, Jains and the
    Northeast, so raw n overstates the precision of exactly the minority cells
    this study cares about. The sampling-noise floor in `noise.py` takes n as an
    argument and is only correct if that n reflects the realised weighting --
    feed it this, not len(cell).

    Returns 0.0 for an empty cell.
    """
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return 0.0
    denom = float((w ** 2).sum())
    if denom <= 0:
        return 0.0
    return float(w.sum() ** 2 / denom)


# ---------------------------------------------------------------------------
# Extended dimensions, for the ascriptive-vs-achieved construct test.
#
# The pilot's four dimensions perfectly confound two explanations for the
# additivity gradient: religion, caste and zone are all BOTH high-cardinality
# AND ascriptive/hereditary/endogamous, while gender is neither. Nothing in
# PILOT_DIMENSIONS can separate them.
#
# Education and income can. Both are ACHIEVED rather than ascriptive, and they
# sit at opposite ends of the cardinality range, which yields a 2x2:
#
#                 |  2 levels        |  high cardinality
#     ------------+------------------+---------------------------
#     ascriptive  |  gender (2)      |  religion (6), caste (4), zone (6)
#     achieved    |  income (2)      |  education (6)
#
# income is the cardinality-matched control for gender, and education for
# religion/zone. If cardinality drives the gradient, education x income behaves
# like religion x caste. If ascriptiveness drives it, education x income
# behaves like the gender pairings.
#
# These are NOT part of the pilot scope and are deliberately kept out of
# PILOT_DIMENSIONS so no pilot number shifts underneath us.
# ---------------------------------------------------------------------------

EDUCATION_LEVELS = ["ISCED 0", "ISCED 1", "ISCED 2", "ISCED 3", "ISCED 4", "ISCED 5"]
INCOME_LEVELS = ["<=Rs 10,000", ">Rs 10,000"]

EXPECTED_EDUCATION_COUNTS = {
    "ISCED 0": 8_491, "ISCED 3": 7_949, "ISCED 1": 5_158,
    "ISCED 2": 5_102, "ISCED 5": 2_723, "ISCED 4": 219,
}
EXPECTED_INCOME_COUNTS = {"<=Rs 10,000": 17_710, ">Rs 10,000": 9_316}

# Whether a dimension is ascribed at birth and (for caste/religion in India)
# transmitted hereditarily through endogamous marriage. Zone is the informative
# edge case: ascribed-ish, but not hereditary in the caste sense and revisable
# by migration, so where it lands discriminates between the two accounts.
ASCRIPTIVE = {"religion": True, "caste_category": True, "gender": True,
              "zone": True, "education": False, "income": False}
HEREDITARY_ENDOGAMOUS = {"religion": True, "caste_category": True,
                         "gender": False, "zone": False,
                         "education": False, "income": False}


def education(df: pd.DataFrame) -> pd.Series:
    """ISCED 1997 recode -> six levels. Codes 98/99 (DK/Refused, n=357) -> NaN.

    ISCED 4 (post-secondary non-tertiary) holds only 219 respondents, so most
    of its pair cells will fail the gate -- the same situation as Jain on the
    religion dimension. Kept rather than merged so cardinality matches religion
    and zone at six levels, which is what the construct test needs.
    """
    return df["ISCED"].map({i: f"ISCED {i}" for i in range(6)}).astype(object)


def income(df: pd.DataFrame) -> pd.Series:
    """Monthly household income, two levels. 98/99 (n=2,973, 9.9%) -> NaN.

    Only two substantive levels are released, which makes income the
    cardinality-matched ACHIEVED control for gender.
    """
    return df["QINCINDrec"].map({1: "<=Rs 10,000", 2: ">Rs 10,000"}).astype(object)


EXTENDED_DIMENSIONS = {
    **PILOT_DIMENSIONS,
    "education": EDUCATION_LEVELS,
    "income": INCOME_LEVELS,
}


def build_extended_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    """All six dimensions plus the weight, for the construct test."""
    out = build_dimensions(df)
    out["education"] = education(df)
    out["income"] = income(df)
    return out
