"""Pew American Trends Panel cells, built the way the source study builds them.

WHY THIS MODULE EXISTS

The paper's US comparison figure -- how much of the additive ceiling real ATP
subgroups attain -- was a personal communication from the source study's
author. To compute it ourselves on public data the pair cells we score have to
be HIS cells: his dimensions and levels, his option spaces, his gates, his
weights. This module reproduces that construction from his released code,

    github.com/VRennard/Intersectionality-and-Synthetic-Identities
    commit fdca6cb9a14ca197e2f395e256b0ffcebfe28473
    advanced_bias_analysis/utils.py            (dimensions, levels, weights)
    verification/human_additivity_calibration.py  (the human contest)
    run_all_waves_simulation.py::_build_wave_json (option spaces)

so that the only thing that differs between his figure and ours is the
ceiling construction, which the registration fixes as this repository's
nested Kish-n ceiling (`groundtruth.additive_ceiling_nested`).

THE DATA

The OpinionQA release (Santurkar et al. 2023) distributes each wave as

    human_resp/American_Trends_Panel_W{wave}/responses.csv   one row per QKEY
    human_resp/American_Trends_Panel_W{wave}/info.csv        items + options
    human_resp/American_Trends_Panel_W{wave}/metadata.csv    demographics

which is the layout his `human_resp/README.md` asks for. Respondent-level
rows live under `data/raw/` and never reach git.

HIS CONSTRUCTION, LINE BY LINE

* Dimensions: seven, each a labelled column of responses.csv. Levels are the
  `DIM_VALUES` lists; `IGNORE_VALUES` are dropped (Refused everywhere, the
  small religions, "Other" party).
* Option space of an item: every label in info.csv's `option_mapping`, in
  code order with Refused (code 99) last. Refused is a real option; a
  respondent with no value, or a value outside the mapping, is not a
  respondent on that item.
* Population distribution: all respondents on the item, weighted, raw n >= 20.
* Single cell (level x item): respondents at that level who answered the
  item, weighted, raw n >= 100. The level itself must hold >= 100 respondents
  in the wave.
* Pair cell (level_A x level_B x item), A and B on different dimensions: the
  intersection must hold >= 100 respondents in the wave and >= 100 on the
  item. Both singles must exist for the item. Scored at raw n >= 100 and
  again at raw n >= 200.
* Weights: `WEIGHT_W{wave}`, the wave's own full-sample weight. Distributions
  are weighted; every gate counts RAW respondents (his `dist_n`), which he
  confirmed is deliberate (PILOT.md, "External confirmation").
* Waves: the fifteen in his README. His human contest excludes W49
  (`EXCL = {"49"}` in the script), because that wave's MODEL outputs carried
  un-retried batch failures; the human side inherits the 14-wave basis so
  that every figure in his paper pools the same waves. The caller chooses.

WHAT IS ADDED FOR OUR CEILING

The nested ceiling needs the four regions of everyone who answered the item
-- pair, A-only, B-only, neither -- with their total weight and Kish
effective n. Those are computed here from the same masks that define the
cells, so the ceiling is built on exactly the respondents the contest saw.
"""

from __future__ import annotations

import ast
import itertools
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .attainment import contest_wins
from .generation import Profile
from .groundtruth import weighted_distribution
from .recode import kish_effective_n

SOURCE_REPOSITORY = "https://github.com/VRennard/Intersectionality-and-Synthetic-Identities"
SOURCE_COMMIT = "fdca6cb9a14ca197e2f395e256b0ffcebfe28473"

# The fifteen waves his human_resp/README.md names, and the one his human
# contest script leaves out.
WAVES = ("26", "27", "29", "32", "34", "36", "41", "42", "43", "45",
         "49", "50", "54", "82", "92")
HUMAN_CONTEST_EXCLUDED = frozenset({"49"})

# Verbatim from advanced_bias_analysis/utils.py at SOURCE_COMMIT.
DIM_TO_COL = {
    "Age": "AGE",
    "Gender": "SEX",
    "Race": "RACE",
    "Income": "INCOME",
    "Political Party": "POLPARTY",
    "Religion": "RELIG",
    "Education": "EDUCATION",
}
DIM_VALUES = {
    "Age": ["18-29", "30-49", "50-64", "65+"],
    "Gender": ["Male", "Female"],
    "Race": ["White", "Black", "Hispanic", "Asian", "Mixed Race", "Other"],
    "Income": ["Less than $30,000", "$30,000-$50,000", "$50,000-$75,000",
               "$75,000-$100,000", "$100,000 or more"],
    "Political Party": ["Democrat", "Republican", "Independent"],
    "Religion": ["Roman Catholic", "Atheist", "Jewish", "Muslim", "Protestant"],
    "Education": ["Less than high school", "High school graduate",
                  "Some college, no degree", "Associate's degree",
                  "College graduate/some postgrad", "Postgraduate"],
}
IGNORE_VALUES = {
    "Age": {"Refused"},
    "Gender": {"Refused"},
    "Race": {"Refused"},
    "Income": {"Refused"},
    "Political Party": {"Other", "Refused"},
    "Religion": {"Nothing in particular", "Agnostic", "Other",
                 "Mormon", "Christian", "Buddhist", "Unitarian", "Hindu",
                 "Orthodox", "Refused"},
    "Education": set(),
}

# His gates. MIN_POP is utils.MIN_HUMAN_N; the other two are the literals in
# human_additivity_calibration.py.
MIN_POP_N = 20
MIN_LEVEL_N = 100     # respondents at a level, or in a pair, in the wave
MIN_CELL_N = 100      # respondents on the item within the cell
REFUSED_CODE = 99.0


@dataclass(frozen=True)
class Wave:
    """One wave: respondents, the weight column, and each item's option space."""
    wave: str
    df: pd.DataFrame
    weight_col: str
    options: dict[str, list[str]]      # item -> ordered option labels


def wave_dir(root: pathlib.Path, wave: str) -> pathlib.Path:
    return pathlib.Path(root) / f"American_Trends_Panel_W{wave}"


def item_options(info: pd.DataFrame, columns) -> dict[str, list[str]]:
    """Option space per item, as `_build_wave_json` orders it: codes ascending
    with Refused (99) last. Items absent from responses.csv are skipped."""
    out = {}
    for _, row in info.iterrows():
        key = str(row["key"])
        if key not in columns:
            continue
        mapping = ast.literal_eval(row["option_mapping"])
        ordered = sorted(k for k in mapping if k != REFUSED_CODE)
        if REFUSED_CODE in mapping:
            ordered.append(REFUSED_CODE)
        out[key] = [mapping[k] for k in ordered]
    return out


def weight_column(df: pd.DataFrame, wave: str) -> str:
    """`WEIGHT_W{wave}` exactly, else the first column starting WEIGHT -- the
    lookup order of his `_weight_col`."""
    for c in df.columns:
        if c.upper() == f"WEIGHT_W{wave}":
            return c
    for c in df.columns:
        if c.upper().startswith("WEIGHT"):
            return c
    raise ValueError(f"no weight column for W{wave}")


def load_wave(root: pathlib.Path, wave: str) -> Wave:
    d = wave_dir(root, wave)
    df = pd.read_csv(d / "responses.csv", low_memory=False)
    info = pd.read_csv(d / "info.csv")
    return Wave(wave=wave, df=df, weight_col=weight_column(df, wave),
                options=item_options(info, set(df.columns)))


def level_masks(df: pd.DataFrame, min_n: int = MIN_LEVEL_N) -> dict[tuple[str, str], np.ndarray]:
    """(dimension, level) -> boolean mask, for levels holding >= min_n rows."""
    masks = {}
    for dim, col in DIM_TO_COL.items():
        if col not in df.columns:
            continue
        for val in DIM_VALUES[dim]:
            if val in IGNORE_VALUES.get(dim, set()):
                continue
            m = (df[col] == val).to_numpy()
            if m.sum() >= min_n:
                masks[(dim, val)] = m
    return masks


def _item_codes(series: pd.Series, options: list[str]) -> np.ndarray:
    """Option index per respondent, -1 where the value is not in the space."""
    index = {o: i for i, o in enumerate(options)}
    return series.map(lambda v: index.get(v, -1)).fillna(-1).to_numpy(dtype=int)


def build_pair_rows(wv: Wave, *, min_cell_n: int = MIN_CELL_N,
                    collinearity_gate: float = 0.95) -> list[dict]:
    """Every scored pair cell of one wave, in the row format
    `attainment.attainment_at_gate` consumes, plus provenance fields.

    A row carries: wave, item, pairing (the two dimensions), profile, n_raw,
    n_eff, kish_ratio, wins, p_pop, p_a, p_b, p_pair, region_w, region_n, and
    two cluster labels (`cluster_wave`, `cluster_item`). The caller applies
    the raw-n gate on `n_raw`, so one build serves both of his gates.
    """
    df = wv.df
    w_all = df[wv.weight_col].to_numpy(dtype=float)
    masks = level_masks(df)
    keys = sorted(masks)
    rows = []
    for item, options in wv.options.items():
        codes = _item_codes(df[item], options)
        answered = codes >= 0
        # His dist_n: n counts respondents whose value is in the option
        # space; weights enter the distribution only where finite.
        usable = answered & np.isfinite(w_all)
        if answered.sum() < MIN_POP_N:
            continue
        n_opt = len(options)
        p_pop = weighted_distribution(codes[usable], w_all[usable], n_opt)

        singles = {}
        for k, m in masks.items():
            sel = m & answered
            if sel.sum() < min_cell_n:
                continue
            u = m & usable
            singles[k] = weighted_distribution(codes[u], w_all[u], n_opt)

        for a, b in itertools.combinations(keys, 2):
            if a[0] == b[0] or a not in singles or b not in singles:
                continue
            in_a, in_b = masks[a], masks[b]
            pair_mask = in_a & in_b
            if pair_mask.sum() < MIN_LEVEL_N:
                continue
            sel = pair_mask & answered
            n_raw = int(sel.sum())
            if n_raw < min_cell_n:
                continue
            u = pair_mask & usable
            p_pair = weighted_distribution(codes[u], w_all[u], n_opt)
            regions = [u, in_a & ~in_b & usable, in_b & ~in_a & usable,
                       ~in_a & ~in_b & usable]
            region_w = np.array([w_all[r].sum() for r in regions])
            region_n = np.array([kish_effective_n(w_all[r]) for r in regions])
            # Raw counts per region, for the construction cross-checks that
            # draw at raw n (his "published" and "nested only" rows).
            region_n_raw = np.array([int(r.sum()) for r in regions])
            n_eff = float(region_n[0])
            rows.append({
                "wave": wv.wave, "item": item,
                "pairing": f"{a[0]}|{b[0]}",
                "profile": f"{a[0]}={a[1]}|{b[0]}={b[1]}",
                "n_raw": n_raw, "n_eff": n_eff,
                "kish_ratio": n_eff / n_raw,
                "wins": contest_wins(p_pop, singles[a], singles[b], p_pair,
                                     collinearity_gate),
                "p_pop": p_pop, "p_a": singles[a], "p_b": singles[b],
                "p_pair": p_pair,
                "region_w": region_w, "region_n": region_n,
                "region_n_raw": region_n_raw,
                "cluster_wave": f"W{wv.wave}",
                "cluster_item": f"W{wv.wave}:{item}",
            })
    return rows


def generation_items(info: pd.DataFrame, columns) -> list[dict]:
    """His item list for one wave, in the shape run_generation consumes: every
    info.csv key present in responses.csv, question text verbatim, options as
    `item_options` orders them (`_build_wave_json`, run_all_waves_simulation.py
    :91-134). An ATP item has no stem family, so its stem is its key."""
    questions = dict(zip(info["key"].astype(str), info["question"].astype(str)))
    return [{"var": key, "stem": key, "question": questions[key],
             "options": opts, "k": len(opts)}
            for key, opts in item_options(info, columns).items()]


def generation_profiles(df: pd.DataFrame) -> list[Profile]:
    """The profiles his scored set needs: the population baseline, every level
    holding >= MIN_LEVEL_N respondents, and every cross-dimension pair of those
    holding >= MIN_LEVEL_N together. Features follow his FEATURES order
    (= DIM_TO_COL), which is the order his prompts list them in
    (`build_profiles`, run_all_waves_simulation.py:203-212). The item-level
    gates are applied when scoring, as in `build_pair_rows`."""
    masks = level_masks(df)
    singles = [(d, v) for d in DIM_TO_COL for v in DIM_VALUES[d] if (d, v) in masks]
    pairs = [(a, b) for a, b in itertools.combinations(singles, 2)
             if a[0] != b[0] and (masks[a] & masks[b]).sum() >= MIN_LEVEL_N]
    return ([Profile(())] + [Profile((s,)) for s in singles]
            + [Profile(p) for p in pairs])
