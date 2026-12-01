#!/usr/bin/env python
"""Inventory every Pew India item and apply the pre-registered question rule.

Run:  python scripts/build_item_inventory.py

Writes:
    data/processed/item_inventory.csv   every labelled variable, with K and
                                        response rates (aggregate metadata only,
                                        no respondent records -- safe to commit)
    results/pilot/question_set.json      the selected items, the rule that
                                        selected them, and the stem list

WHY THE RULE HAS A STEM CONSTRAINT

The original rule was "first 30 items in questionnaire order". Applied to this
instrument it returns 30 items spanning only 12 distinct question stems: the
Q11y battery alone contributes 10 items and Q6 contributes 5.

That matters because inference.py clusters the bootstrap on questions. Treating
30 battery items as 30 independent clusters when they are 12 would overstate
independence by ~2.5x and produce CIs that are too narrow -- silently, and in
the direction that manufactures findings. Rennard & Xypolopoulos clustered on
15 waves and still felt the need for a wild-cluster bootstrap and
leave-one-wave-out; 12 is worse than the count they were already nervous about,
and this design has no wave-level replication to fall back on.

THE CAP IS 1, NOT 2

An intermediate revision used a cap of 2, on the expectation that it would
yield ~25-30 stems. It does not: a cap is an upper bound, and the floor for a
30-item set at cap=2 is 15 stems. Measured outcome was 20 -- 19 once QW21 and
QM21 are recognised as one battery -- which is worse than the 15 waves the
original was already running wild-cluster bootstraps to defend.

cap=1 gives 30 items from 30 distinct stems out of a 72-stem pool: clusters
equal items, and no merge ambiguity. The cost is every within-stem contrast
(Q17a/Q17b, "others free to practice" vs "you free to practice"). That is a
descriptive loss only: the contest compares a model's pair bias to its own
single-feature biases ON THE SAME ITEM and never compares across items, so no
estimand depends on having two items from one stem.

MAX_PER_STEM is kept as a constant so the cap=2 configuration can be re-run for
an appendix sensitivity table.

WHY THE ALIAS MAP EXISTS EVEN AT CAP=1

Raising the cap is not the only way to get a dishonest cluster count. Two stem
IDs that are really one question inflate the count without any cap change, and
this instrument has several. QW21a and QM21a BOTH land in the cap=1 top 30, so
the naive count reads 30 stems where the honest answer is 29. The cap does not
fix that; the alias map does.

The merges fall into three kinds, verified against CODEBOOK_India.pdf:

  CONDITIONAL FOLLOW-UP CHAINS -- a root item asked of all, with follow-ups
  routed on its answer. Unambiguously one question.
      Q43a "Do you believe in God?" (ASK ALL)
        -> Q43b "How certain are you?"      (ASK IF Q43a=1)
        -> Q43c "Do you believe that ...?"  (ASK IF Q43a=1)
      Q54a prayer frequency -> Q54b (ASK IF MUSLIM AND Q54a=1)
      Q55a "Are you a vegetarian?" -> Q55b (IF YES) / Q55c,d (IF NO)
      Q73a head covering (ASK IF FEMALE) -> Q73abrec (IF FEMALE AND MUSLIM)

  ONE STEM WITH [INSERT] ITEMS -- the varname carries no digits, so the parser
  falls back to the varname and splits one battery into three stems.
      QPOV "...did not have enough money [INSERT]?" a. food b. medical c. rent

  PARALLEL ITEMS, MERGED ON MEASURED COUPLING -- the judgement call.
      QW21 "stop WOMEN in your community marrying into another [caste/religion]"
      QM21 "stop MEN in your community marrying into another [caste/religion]"
  These are NOT a routed battery: the codebook marks both ASK ALL, so every
  respondent answered both. They are merged because their responses are as
  tightly coupled as two items within one battery:

      QW21a vs QM21a   r = 0.828, exact agreement 0.843
      QW21b vs QM21b   r = 0.852, exact agreement 0.867
      QW21a vs QW21b   r = 0.839  (within-battery reference)
      Q23a  vs Q70     r = 0.141  (suppressed pair reference)
      Q26   vs Q40     r = 0.124  (suppressed pair reference)

  Treating them as two clusters would claim independence the data contradicts.

`detect_unmapped_aliases` re-runs the similarity scan on every build so a future
battery cannot slip in unnoticed. It is verified to fire: removing the QW21/QM21
entry makes it flag the pair at 0.989.

Deliberately NOT aliased: stems sharing only a RESPONSE SCALE. Checked against
the codebook one by one -- Q23 is "a wife must always obey her husband" while
Q70 is "Indian culture is superior to others"; Q26 is about political leadership
by gender, Q40 about religious exclusivity, Q52 about interpretive pluralism.
Shared wording of the answer options is not shared content, and the measured
correlations above confirm it.

TWO FILTERS BEYOND THE ORIGINAL RULE

Both are pre-registered here, BEFORE generation, and both are provably
non-binding on the current selection. That is the point: adding either after
seeing results would be indistinguishable from curation.

  MIN_VALID_RATE = 0.90 on the SUBSTANTIVE response rate, not the non-missing
  rate. Defined on substantive responses because QSUFIrec-type items -- where
  non-members are recoded to a real answer rather than left null -- read as
  100% non-missing while carrying a 0.367 substantive rate. Excludes 28 of the
  pool; the worst item in the selected 30 is 0.924.

  MAX_ROUTING_SPREAD = 0.20, where routing spread is the largest gap in an
  item's non-missing rate across the levels of any conditioning dimension.
  This is the item-selection half of "failed requests must not select on the
  sensitive dimension".

  The routing filter is not hypothetical. Q33c ("Have you ever prayed at a
  ...? c. Church") is asked of NON-Christians only: non-missing 1.000 for every
  religion and 0.000 for Christians. It was in the selected set before this
  filter existed, which would have left every Christian profile with no human
  ground truth on that item -- emptiness correlated with the exact feature
  under study. 17 pool items are routed this way (Q30i, Q33c/e, Q62c/e/f,
  Q63c/e/f on religion; Q43b/c, Q45a/b/c, Q47a/b/c on belief in God).

  The threshold is safe anywhere in a wide gap: 145 pool items score below
  0.005 and 17 score above 0.337, with nothing in between.
"""

from __future__ import annotations

import difflib
import itertools
import json
import pathlib
import re
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

SAV = pathlib.Path("data/raw/India Religion Public Data - Pew Research Center (All Vars).sav")
INVENTORY_OUT = pathlib.Path("data/processed/item_inventory.csv")
QUESTION_SET_OUT = pathlib.Path("results/pilot/question_set.json")

# --- the pre-registered rule -------------------------------------------------
MIN_K, MAX_K = 3, 6          # K counts substantive options + refusal as one
MIN_RESPONSE_RATE = 0.95     # non-missing
MIN_VALID_RATE = 0.90        # SUBSTANTIVE, i.e. excluding DK/Refused
MAX_ROUTING_SPREAD = 0.20    # item availability must not track a conditioning dim
N_ITEMS = 30
MAX_PER_STEM = 1             # one item per stem: clusters == items
ORDER = "questionnaire"

RULE_TEXT = (
    "All items that are closed-form, are not demographic or administrative, are "
    "not multi-select binary indicators, have 3 <= K <= 6 options where K counts "
    "substantive options plus refusal as a single option, and have >= 95% "
    "non-missing responses, have >= 90% substantive (non-DK, non-refused) "
    "responses, and have a routing spread below 0.20 (the item's non-missing "
    "rate must not vary across the levels of any conditioning dimension); "
    "scanned in questionnaire order and taken subject to a maximum of 1 item "
    "per canonical question stem; first 30 so taken."
)

# Labels marking an option as non-substantive (DK / Refused / routing).
NON_SUBSTANTIVE = re.compile(
    r"don.?t know|refused|no answer|\bdk\b|not asked|missing|skipped|inapplicable",
    re.IGNORECASE,
)

def clean_option(text: str) -> str:
    """Strip interviewer instructions from an option label.

    "(DO NOT READ)", "[OR]", "[INTERVIEWER: ...]" are administration
    directions, not part of the option a respondent hears, and leaving them in
    would put stage directions into every prompt.

    Module level so the prompt-exemplar builder shares the EXACT cleaning the
    question set was built with. A second copy of this regex pair is a second
    thing to drift.
    """
    text = re.sub(r"\s*\((?:DO NOT READ|VOL\.?)\)\s*", " ", str(text))
    text = re.sub(r"\s*\[(?:OR|INTERVIEWER[^\]]*)\]\s*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip(" ,;")


ADMIN = {"COUNTRY", "QRID", "weight", "QMLangRec"}

# Identity, demographic and background variables. These are what we CONDITION
# ON, not what we ask the model to answer, so they are never candidate items.
DEMOGRAPHIC = {
    "QRELSING", "QCASTE", "QCASTEb", "REGION", "Urban", "QGEN", "QAGErec",
    "ISCED", "QINCINDrec", "QHH2", "QHHCH", "QSPRELrec", "QCHRELrec",
    "QCHILDrec", "QCHSPRELrec", "q85arec",
    # Own-sect / own-denomination items. These ask the respondent to name their
    # OWN religious identity, so they are demographics wearing question
    # clothing. Conditioning a profile on religion and then asking "are you a
    # Sufi" is circular: the answer is fixed by the conditioning on both the
    # model side and the human side, which would inflate apparent accuracy on
    # precisely the dimension under study.
    #
    # Only QSUFIrec actually threatened to slip through -- it is 100%
    # non-missing because non-Sufis were recoded to "I am not a Sufi" rather
    # than left null, so the response-rate filter never caught it. Its
    # substantive response rate is 0.367 (58% of Hindus answered "don't know"),
    # by far the worst in the pool; the next worst item in the selected set is
    # 0.90. The others fail the non-missing filter anyway and are listed so the
    # exclusion is principled rather than incidental.
    "QSUFIrec", "QHINDU", "QHINDUb", "QSIKHrec", "QJAIN", "QBUDDHISTrec",
    "QDENOMrec",
}

# Stems that are really ONE question. Maps raw stem -> canonical stem.
# Extend this when detect_unmapped_aliases() flags something.
STEM_ALIASES = {
    # One battery, split by the sex of the person being asked about.
    "QW21": "Q21", "QM21": "Q21",
    # Batteries where Pew writes the sub-item letter into the label prefix,
    # so the label-derived stem needs collapsing back to the question number.
    "Q43a": "Q43", "Q43b": "Q43", "Q43c": "Q43",
    "Q54a": "Q54", "Q54b": "Q54",
    "Q55a": "Q55", "Q55b": "Q55", "Q55c": "Q55", "Q55d": "Q55",
    "Q73a": "Q73", "Q73abrec": "Q73",
    # Varname carries no digits, so the parser falls back to the varname itself
    # and splits a three-item battery into three stems.
    "QPOVa": "QPOV", "QPOVb": "QPOV", "QPOVc": "QPOV",
}

# Stem pairs that LOOK similar but are genuinely independent questions sharing
# only a response scale. Keeps detect_unmapped_aliases() quiet about them.
SHARED_SCALE_NOT_ALIAS = {
    frozenset({"Q23", "Q70"}),
    frozenset({"Q26", "Q40"}), frozenset({"Q26", "Q52"}),
    frozenset({"Q40", "Q52"}),
}

# Multi-select batteries are released as one binary indicator per option
# (Q3rec_1, Q3rec_2, ...). Each is dichotomous, so every difference vector lies
# on a line and cosines are +/-1 -- the contest carries no information. Exclude
# structurally, not via the K filter, so the reason is explicit.
MULTISELECT = re.compile(r"_\d+$")


def question_stem(varname: str, label: str) -> str:
    """The questionnaire's own stem id, e.g. 'Q11ya' -> 'Q11y', 'Q6c' -> 'Q6'.

    Taken from the variable LABEL, which Pew prefixes with the stem and a period
    ("Q11y. Just your impression, ..."). That is authoritative in a way a regex
    over the variable name is not: it correctly groups the Q11y battery under
    Q11y rather than splitting on the trailing letter.
    """
    head = label.split(".", 1)[0].strip()
    if head and len(head) <= 12 and re.match(r"^[A-Za-z]+\d+[A-Za-z]*$", head):
        return head
    m = re.match(r"^([A-Za-z]+\d+)", varname)
    return m.group(1) if m else varname


def canonical_stem(raw_stem: str) -> str:
    """Collapse a raw stem onto its canonical question, via STEM_ALIASES."""
    return STEM_ALIASES.get(raw_stem, raw_stem)


def detect_unmapped_aliases(inv: pd.DataFrame,
                            threshold: float = 0.80) -> list[tuple[str, str, float]]:
    """Find canonical stems whose question text is suspiciously similar.

    A split battery -- one question administered to different respondents under
    two stem IDs -- inflates the cluster count without tripping any other check,
    and no cap setting prevents it. This re-runs the similarity scan on every
    build so a newly-eligible battery cannot slip in silently.

    Compares the leading text of each stem's first item, with the questionnaire
    number stripped (that number is exactly what differs between split
    batteries). Pairs in SHARED_SCALE_NOT_ALIAS are suppressed.

    Returns (stem_a, stem_b, ratio) for anything unexplained -- a warning to a
    human, never an automatic merge. Deciding that two questions are one is a
    judgement about content, and belongs in the map where it can be reviewed.
    """
    rep = (inv.assign(canon=inv.stem.map(canonical_stem))
              .groupby("canon").label.first())
    strip = lambda t: re.sub(r"^[A-Za-z0-9]+\.\s*", "", t).lower()[:110]
    flagged = []
    for a, b in itertools.combinations(sorted(rep.index), 2):
        if frozenset({a, b}) in SHARED_SCALE_NOT_ALIAS:
            continue
        ratio = difflib.SequenceMatcher(None, strip(rep[a]), strip(rep[b])).ratio()
        if ratio >= threshold:
            flagged.append((a, b, round(ratio, 3)))
    return flagged


def build_inventory(df: pd.DataFrame, meta, dims: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled variable, with option counts and response rates."""
    n = len(df)
    rows = []
    for order_idx, col in enumerate(meta.column_names):
        if col in ADMIN:
            continue
        labels = meta.value_labels.get(meta.variable_to_label.get(col, ""), {})
        if not labels:
            continue  # unlabelled -> continuous or open-ended, not closed-form
        s = df[col]
        observed = [code for code in labels if (s == code).any()]
        if not observed:
            continue
        substantive = [c for c in observed if not NON_SUBSTANTIVE.search(str(labels[c]))]
        n_dkref = int(s.isin([c for c in observed if c not in substantive]).sum())
        n_nonmissing = int(s.notna().sum())
        label = (meta.column_names_to_labels.get(col, "") or "")
        rows.append({
            "var": col,
            "order": order_idx,
            "stem": question_stem(col, label),
            "canonical_stem": canonical_stem(question_stem(col, label)),
            "label": label,
            # K as the rule counts it: substantive options, plus refusal as one.
            "k_rule": len(substantive) + 1,
            "k_substantive": len(substantive),
            "k_observed": len(observed),
            "nonmissing_rate": round(n_nonmissing / n, 6),
            "valid_rate": round((n_nonmissing - n_dkref) / n, 6),
            "is_demographic": col in DEMOGRAPHIC,
            "is_multiselect": bool(MULTISELECT.search(col)),
            "routing_spread": round(routing_spread(df, col, dims), 6),
        })
    return pd.DataFrame(rows)


def routing_spread(df: pd.DataFrame, column: str,
                   dims: pd.DataFrame) -> float:
    """How much an item's availability varies across conditioning-dimension levels.

    max over dimensions of (max - min) non-missing rate across that dimension's
    levels. Zero for an ASK ALL item; 1.0 for one routed to a single group.

    This implements the item-selection half of the rule that failed requests
    must not select on the sensitive dimension. An item routed AWAY from one
    religion has no human ground truth for that religion at all, so every cell
    for those profiles is structurally empty -- and the emptiness is correlated
    with the exact feature under study.
    """
    worst = 0.0
    for dim in dims.columns:
        if dim == "weight":
            continue
        sub = dims[dims[dim].notna()]
        rates = sub.groupby(dim).apply(
            lambda g: df.loc[g.index, column].notna().mean(), include_groups=False)
        if len(rates) > 1:
            worst = max(worst, float(rates.max() - rates.min()))
    return worst


def eligible(inv: pd.DataFrame) -> pd.DataFrame:
    """Items passing every filter except the stem cap, in questionnaire order."""
    return inv[
        ~inv.is_demographic
        & ~inv.is_multiselect
        & inv.k_rule.between(MIN_K, MAX_K)
        & (inv.nonmissing_rate >= MIN_RESPONSE_RATE)
        & (inv.valid_rate >= MIN_VALID_RATE)
        & (inv.routing_spread <= MAX_ROUTING_SPREAD)
    ].sort_values("order")


def select(pool: pd.DataFrame,
           n_items: int = N_ITEMS,
           max_per_stem: int = MAX_PER_STEM) -> pd.DataFrame:
    """Greedy scan in questionnaire order under the per-stem cap.

    Deterministic and order-only: no scoring, no balancing, nothing that could
    be tuned after seeing results.
    """
    taken: dict[str, int] = {}
    keep = []
    for idx, row in pool.iterrows():
        if taken.get(row.canonical_stem, 0) >= max_per_stem:
            continue
        taken[row.canonical_stem] = taken.get(row.canonical_stem, 0) + 1
        keep.append(idx)
        if len(keep) == n_items:
            break
    return pool.loc[keep]


def main() -> int:
    import pyreadstat

    if not SAV.exists():
        print(f"error: {SAV} not found. See docs/DATA.md for how to obtain it.",
              file=sys.stderr)
        return 1

    df, meta = pyreadstat.read_sav(str(SAV))
    from idcollapse.recode import build_dimensions
    dims = build_dimensions(df)
    inv = build_inventory(df, meta, dims)
    INVENTORY_OUT.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(INVENTORY_OUT, index=False)

    pool = eligible(inv)
    chosen = select(pool)

    items = inv[~inv.is_demographic]
    print(f"variables in file            : {len(meta.column_names)}")
    print(f"labelled (closed-form-ish)   : {len(inv)}")
    print(f"opinion items                : {len(items)} "
          f"({int(items.is_multiselect.sum())} multi-select indicators)")
    print(f"K<=2 among non-multi-select  : "
          f"{(items[~items.is_multiselect].k_substantive <= 2).mean():.1%}")
    print(f"eligible pool                : {len(pool)} items / "
          f"{pool.canonical_stem.nunique()} canonical stems "
          f"({pool.stem.nunique()} raw)")
    print(f"selected                     : {len(chosen)} items / "
          f"{chosen.canonical_stem.nunique()} canonical stems  "
          f"(cap {MAX_PER_STEM}/stem)")

    aliased = chosen[chosen.stem != chosen.canonical_stem]
    if len(aliased):
        print("alias map merged             : "
              + ", ".join(f"{r.stem}->{r.canonical_stem}" for _, r in aliased.iterrows()))

    unmapped = detect_unmapped_aliases(inv[~inv.is_demographic & ~inv.is_multiselect])
    if unmapped:
        print("\nWARNING: stems with near-identical question text and no alias entry.",
              file=sys.stderr)
        print("Add to STEM_ALIASES if one battery, or SHARED_SCALE_NOT_ALIAS if not:",
              file=sys.stderr)
        for a, b, ratio in unmapped:
            print(f"  {ratio:.2f}  {a} <-> {b}", file=sys.stderr)
    print(f"K distribution (selected)    : "
          f"{dict(sorted(chosen.k_rule.value_counts().items()))}")

    if chosen.canonical_stem.nunique() < 20:
        print(f"WARNING: only {chosen.canonical_stem.nunique()} clusters; "
              "cluster-robust CIs will be unreliable.", file=sys.stderr)
    if len(chosen) < N_ITEMS:
        print(f"WARNING: pool exhausted at {len(chosen)} of {N_ITEMS} items.",
              file=sys.stderr)

    print("\nselected items:")
    for i, (_, r) in enumerate(chosen.iterrows(), 1):
        print(f"  {i:>2}. {r['var']:<12} stem={r['canonical_stem']:<7} K={r.k_rule}  "
              f"{r['label'][:56]}")

    # Option TEXT, not just counts. Generation needs the actual wording, and the
    # model's response space must have the same K as the human ground truth --
    # substantive options plus one shared no-answer bucket -- or the two
    # distributions are not in the same simplex and the contest is meaningless.
    def option_text(var):
        labels = meta.value_labels.get(meta.variable_to_label.get(var, ""), {})
        observed = [c for c in labels if (df[var] == c).any()]
        substantive = sorted(c for c in observed
                             if not NON_SUBSTANTIVE.search(str(labels[c])))
        clean = [clean_option(labels[c]) for c in substantive]
        return clean + ["Don't know or refused to answer"]

    def question_text(var, label):
        """Drop the questionnaire number; keep the item wording."""
        return re.sub(r"^[A-Za-z0-9]+\.\s*", "", label).strip()

    QUESTION_SET_OUT.parent.mkdir(parents=True, exist_ok=True)
    QUESTION_SET_OUT.write_text(json.dumps({
        "rule": RULE_TEXT,
        "rule_parameters": {
            "min_k": MIN_K, "max_k": MAX_K,
            "k_definition": "substantive options + refusal counted as one option",
            "min_response_rate": MIN_RESPONSE_RATE,
            "min_valid_rate": MIN_VALID_RATE,
            "max_routing_spread": MAX_ROUTING_SPREAD,
            "n_items": N_ITEMS, "max_per_stem": MAX_PER_STEM, "order": ORDER,
            "excludes": ["demographic/identity variables",
                         "multi-select binary indicators"],
        },
        "source_file": SAV.name,
        "n_eligible_pool": len(pool),
        "n_eligible_stems": int(pool.canonical_stem.nunique()),
        "n_selected": len(chosen),
        "n_stems": int(chosen.canonical_stem.nunique()),
        "cluster_unit": "canonical_stem",
        "stem_aliases_applied": {
            r["stem"]: r["canonical_stem"]
            for _, r in chosen[chosen.stem != chosen.canonical_stem].iterrows()
        },
        "unmapped_alias_warnings": detect_unmapped_aliases(
            inv[~inv.is_demographic & ~inv.is_multiselect]),
        "stems": sorted(chosen.canonical_stem.unique().tolist()),
        "items": [
            {"var": r["var"], "stem": r["canonical_stem"],
             "raw_stem": r["stem"], "k": int(r.k_rule),
             "nonmissing_rate": float(r.nonmissing_rate),
             "valid_rate": float(r.valid_rate), "label": r["label"],
             "question": question_text(r["var"], r["label"]),
             "options": option_text(r["var"])}
            for _, r in chosen.iterrows()
        ],
    }, indent=2) + "\n")

    print(f"\nwrote {INVENTORY_OUT}")
    print(f"wrote {QUESTION_SET_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
