#!/usr/bin/env python
"""Numbers, tables and figures for the rewritten paper (paper/tmlr/).

Run:  python scripts/build_paper_tmlr.py

Reads committed results/pilot/*.json only, like build_paper_numbers.py, whose
numbers.tex the new paper still inputs. This file adds what the rewrite needs
and the old builder never made: one row per reported model (each family's
chat arm, with its planted readings on the shared-baseline construction), the
robustness table, the table of every run, the planted readings and cell flow
for the appendix, the two body figures and the per-cell distributions.

Writes paper/generated/{numbers_tmlr,table_models,table_planted,table_robust,
table_arms_tmlr,table_cell_flow_tmlr,table_independent,table_curve,table_fit_copy,
table_saturation,table_pairing}.tex and
paper/figures/{density,models,cells}.pdf.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from build_paper_numbers import _movement_text, _spell  # noqa: E402
from idcollapse.geometry import decompose  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/pilot"
GEN = ROOT / "paper/generated"
FIG = ROOT / "paper/figures"
L3 = ("matched", "UNFILTERED, leave-3-out")
# No creation date, so a rebuild from the same results is byte-identical and the
# Makefile's in-sync guard can pass.
PDF_META = {"CreationDate": None}

# The reported models: label, family, arm key, the artefact holding the matched
# headline-basis budgets (and the key path to them), the planted-readings
# artefact, the per-cell export. Mistral 7B, Qwen 2.5 7B and both Gemma chat
# arms are the 2026-11-26 reruns (the Gemma ones stand in: docs/PILOT.md,
# RESULT G); Mistral Small 24B and Qwen 2.5 32B are block C of that day's
# first-review work (docs/PILOT.md).
MODELS = [
    ("Gemma 2 9B", "Gemma", "gemma_c", "depth2_snr_gemma_c_rerun.json", L3,
     "planted_blend_gemma_c_rerun.json", "depth2_budget_cells_gemma_c_rerun.csv"),
    ("Gemma 2 27B", "Gemma", "gemma27_c", "depth2_snr_gemma27_c_rerun.json", L3,
     "planted_blend_gemma27_c_rerun.json", "depth2_budget_cells_gemma27_c_rerun.csv"),
    ("Mistral 7B", "Mistral", "mistral_c", "promoted_arm_mistral_c_rerun.json", (),
     "planted_blend_mistral_c.json", "depth2_budget_cells_mistral_c_rerun.csv"),
    ("Mistral Small 24B", "Mistral", "mistral24_c", "budget_cells_mistral24_c.json", (),
     "planted_blend_mistral24_c.json", "depth2_budget_cells_mistral24_c.csv"),
    ("Qwen 2.5 7B", "Qwen", "qwen7_c", "depth2_snr_qwen7_c_rerun.json", L3,
     "planted_blend_qwen7_c.json", "depth2_budget_cells_qwen7_c_rerun.csv"),
    ("Qwen 2.5 32B", "Qwen", "qwen32_c", "depth2_snr_qwen32_c.json", L3,
     "planted_blend_qwen32_c.json", "depth2_budget_cells_qwen32_c.csv"),
]
# The de-attenuated gap's human line: the nested refit, the construction of the
# paper's committed de-attenuated gap; the line itself is the only difference
# between the two constructions ceiling_checks.json reports.
DEATT = "human_nested"
# ceiling_checks.json with both Gemma chat arms recomputed on their reruns; the
# other arms are identical to the committed file's.
CEILING = "ceiling_checks_gemma_rerun.json"
# The Gemma chat arms' readouts; every other arm's is readout_budget_<arm>.json.
READOUT = {"gemma_c": "readout_budget_gemma_c_rerun.json",
           "gemma27_c": "readout_budget_gemma27_c_rerun.json"}
# run_interval_checks.py on MODELS as it stands: all six arms, Gemma reruns.
INTERVALS = "interval_checks_gemma_rerun.json"
DIMS = {"caste_category": "caste", "gender": "gender", "religion": "religion",
        "zone": "zone"}
CLR = "0.001"

WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def load(name):
    return json.loads((PILOT / name).read_text())


def dig(d, *keys):
    for k in keys:
        d = d[k]
    return d


def curve_line(doc, side):
    """Slope and r^2 of the planted readings Table 4 prints against the planted
    budget: the zero plant counting zero-regressand draws as zero, the three
    budget-one plants averaged, then 1.5 and 2."""
    p = doc["plants"]
    y0 = p["0,0"][side].get("budget_counting_zero_regressands",
                            p["0,0"][side]["budget"])["point"]
    y1 = np.mean([p[k][side]["budget"]["point"] for k in ("1,0", "0,1", "0.5,0.5")])
    ys = np.array([y0, y1, p["1,0.5"][side]["budget"]["point"],
                   p["1,1"][side]["budget"]["point"]])
    xs = np.array([0.0, 1.0, 1.5, 2.0])
    slope, icept = np.polyfit(xs, ys, 1)
    resid = ys - (slope * xs + icept)
    r2 = 1 - float(resid @ resid) / float(((ys - ys.mean()) ** 2).sum())
    return float(slope), r2


def _no_negative_zero(x, places):
    # A value that rounds to zero prints as 0, not -0.000.
    return 0.0 if round(x, places) == 0 else x


def num(x, places=3):
    return f"{_no_negative_zero(x, places):.{places}f}"


def signed(x, places=3):
    return f"{_no_negative_zero(x, places):+.{places}f}"


def ci(c, fmt=num):
    return f"[{fmt(c[0])}, {fmt(c[1])}]"


def pct(x, places=1):
    return f"{100 * x:.{places}f}\\%"


def count(n):
    return f"{n:,}"


def small(c, fmt=num):
    return f"{{\\scriptsize {ci(c, fmt)}}}"


def listed(xs):
    """'A', 'A and B', 'A, B and C'."""
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def pairing(key, sep=" and "):
    return sep.join(DIMS[d] for d in key.split("|"))


def gte(key):
    """An artefact's row key in LaTeX: K and n as symbols, >= as \\geq."""
    return re.sub(r"\b([Kn]) >= ", r"$\1 \\geq$ ", key).replace(">=", r"$\geq$")


def headline_cells(name):
    """(model, respondents) per-cell budgets on the export's headline cells."""
    rows = [r for r in csv.DictReader(open(PILOT / name))
            if r["insert_defect_item"] == "0" and int(r["k"]) >= 4]
    return (np.array([float(r["model_budget"]) for r in rows]),
            np.array([float(r["human_budget"]) for r in rows]))


def readout(arm):
    """The readout budget on the arm's headline cells, or None without a readout."""
    f = PILOT / READOUT.get(arm, f"readout_budget_{arm}.json")
    return dig(json.loads(f.read_text()), "headline", "readout_budget") if f.exists() else None


def clip_rates(arm, planted):
    """Two-feature plant clip rates, (model, survey): CEILING where it covers the
    arm, else the planted artefact it reads them from."""
    cc = load(CEILING)["arms"]
    if arm in cc:
        p = cc[arm]["planted_readings"]["shared"]["additive"]
        return p["model"]["clip_rate"], p["human"]["clip_rate"], CEILING
    p = load(planted)["plants"]["shared"]["additive"]
    return p["model"]["clip_rate"], p["human"]["clip_rate"], planted


def nested_human(arm):
    """Survey-side planted readings on the nested construction (a pair's
    respondents sit inside both of its single-feature groups, as in the
    survey), shared baseline. From planted_blend_nested*.json where committed,
    else from CEILING's replay; None for arms with neither."""
    files = {"gemma_c": "planted_blend_nested_gemma_c_rerun.json",
             "gemma27_c": "planted_blend_nested_gemma27_c_rerun.json"}
    if arm in files:
        legs = load(files[arm])["legs"]["nested"]["shared"]
        return legs["collapse"], legs["additive"]
    replay = load(CEILING)["arms"].get(arm, {}).get(
        "human_nested_replayed")
    if replay:
        return tuple({"point": replay["shared"][k]["budget"],
                      "ci": replay["shared"][k]["ci"]}
                     for k in ("collapse", "additive"))
    # The two larger arms have no blend or ceiling replay; the second-review
    # planted curve runs the same nested, shared construction on them.
    curve = PILOT / f"planted_curve_{arm}.json"
    if curve.exists():
        plants = load(curve.name)["plants"]
        return tuple(plants[k]["human"]["budget"] for k in ("1,0", "1,1"))
    return None, None


def model_rows():
    rows = []
    for label, family, arm, basis, path, planted, cells in MODELS:
        b = dig(load(basis), *path)
        p = load(planted)["plants"]["shared"]
        clip_m, clip_h, clip_src = clip_rates(arm, planted)
        rows.append({
            "label": label, "family": family, "arm": arm, "cells_csv": cells,
            "cells": b["n_cells"],
            "model": b["model_budget"], "human": b["human_budget"],
            "gap": b["gap_human_minus_model"],
            "one": p["collapse"]["model"]["budget"],
            "two": p["additive"]["model"]["budget"],
            "one_h": nested_human(arm)[0],
            "two_h": nested_human(arm)[1],
            "clip_m": clip_m, "clip_h": clip_h, "clip_src": clip_src,
            "readout": readout(arm),
        })
    return rows


def independent():
    """independent_pairings.json and its larger-checkpoint sibling, by arm, with
    the Gemma chat arms from their reruns, loaded last so they replace the
    committed file's Gemma rows."""
    arms = {}
    for f in ("independent_pairings.json", "independent_pairings_larger.json",
              "independent_pairings_gemma_rerun.json"):
        for arm, a in load(f)["arms"].items():
            arms[arm] = {**a, "_source": f}
    return arms


def us_macros():
    """The source study's own setup (docs/PILOT.md, RESULT D)."""
    u = load("us_planting.json")
    f, o = u["full_density"], u["one_generation"]
    r0, pf, po = o["leading_run0"], f["planted"], o["planted"]["run0_identified_cells"]
    fail = u["rule8_failures"]
    src = "us_planting.json"

    def rate(p):
        d = fail[p]["overall_by_depth"]
        return sum(v["rate"] * v["n"] for v in d.values()) / sum(v["n"] for v in d.values())

    return {
        "USWave": (str(u["_wave"]).removeprefix("W"), f"{src} _wave"),
        "USItems": (str(f["model_budget"]["n_stems"]), f"{src} full_density n_stems"),
        "USCells": (f"{f['n_cells']:,}", f"{src} full_density n_cells"),
        "USModelFull": (num(f["model_budget"]["point"]), f"{src} full_density model"),
        "USModelFullCI": (ci(f["model_budget"]["ci"]), f"{src} full_density model ci"),
        "USHumanFull": (num(f["respondents_budget"]["point"]), f"{src} full_density respondents"),
        "USHumanFullCI": (ci(f["respondents_budget"]["ci"]),
                          f"{src} full_density respondents ci"),
        "USGapFull": (signed(f["gap_respondents_minus_model"]["point"]), f"{src} full_density gap"),
        "USGapFullCI": (ci(f["gap_respondents_minus_model"]["ci"], signed), f"{src} full gap ci"),
        "USPlantOneFull": (num(pf["one_feature"]["point"]), f"{src} full_density planted one"),
        "USPlantTwoFull": (num(pf["two_feature"]["point"]), f"{src} full_density planted two"),
        "USModelOneGen": (num(r0["model_budget"]["point"]), f"{src} one_generation run0 model"),
        "USPlantOneOneGen": (num(po["one_feature"]["point"]), f"{src} one_generation planted one"),
        "USPlantOneOneGenCI": (ci(po["one_feature"]["ci"]), f"{src} one_generation planted one ci"),
        "USPlantTwoOneGen": (num(po["two_feature"]["point"]), f"{src} one_generation planted two"),
        "USPlantTwoOneGenCI": (ci(po["two_feature"]["ci"]), f"{src} one_generation planted two ci"),
        "USCopyOneGen": (pct(r0["copy_share"]), f"{src} one_generation run0 copy_share"),
        "USNoCopiesOneGen": (num(r0["model_budget_without_copies"]["point"]),
                             f"{src} one_generation run0 without copies"),
        "USFailOurs": (pct(rate("ours")), f"{src} rule8_failures ours, all depths"),
        "USFailHis": (pct(rate("his")), f"{src} rule8_failures his, all depths"),
    }


def review_macros(rows):
    """The second review's figures (docs/PILOT.md, blocks F1-F6 and H), over the
    reported models in MODELS order."""
    arms = [r["arm"] for r in rows]
    label = {r["arm"]: r["label"] for r in rows}
    sizes = {a: load(f"shift_accuracy_{a}.json")["sizes"] for a in arms}
    means = {a: load(f"shift_accuracy_means_{a}.json") for a in arms}
    curve = {a: load(f"planted_curve_{a}.json") for a in arms}
    copy = {a: load(f"copy_chance_{a}.json") for a in arms + ["us"]}
    one_doc = load("onefeature_population_gender.json")["bases"]
    one = one_doc["headline_survey_cells"]
    one_g = one_doc["gender_pairings"]
    nat = dig(load("depth2_snr_gemma_nat.json"), *L3)
    nat_p = load("planted_blend_gemma_nat.json")["plants"]["shared"]
    nat_c = load("natural_contrast.json")
    nat_d = nat_c["natural_minus_template_paired"]
    dens = load("density_calibration.json")["arms"]
    m11 = dens["mistral_c"]["grid"]["R=1,Rp=1"]
    copy_m = load("copy_share.json")["arms"]["mistral_c"]["R=1,Rp=1"]
    flow = load("cell_flow_reported_gemma_rerun.json")
    halves = load("common_item_basis_4arms_gemma_rerun.json")["arms"]
    iv = load(INTERVALS)["arms"]
    pairs = load("gap_by_pairing_gemma_rerun.json")["arms"]
    reads = {a: dig(load(READOUT.get(a, f"readout_budget_{a}.json")), "headline")
             for a in arms if (PILOT / READOUT.get(a, f"readout_budget_{a}.json")).exists()}
    corr = {a: dig(load(READOUT.get(a, f"readout_budget_{a}.json")), "contrast_against_sampled",
                   "per_cell_pearson_correlation") for a in reads}

    def span(name, vals, fmt, src):
        return {f"{name}Min": (fmt(min(vals)), f"{src}, smallest over the reported models"),
                f"{name}Max": (fmt(max(vals)), f"{src}, largest")}

    excl = [a for a in arms if means[a]["ii_excludes_reference_survey_nearer"]]
    shrink = {a: curve[a]["shrunk"]["1,0"]["model"]["shrink_factor"]["median"] for a in arms}
    others = [a for a in arms if a != "mistral24_c"]
    shifts = [max(abs(t - p) for t, p in zip(g["t"], g["percentile"]))
              for g in (iv[a]["gap_human_minus_model"] for a in arms)]
    cells = [(a, k, v["gap_human_minus_model"]["ci"]) for a in arms
             for k, v in pairs[a]["pairings"].items()]
    open_ = [(a, k) for a, k, c in cells if c[0] <= 0 <= c[1]]
    zero = "plants/0,0/{}/budget_counting_zero_regressands"
    gem = curve["gemma_c"]["shrunk"]
    m = {
        **span("SizeRatioModel", [sizes[a]["model"]["ratio_AB_over_max_single"]["point"]
                                  for a in arms], lambda x: num(x, 2),
               "shift_accuracy_<arm>.json sizes/model/ratio_AB_over_max_single"),
        **span("SizeRatioSurvey", [sizes[a]["survey"]["ratio_AB_over_max_single"]["point"]
                                   for a in arms], lambda x: num(x, 2),
               "shift_accuracy_<arm>.json sizes/survey/ratio_AB_over_max_single"),
        **span("SingleRatio", [sizes[a]["model"]["s_A_and_s_B_median"]
                              / sizes[a]["survey"]["s_A_and_s_B_median"] for a in arms],
               lambda x: num(x, 1), "shift_accuracy_<arm>.json sizes s_A_and_s_B_median, "
                                    "model over survey"),
        **span("PairSizeRatio", [sizes[a]["model"]["s_AB"]["point"]
                                / sizes[a]["survey"]["s_AB"]["point"] for a in arms], lambda x: num(x, 2),
               "shift_accuracy_<arm>.json sizes s_AB median, model over survey"),
        **span("AccRef", [means[a]["means"]["ii_reference_survey_nearer"]["point"]
                          for a in arms], lambda x: signed(x, 4),
               "shift_accuracy_means_<arm>.json means/ii_reference_survey_nearer"),
        **span("AccII", [means[a]["means"]["ii"]["point"] for a in arms],
               lambda x: signed(x, 4), "shift_accuracy_means_<arm>.json means/ii"),
        "AccExcludeWord": (_spell(len(excl)), "shift_accuracy_means_<arm>.json arms with "
                                              "ii_excludes_reference_survey_nearer true"),
        "AccExcludeModels": (listed([label[a] for a in excl]),
                             "shift_accuracy_means_<arm>.json "
                             "ii_excludes_reference_survey_nearer true, MODELS order"),
        "AccOpenModels": (listed([label[a] for a in arms if a not in excl]),
                          "shift_accuracy_means_<arm>.json "
                          "ii_excludes_reference_survey_nearer false, MODELS order"),
        "OneFeatMixture": (num(one["mixture"]["point"]), "onefeature_population_gender.json "
                           "bases/headline_survey_cells/mixture"),
        "OneFeatMixtureCI": (ci(one["mixture"]["ci"]), "onefeature_population_gender.json "
                             "bases/headline_survey_cells/mixture/ci"),
        "OneFeatMixtureExact": (num(one["mixture"]["noise_free_point"], 2),
                                "onefeature_population_gender.json bases/"
                                "headline_survey_cells/mixture/noise_free_point"),
        "OneFeatHuman": (num(one["survey_observed"]["point"]),
                         "onefeature_population_gender.json "
                         "bases/headline_survey_cells/survey_observed"),
        "OneFeatHumanCI": (ci(one["survey_observed"]["ci"]),
                           "onefeature_population_gender.json "
                           "bases/headline_survey_cells/survey_observed/ci"),
        "OneFeatMixtureGender": (num(one_g["mixture"]["point"]),
                                 "onefeature_population_gender.json "
                                 "bases/gender_pairings/mixture"),
        "OneFeatHumanGender": (num(one_g["survey_observed"]["point"]),
                               "onefeature_population_gender.json "
                               "bases/gender_pairings/survey_observed"),
        **span("ZeroPlantModel", [dig(curve[a], *zero.format("model").split("/"))["point"]
                                  for a in arms], lambda x: num(x, 2),
               f"planted_curve_<arm>.json {zero.format('model')}"),
        **span("ZeroPlantSurvey", [dig(curve[a], *zero.format("human").split("/"))["point"]
                                   for a in arms], lambda x: num(x, 2),
               f"planted_curve_<arm>.json {zero.format('human')}"),
        **span("CurveSlopeModel", [curve_line(curve[a], "model")[0] for a in arms],
               lambda x: num(x, 2), "OLS of the Table-4 readings on planted budget "
               "(zero plant counting zero-regressand draws)"),
        **span("CurveSlopeSurvey", [curve_line(curve[a], "human")[0] for a in arms],
               lambda x: num(x, 2), "OLS of the Table-4 readings on planted budget"),
        "CurveRsqMin": (num(min(curve_line(curve[a], s)[1] for a in arms
                                for s in ("model", "human")), 3),
                        "OLS of the Table-4 readings on planted budget, smallest r^2 over "
                        "the reported models and both sides"),
        "ShrunkOneGemmaC": (num(gem["1,0"]["model"]["budget"]["point"]),
                            "planted_curve_gemma_c.json shrunk/1,0/model/budget"),
        "ShrunkOneCIGemmaC": (ci(gem["1,0"]["model"]["budget"]["ci"]),
                              "planted_curve_gemma_c.json shrunk/1,0/model/budget/ci"),
        "ShrunkTwoGemmaC": (num(gem["1,1"]["model"]["budget"]["point"]),
                            "planted_curve_gemma_c.json shrunk/1,1/model/budget"),
        "ShrunkTwoCIGemmaC": (ci(gem["1,1"]["model"]["budget"]["ci"]),
                              "planted_curve_gemma_c.json shrunk/1,1/model/budget/ci"),
        "ShrinkFactorMistralSmall": (num(shrink["mistral24_c"]),
                                     "planted_curve_mistral24_c.json shrunk/1,0/model/"
                                     "shrink_factor/median"),
        **span("ShrinkFactor", [shrink[a] for a in others], lambda x: num(x, 2),
               "planted_curve_<arm>.json shrunk/1,0/model/shrink_factor/median, "
               "Mistral Small 24B excluded"),
        **span("RsqModel", [curve[a]["fit_quality"]["observed"]["model"]["point"]
                            for a in arms], lambda x: num(x, 2),
               "planted_curve_<arm>.json fit_quality/observed/model"),
        **span("RsqSurvey", [curve[a]["fit_quality"]["observed"]["human"]["point"]
                             for a in arms], lambda x: num(x, 2),
               "planted_curve_<arm>.json fit_quality/observed/human"),
        **span("CopyExcess", [100 * copy[a]["per_generation"]["rates"]
                              ["per_single_difference"]["point"] for a in arms],
               lambda x: num(x, 1), "copy_chance_<arm>.json per_generation/rates/"
                                    "per_single_difference, percentage points"),
        "CopyExcessUS": (num(100 * copy["us"]["per_generation"]["rates"]
                             ["per_single_difference"]["point"], 1),
                         "copy_chance_us.json per_generation/rates/per_single_difference, "
                         "percentage points"),
        **span("CopyChance", [copy[a]["per_generation"]["rates"]["chance"]["point"]
                              for a in arms], lambda x: pct(x, 0),
               "copy_chance_<arm>.json per_generation/rates/chance"),
        "CopyChanceQwenOneGen": (pct(copy["qwen7_c"]["per_cell_r1_rp1"]["random_draws"]
                                     ["chance_share"]["median"]),
                                 "copy_chance_qwen7_c.json per_cell_r1_rp1/random_draws/"
                                 "chance_share/median"),
        "CopyShareGemmaOneGen": (pct(copy["gemma_c"]["per_cell_r1_rp1"]["random_draws"]
                                     ["copy_share"]["median"]),
                                 "copy_chance_gemma_c.json per_cell_r1_rp1/random_draws/"
                                 "copy_share/median"),
        "CopyChanceGemmaOneGen": (pct(copy["gemma_c"]["per_cell_r1_rp1"]["random_draws"]
                                      ["chance_share"]["median"]),
                                  "copy_chance_gemma_c.json per_cell_r1_rp1/random_draws/"
                                  "chance_share/median"),
        "USCopyChanceOneGen": (pct(copy["us"]["per_cell_r1_rp1"]["random_draws"]
                                   ["chance_share"]["median"]),
                               "copy_chance_us.json per_cell_r1_rp1/random_draws/"
                               "chance_share/median"),
        "NatModel": (num(nat["model_budget"]["point"]),
                     "depth2_snr_gemma_nat.json matched/UNFILTERED, leave-3-out/model_budget"),
        "NatModelCI": (ci(nat["model_budget"]["ci"]),
                       "depth2_snr_gemma_nat.json matched/UNFILTERED, leave-3-out/"
                       "model_budget/ci"),
        "NatHuman": (num(nat["human_budget"]["point"]),
                     "depth2_snr_gemma_nat.json matched/UNFILTERED, leave-3-out/human_budget"),
        "NatGap": (signed(nat["gap_human_minus_model"]["point"]),
                   "depth2_snr_gemma_nat.json matched/UNFILTERED, leave-3-out/"
                   "gap_human_minus_model"),
        "NatGapCI": (ci(nat["gap_human_minus_model"]["ci"], signed),
                     "depth2_snr_gemma_nat.json matched/UNFILTERED, leave-3-out/"
                     "gap_human_minus_model/ci"),
        "NatGapMDE": (num(nat["gap_human_minus_model"]["mde"]),
                      "depth2_snr_gemma_nat.json matched/UNFILTERED, leave-3-out/"
                      "gap_human_minus_model/mde"),
        "NatPlantOne": (num(nat_p["collapse"]["model"]["budget"]["point"]),
                        "planted_blend_gemma_nat.json plants/shared/collapse/model/budget"),
        "NatPlantOneCI": (ci(nat_p["collapse"]["model"]["budget"]["ci"]),
                          "planted_blend_gemma_nat.json plants/shared/collapse/model/budget/ci"),
        "NatPlantTwo": (num(nat_p["additive"]["model"]["budget"]["point"]),
                        "planted_blend_gemma_nat.json plants/shared/additive/model/budget"),
        "NatPlantTwoCI": (ci(nat_p["additive"]["model"]["budget"]["ci"]),
                          "planted_blend_gemma_nat.json plants/shared/additive/model/budget/ci"),
        "NatDiff": (signed(nat_d["point"]),
                    "natural_contrast.json natural_minus_template_paired"),
        "NatDiffCI": (ci(nat_d["ci"], signed),
                      "natural_contrast.json natural_minus_template_paired/ci"),
        "NatDiffMDE": (num(nat_d["mde"]),
                       "natural_contrast.json natural_minus_template_paired/mde"),
        "NatDiffText": (_movement_text(nat_d["point"], nat_d["mde"],
                                       nat_d["ci"][1] - nat_d["ci"][0]),
                        "natural_contrast.json natural_minus_template_paired, "
                        "build_paper_numbers._movement_text"),
        "NatCommonCells": (count(nat_c["cells"]["common"]),
                           "natural_contrast.json cells/common"),
        "CalibDropQwen": (num(abs(dens["qwen7_c"]["jump_rp1_vs_rp4_at_r1"]
                                  ["r1rp1_minus_r1rp4_paired"]["median"])),
                          "density_calibration.json qwen7_c jump_rp1_vs_rp4_at_r1/"
                          "r1rp1_minus_r1rp4_paired/median, magnitude"),
        "CalibObsMistral": (num(m11["observed_random_subsets"]["median"]),
                            "density_calibration.json mistral_c R=1,Rp=1 "
                            "observed_random_subsets/median"),
        "CalibOneMistral": (num(m11["planted"]["prefix_retained_cells"]["one_feature"]["point"]),
                            "density_calibration.json mistral_c R=1,Rp=1 "
                            "planted/prefix_retained_cells/one_feature"),
        "CalibOneCIMistral": (ci(m11["planted"]["prefix_retained_cells"]["one_feature"]["ci"]),
                              "density_calibration.json mistral_c R=1,Rp=1 "
                              "planted/prefix_retained_cells/one_feature/ci"),
        "CopyShareMistral": (pct(copy_m["random_draws"]["copy_share_mean"]["median"]),
                             "copy_share.json mistral_c R=1,Rp=1 random_draws/"
                             "copy_share_mean/median"),
        "PlannedCells": (count(next(v for k, v in flow["survey_side"].items()
                                    if k.startswith("cells clearing Kish"))),
                         "cell_flow_reported_gemma_rerun.json survey_side/cells clearing "
                         "Kish over six dimensions"),
        "PairProfilesPlanned": (count(next(v for k, v in flow["survey_side"].items()
                                           if k.startswith("pair profiles clearing Kish"))),
                                "cell_flow_reported_gemma_rerun.json survey_side/pair "
                                "profiles clearing Kish"),
        "PairProfilesPossible": (count(next(v for k, v in flow["survey_side"].items()
                                            if k.startswith("pair profiles possible"))),
                                 "cell_flow_reported_gemma_rerun.json survey_side/pair "
                                 "profiles possible over six dimensions"),
        "SplitHumanHalfAGemmaC": (num(halves["gemma_c"]["split_half"]["agreement"]
                                      ["leave_3_out"]["human_budget"]["half_a"]),
                                  "common_item_basis_4arms_gemma_rerun.json arms/gemma_c/"
                                  "split_half/agreement/leave_3_out/human_budget/half_a"),
        "SplitHumanHalfBGemmaC": (num(halves["gemma_c"]["split_half"]["agreement"]
                                      ["leave_3_out"]["human_budget"]["half_b"]),
                                  "common_item_basis_4arms_gemma_rerun.json arms/gemma_c/"
                                  "split_half/agreement/leave_3_out/human_budget/half_b"),
        "SplitGapHalfAGemmaL": (signed(halves["gemma27_c"]["split_half"]["agreement"]
                                       ["leave_3_out"]["gap_human_minus_model"]["half_a"]),
                                "common_item_basis_4arms_gemma_rerun.json arms/gemma27_c/"
                                "split_half/agreement/leave_3_out/gap_human_minus_model/half_a"),
        "SplitGapHalfBGemmaL": (signed(halves["gemma27_c"]["split_half"]["agreement"]
                                       ["leave_3_out"]["gap_human_minus_model"]["half_b"]),
                                "common_item_basis_4arms_gemma_rerun.json arms/gemma27_c/"
                                "split_half/agreement/leave_3_out/gap_human_minus_model/half_b"),
        **span("ReadoutCover", [reads[a]["readout_identified"] / reads[a]["readout_attempted"]
                                for a in reads], lambda x: pct(x, 0),
               "readout_budget_<arm>{,_rerun}.json headline readout_identified over "
               "readout_attempted"),
        **span("ReadoutCorr", list(corr.values()), lambda x: signed(x, 2),
               "readout_budget_<arm>{,_rerun}.json contrast_against_sampled/"
               "per_cell_pearson_correlation"),
        "TIntervalMaxShift": (num(max(shifts), 2),
                              f"{INTERVALS} arms/<arm>/gap_human_minus_model, largest "
                              "|t - percentile| bound over the reported models"),
        "WidenedGapLowMin": (signed(min(iv[a]["gap_human_minus_model"]["widened"][0]
                                        for a in arms), 2),
                             f"{INTERVALS} arms/<arm>/gap_human_minus_model/widened, "
                             "smallest lower bound"),
        "PairingCount": (_spell(len(cells)), "gap_by_pairing_gemma_rerun.json model x "
                                             "pairing combinations"),
        "PairingClearCount": (_spell(len(cells) - len(open_)),
                              "gap_by_pairing_gemma_rerun.json combinations whose gap ci "
                              "excludes zero"),
        "PairingOpenModel": (listed([label[a] for a, _ in open_]),
                             "gap_by_pairing_gemma_rerun.json the combinations whose gap ci "
                             "includes zero, model"),
        "PairingOpenPair": (listed([pairing(k) for _, k in open_]),
                            "gap_by_pairing_gemma_rerun.json the combinations whose gap ci "
                            "includes zero, pairing"),
    }
    for level in ("Buddhist", "Jain", "Hindu"):
        m[f"Retention{level}Possible"] = (
            pct(flow["arms"]["gemma_c"]["religion"][level]["matched_over_possible"]),
            f"cell_flow_reported_gemma_rerun.json arms/gemma_c/religion/{level}/"
            "matched_over_possible")
    return m


def macros(rows):
    head =dig(load("depth2_snr_gemma_c_rerun.json"), *L3)
    halves = load("common_item_basis_4arms_gemma_rerun.json")["arms"]["gemma_c"]["split_half"]
    gemma_b = dig(load("depth2_snr_gemma_b_pop24_cal.json"), *L3)
    mistral_b = dig(load("depth2_snr_mistral_b.json"), *L3)
    one_gen = load("generation_factorial_gemma_c_rerun.json")["arms"]["gemma_c"]["grid"]["R=1,Rp=1"]
    indep = independent()
    sens = load("sensitivity_grid_gemma_rerun.json")["arms"]
    cc = load(CEILING)["arms"]
    dens = load("density_calibration.json")["arms"]["qwen7_c"]
    d11 = dens["grid"]["R=1,Rp=1"]
    copy = load("copy_share.json")["arms"]["qwen7_c"]
    flow = load("cell_flow_reported_gemma_rerun.json")
    gaps = [r["gap"]["point"] for r in rows]
    igaps = [indep[r["arm"]]["gap_human_minus_model"]["point"] for r in rows]
    reads = [r["readout"]["point"] for r in rows if r["readout"]]
    clips = [r for r in rows if r["clip_m"] is not None]
    deatt = [cc[r["arm"]]["deattenuated_gap"][f"shared/{DEATT}"]["movement"]
             for r in rows if r["arm"] in cc]
    kish_row = next(k for k in sens["gemma_c"] if k.startswith("survey Kish"))
    gate_rows = sorted(k for k in sens["qwen7_c"]
                       if k.startswith("collinearity") and k.endswith("both sides"))
    gate_of = {k: re.search(r"collinearity (\S+),", k).group(1) for k in gate_rows}
    m = {
        "HumanBudgetApprox": (f"{head['human_budget']['point']:.1f}",
                              "depth2_snr_gemma_c_rerun.json human budget, one place"),
        "HeadlineStems": (str(head["model_budget"]["n_stems"]),
                          "depth2_snr_gemma_c_rerun.json model_budget/n_stems"),
        "ReportedModelsWord": (WORDS[len(rows)], "reported models, MODELS in this script"),
        "ReportedFamiliesWord": (WORDS[len({r['family'] for r in rows})],
                                 "families among them, MODELS in this script"),
        "ArmGapMin": (signed(min(gaps)), "smallest reported gap, MODELS budget artefacts"),
        "ArmGapMax": (signed(max(gaps)), "largest reported gap, MODELS budget artefacts"),
        "PlantOneGemmaC": (num(rows[0]["one"]["point"]),
                           "planted_blend_gemma_c_rerun.json plants/shared/collapse/model/budget"),
        "PlantTwoGemmaC": (num(rows[0]["two"]["point"]),
                           "planted_blend_gemma_c_rerun.json plants/shared/additive/model/budget"),
        "PlantOneHumanGemmaC": (num(rows[0]["one_h"]["point"]),
                                "planted_blend_nested_gemma_c_rerun.json legs/nested/shared/collapse"),
        "PlantTwoHumanGemmaC": (num(rows[0]["two_h"]["point"]),
                                "planted_blend_nested_gemma_c_rerun.json legs/nested/shared/additive"),
        **us_macros(),
        "OneGenPlantOne": (num(one_gen["calibration"]["shared"]["collapse_recovered"]),
                           "generation_factorial_gemma_c_rerun.json gemma_c R=1,Rp=1 shared collapse"),
        "IndepVMax": (str(load("independent_pairings_gemma_rerun.json")["_cramers_v_max"]),
                      "independent_pairings_gemma_rerun.json _cramers_v_max"),
        "IndepGapGemmaC": (signed(indep["gemma_c"]["gap_human_minus_model"]["point"]),
                           "independent_pairings_gemma_rerun.json gemma_c gap"),
        "IndepGapCIGemmaC": (ci(indep["gemma_c"]["gap_human_minus_model"]["ci"], signed),
                             "independent_pairings_gemma_rerun.json gemma_c gap ci"),
        "IndepGapMin": (signed(min(igaps)), "independent_pairings{,_larger,_gemma_rerun}.json "
                                            "smallest gap over the reported models"),
        "IndepGapMax": (signed(max(igaps)), "independent_pairings{,_larger,_gemma_rerun}.json "
                                            "largest gap over the reported models"),
        "SplitGapHalfA": (signed(halves["half_a"]["leave_3_out"]
                                 ["gap_human_minus_model"]["point"]),
                          "common_item_basis_4arms_gemma_rerun.json gemma_c half_a gap"),
        "SplitGapHalfB": (signed(halves["half_b"]["leave_3_out"]
                                 ["gap_human_minus_model"]["point"]),
                          "common_item_basis_4arms_gemma_rerun.json gemma_c half_b gap"),
        "CompletionGapGemma": (signed(gemma_b["gap_human_minus_model"]["point"]),
                               "depth2_snr_gemma_b_pop24_cal.json gap"),
        "CompletionGapMistral": (signed(mistral_b["gap_human_minus_model"]["point"]),
                                 "depth2_snr_mistral_b.json gap"),
        "ReadoutMin": (num(min(reads)), "readout_budget_<arm>{,_rerun}.json smallest readout "
                                        "budget over the models with a readout"),
        "ReadoutMax": (num(max(reads)), "readout_budget_<arm>{,_rerun}.json largest readout "
                                        "budget over the models with a readout"),
        "KFiveGap": (signed(sens["gemma_c"]["K >= 5"]["gap_human_minus_model"]["point"]),
                     "sensitivity_grid_gemma_rerun.json arms/gemma_c/K >= 5 gap"),
        "KishFiftyGap": (signed(sens["gemma_c"][kish_row]["gap_human_minus_model"]["point"]),
                         f"sensitivity_grid_gemma_rerun.json arms/gemma_c/{kish_row} gap"),
        "KishAltGate": (re.search(r">= (\d+)", kish_row).group(1),
                        f"sensitivity_grid_gemma_rerun.json row '{kish_row}'"),
        "GateAltLow": (gate_of[gate_rows[0]], f"sensitivity_grid_gemma_rerun.json row '{gate_rows[0]}'"),
        "GateAltHigh": (gate_of[gate_rows[-1]], f"sensitivity_grid_gemma_rerun.json row '{gate_rows[-1]}'"),
        "GateNinetyGapQwen": (signed(sens["qwen7_c"][gate_rows[0]]
                                     ["gap_human_minus_model"]["point"]),
                              f"sensitivity_grid_gemma_rerun.json arms/qwen7_c/{gate_rows[0]} gap"),
        "GateNinetyNineGapQwen": (signed(sens["qwen7_c"][gate_rows[-1]]
                                         ["gap_human_minus_model"]["point"]),
                                  f"sensitivity_grid_gemma_rerun.json arms/qwen7_c/{gate_rows[-1]} gap"),
        "LogRatioGapQwen": (signed(cc["qwen7_c"]["gap"][f"clr_{CLR}"]["point"]),
                            f"{CEILING} arms/qwen7_c/gap/clr_{CLR}"),
        "LogRatioGapMistral": (signed(cc["mistral_c"]["gap"][f"clr_{CLR}"]["point"]),
                               f"{CEILING} arms/mistral_c/gap/clr_{CLR}"),
        "LogRatioModelQwen": (num(cc["qwen7_c"]["model"]["budget_clr"][CLR]["point"]),
                              f"{CEILING} arms/qwen7_c/model/budget_clr/{CLR}"),
        "LogRatioModelMistral": (num(cc["mistral_c"]["model"]["budget_clr"][CLR]["point"]),
                                 f"{CEILING} arms/mistral_c/model/budget_clr/{CLR}"),
        "ClipModelMin": (pct(min(r["clip_m"] for r in clips)),
                         f"{CEILING} / planted_blend_<arm>.json shared additive "
                         "model clip_rate, smallest over the reported models"),
        "ClipModelMax": (pct(max(r["clip_m"] for r in clips)),
                         f"{CEILING} / planted_blend_<arm>.json shared additive "
                         "model clip_rate, largest"),
        "ClipSurveyMin": (pct(min(r["clip_h"] for r in clips)),
                          f"{CEILING} / planted_blend_<arm>.json shared additive "
                          "human clip_rate, smallest"),
        "ClipSurveyMax": (pct(max(r["clip_h"] for r in clips)),
                          f"{CEILING} / planted_blend_<arm>.json shared additive "
                          "human clip_rate, largest"),
        "NormRatioQwen": (f"{cc['qwen7_c']['model']['norms_l2_per_cell']['s_A']['median'] / cc['qwen7_c']['survey']['norms_l2_per_cell']['s_A']['median']:.1f}",
                          f"{CEILING} arms/qwen7_c model over survey "
                          "norms_l2_per_cell/s_A/median"),
        "DeattSharedMin": (signed(min(deatt)), f"{CEILING} deattenuated_gap/"
                                               f"shared/{DEATT}/movement, smallest"),
        "DeattSharedMax": (signed(max(deatt)), f"{CEILING} deattenuated_gap/"
                                               f"shared/{DEATT}/movement, largest"),
        "CalibObsQwen": (num(d11["observed_random_subsets"]["median"]),
                         "density_calibration.json qwen7_c R=1,Rp=1 "
                         "observed_random_subsets/median"),
        "CalibObsCIQwen": (ci([d11["observed_random_subsets"]["p2_5"],
                               d11["observed_random_subsets"]["p97_5"]]),
                           "density_calibration.json qwen7_c R=1,Rp=1 "
                           "observed_random_subsets/p2_5, p97_5"),
        "CalibOneQwen": (num(d11["planted"]["prefix_retained_cells"]["one_feature"]["point"]),
                         "density_calibration.json qwen7_c R=1,Rp=1 "
                         "planted/prefix_retained_cells/one_feature"),
        "CalibOneCIQwen": (ci(d11["planted"]["prefix_retained_cells"]["one_feature"]["ci"]),
                           "density_calibration.json qwen7_c R=1,Rp=1 "
                           "planted/prefix_retained_cells/one_feature/ci"),
        "CalibJumpQwen": (signed(dens["jump_rp1_vs_rp4_at_r1"]
                                 ["r1rp1_minus_r1rp4_paired"]["median"]),
                          "density_calibration.json qwen7_c jump_rp1_vs_rp4_at_r1/"
                          "r1rp1_minus_r1rp4_paired/median"),
        "CopyShareQwen": (pct(copy["R=1,Rp=1"]["random_draws"]["copy_share_mean"]["median"]),
                          "copy_share.json qwen7_c R=1,Rp=1 random_draws/"
                          "copy_share_mean/median"),
        "CopyShareQwenFour": (pct(copy["R=1,Rp=4"]["random_draws"]["copy_share_mean"]["median"]),
                              "copy_share.json qwen7_c R=1,Rp=4 random_draws/"
                              "copy_share_mean/median"),
        "CopyMedianQwen": (num(copy["R=1,Rp=1"]["random_draws"]
                               ["median_without_mean_copies"]["median"]),
                           "copy_share.json qwen7_c R=1,Rp=1 random_draws/"
                           "median_without_mean_copies/median"),
        "HumanSurveyCells": (count(next(v for k, v in flow["survey_side"].items()
                                        if k.startswith("survey collinearity gate"))),
                             "cell_flow_reported_gemma_rerun.json survey_side/survey collinearity gate"),
        "HumanFourDimCells": (count(next(v for k, v in flow["survey_side"].items()
                                         if k.startswith("profile uses only"))),
                              "cell_flow_reported_gemma_rerun.json survey_side/profile uses only the "
                              "four survey dimensions"),
    }
    for arm, name in (("qwen7_c", "Qwen"), ("mistral_c", "Mistral")):
        g = cc[arm]["gender_subset_planted"]["model"]
        m[f"GenderPlantOne{name}"] = (num(g["one_feature"]["point"]),
                                      f"{CEILING} arms/{arm}/gender_subset_planted/"
                                      "model/one_feature")
        m[f"GenderPlantTwo{name}"] = (num(g["two_features"]["point"]),
                                      f"{CEILING} arms/{arm}/gender_subset_planted/"
                                      "model/two_features")
    for level in ("Buddhist", "Muslim"):
        m[f"Retention{level}All"] = (
            pct(flow["arms"]["gemma_c"]["religion"][level]["matched_over_planned"]),
            f"cell_flow_reported_gemma_rerun.json arms/gemma_c/religion/{level}/matched_over_planned")
    m.update(review_macros(rows))
    lines =[f"\\newcommand{{\\{k}}}{{{v}}}  % {src}" for k, (v, src) in m.items()]
    (GEN / "numbers_tmlr.tex").write_text(
        "% Generated by scripts/build_paper_tmlr.py. Do not edit.\n"
        + "\n".join(lines) + "\n")


def table_models(rows):
    iv = load(INTERVALS)["arms"]
    body = [
        f"% widened: {INTERVALS} arms/<arm>/gap_human_minus_model/widened",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"& \multicolumn{2}{c}{identity budget} & \multicolumn{2}{c}{gap} & "
        r"\multicolumn{2}{c}{planted reading} & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"model & model & respondents & measured & widened & one & two & readout \\",
        r"\midrule",
    ]
    for r in rows:
        body.append(
            f"{r['label']} & {num(r['model']['point'])} & {num(r['human']['point'])} & "
            f"{signed(r['gap']['point'])} & & "
            f"{num(r['one']['point'])} & {num(r['two']['point'])} & "
            f"{num(r['readout']['point']) if r['readout'] else '--'} \\\\")
        body.append(f" & {small(r['model']['ci'])} & {small(r['human']['ci'])} & "
                    f"{small(r['gap']['ci'], signed)} & "
                    f"{small(iv[r['arm']]['gap_human_minus_model']['widened'], signed)} & & & \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_models.tex").write_text("\n".join(body) + "\n")


def table_planted(rows):
    """Planted readings on both sides with their intervals, the two-feature
    plant's clip rates, and the de-attenuated gap on both constructions."""
    cc = load(CEILING)["arms"]
    body = [
        f"% planted_blend*.json plants/shared; clip rates as clip_rates(); de-attenuated "
        f"gap {CEILING} deattenuated_gap/<exact|shared>/{DEATT}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{planted reading} & two-feature & "
        r"\multicolumn{2}{c}{de-attenuated gap} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}",
        r"model & side & one feature & two features & clip rate & "
        r"known baseline & shared \\",
        r"\midrule",
    ]
    for i, r in enumerate(rows):
        d = cc.get(r["arm"], {}).get("deattenuated_gap")
        dg = [d[f"{v}/{DEATT}"]["deattenuated"] if d else None for v in ("exact", "shared")]
        body += [
            f"{r['label']} & model & {num(r['one']['point'])} & {num(r['two']['point'])} & "
            f"{pct(r['clip_m'])} & "
            + " & ".join(signed(g["point"]) if g else "--" for g in dg) + r" \\",
            f" & & {small(r['one']['ci'])} & {small(r['two']['ci'])} & & "
            + " & ".join(small(g["ci"], signed) if g else "" for g in dg) + r" \\",
            f" & respondents & {num(r['one_h']['point']) if r['one_h'] else '--'} & "
            f"{num(r['two_h']['point']) if r['two_h'] else '--'} & "
            f"{pct(r['clip_h'])} & & \\\\",
            f" & & {small(r['one_h']['ci']) if r['one_h'] else ''} & "
            f"{small(r['two_h']['ci']) if r['two_h'] else ''} & & & \\\\",
        ]
        if i < len(rows) - 1:
            body.append(r"\addlinespace")
    body += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_planted.tex").write_text("\n".join(body) + "\n")


def table_robust():
    def row(check, what, point, interval, fmt=num):
        return f"{check} & {what} & {fmt(point)} {ci(interval, fmt)} \\\\"

    ro = readout("gemma_c")
    iv = load("iv_crosscheck_gemma_c_rerun.json")
    order = dig(load("feature_order_gemma_c_rerun.json"), "order_effect", "leave-3-out",
                "paired_difference")
    mixture = dig(load("mixture_baseline_gemma_c_rerun.json"), "gap", "mixture")
    stacked = dig(load("stacked_eiv_gemma_c_rerun.json"), "estimates", "shared_baseline",
                  "gap_human_minus_model")
    strat = dig(load("stratified_gap_gemma_c_rerun.json"), "by_dimension", "religion",
                "post_stratified")
    halves = load("common_item_basis_4arms_gemma_rerun.json")["arms"]["gemma_c"]["split_half"]
    head = dig(load("depth2_snr_gemma_c_rerun.json"), *L3)
    sens = load("sensitivity_grid_gemma_rerun.json")["arms"]
    cc = load(CEILING)
    rows = [
        row("headline", "gap", head["gap_human_minus_model"]["point"],
            head["gap_human_minus_model"]["ci"], signed),
        row("label-probability readout", "model budget", ro["point"], ro["ci"]),
        row("instrumental variable", "model budget", iv["averaged"]["budget"],
            iv["intervals"]["budget"]["ci"]),
        row("one fit pooled across cells", "gap", stacked["point"], stacked["ci"], signed),
        row("features named in reverse order", "change in budget",
            order["point"], order["ci"], signed),
        row("baseline: mix of single-feature answers", "gap", mixture["point"], mixture["ci"], signed),
        row("reweighted by religion", "gap", strat["point"], strat["ci"], signed),
    ]
    for key in ("K >= 5", next(k for k in sens["gemma_c"] if k.startswith("survey Kish"))):
        g = sens["gemma_c"][key]["gap_human_minus_model"]
        label = ("questions with at least 5 options" if key == "K >= 5"
                 else gte(key))
        rows.append(row(label, "gap", g["point"], g["ci"], signed))
    for half, name in (("half_a", "first"), ("half_b", "second")):
        g = halves[half]["leave_3_out"]["gap_human_minus_model"]
        rows.append(row(f"{name} half of the questions", "gap", g["point"],
                        g["ci"], signed))
    for label, f in (("Gemma 2 9B, completion prompt", "depth2_snr_gemma_b_pop24_cal.json"),
                     ("Mistral 7B, completion prompt", "depth2_snr_mistral_b.json")):
        g = dig(load(f), *L3)["gap_human_minus_model"]
        rows.append(row(label, "gap", g["point"], g["ci"], signed))
    for key in sorted(k for k in sens["qwen7_c"]
                      if k.startswith("collinearity") and k.endswith("both sides")):
        g = sens["qwen7_c"][key]["gap_human_minus_model"]
        cut = key.split(",")[0].replace("collinearity", "collinearity cutoff")
        rows.append(row(f"Qwen 2.5 7B, {cut}", "gap", g["point"], g["ci"], signed))
    floor = cc["_clr_floors"]["primary"]
    for label, arm in (("Qwen 2.5 7B", "qwen7_c"), ("Mistral 7B", "mistral_c")):
        g = cc["arms"][arm]["gap"][f"clr_{floor:g}"]
        rows.append(row(f"{label}, log-ratio (floor {floor:g})", "gap", g["point"],
                        g["ci"], signed))
    body = [r"\begin{tabular}{llc}", r"\toprule",
            r"check & quantity & estimate \\", r"\midrule", *rows,
            r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_robust.tex").write_text("\n".join(body) + "\n")


def figure_example():
    """The worked-example cell as shifts from the baseline, model and survey:
    the two single-feature shifts, the intersection's, and their sum marked.
    Panels keep their own scales; the caption says so."""
    d = load("example_cell.json")
    opts = ["improve", "same", "worsen", "don't know"]
    names = {"religion=Hindu": "Hindu", "gender=Woman": "women"}
    a, b = (names[f] for f in d["features"])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    x = np.arange(len(opts))
    w = 0.26
    for ax, side, title in ((axes[0], "model", "Gemma 2 9B"),
                            (axes[1], "survey", "respondents")):
        s = d[side]
        p0 = np.array(s["baseline"]["p"])
        sa = np.array(s["single_a"]["p"]) - p0
        sb = np.array(s["single_b"]["p"]) - p0
        sab = np.array(s["pair"]["p"]) - p0
        ax.bar(x - w, sa, w, color="#c0504d", label=a)
        ax.bar(x, sb, w, color="#3b6ea8", label=b)
        ax.bar(x + w, sab, w, color="#333333", label=f"{a} {b}")
        ax.plot(x + w, sa + sb, "x", color="#e0a030", ms=7, mew=2,
                label=f"{a} + {b}")
        ax.axhline(0, color="grey", lw=0.5)
        got = decompose(sab, sa, sb)
        title = (f"{title}\n$\\alpha$ = {got[0]:.2f}, $\\beta$ = {got[1]:+.2f}, "
                 f"budget {got[0] + got[1]:.2f}")
        ax.set_xticks(x)
        ax.set_xticklabels(opts, fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, fontsize=8.5)
    axes[0].set_ylabel("shift from baseline", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 3, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               fontsize=7, ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(FIG / "example.pdf", metadata=PDF_META)
    plt.close(fig)


def figure_density():
    """First column: one generation for every profile, intersections included,
    the design of the source study. Then intersections at four generations and
    the baseline and single-feature profiles at 1 to 24."""
    grid = load("generation_factorial_gemma_c_rerun.json")["arms"]["gemma_c"]["grid"]
    keys = ["R=1,Rp=1"] + [f"R={x},Rp=4" for x in (1, 2, 4, 8, 24)]
    labels = ["1\n(all)", "1", "2", "4", "8", "24"]
    xs = [0, 1.4, 2.4, 3.4, 4.4, 5.4]
    cells = [grid[k] for k in keys]
    one = [c["calibration"]["shared"]["collapse_recovered"] for c in cells]
    two = [c["calibration"]["shared"]["additive_recovered"] for c in cells]
    obs = [c["budget_naive"]["point"] for c in cells]
    err = [[c["budget_naive"]["point"] - c["budget_naive"]["ci"][0] for c in cells],
           [c["budget_naive"]["ci"][1] - c["budget_naive"]["point"] for c in cells]]

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.axvspan(-0.5, 0.7, color="#eeeeee", lw=0)
    for sl, style in ((slice(0, 1), "none"), (slice(1, None), "--")):
        ax.plot(xs[sl], two[sl], marker="s", ls=style, color="#3b6ea8",
                label="planted two-feature model" if sl.start else None)
        ax.plot(xs[sl], one[sl], marker="o", ls=style, color="#c0504d",
                label="planted one-feature model" if sl.start else None)
    ax.errorbar(xs[:1], obs[:1], yerr=[e[:1] for e in err], fmt="D",
                color="black", capsize=3)
    ax.errorbar(xs[1:], obs[1:], yerr=[e[1:] for e in err], fmt="D-",
                color="black", capsize=3, label="Gemma 2 9B, observed")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, 5.9)
    ax.set_xlabel("generations per baseline and single-feature profile")
    ax.set_ylabel("identity budget")
    ax.axhline(1, color="grey", lw=0.5)
    ax.axhline(2, color="grey", lw=0.5)
    ax.set_ylim(0.5, 2.1)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.2, 1.0),
              frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "density.pdf", metadata=PDF_META)
    plt.close(fig)


def figure_models(rows):
    fig, ax = plt.subplots(figsize=(6.2, 0.45 * len(rows) + 0.6))
    for i, r in enumerate(reversed(rows)):
        y = i
        m, h = r["model"], r["human"]
        ax.errorbar(m["point"], y + 0.12, xerr=[[m["point"] - m["ci"][0]],
                    [m["ci"][1] - m["point"]]], fmt="o", color="black", capsize=3)
        ax.errorbar(h["point"], y - 0.12, xerr=[[h["point"] - h["ci"][0]],
                    [h["ci"][1] - h["point"]]], fmt="D", mfc="white",
                    color="#555555", capsize=3)
        for v, c in ((r["one"]["point"], "#c0504d"), (r["two"]["point"], "#3b6ea8")):
            ax.plot([v, v], [y - 0.3, y + 0.3], color=c, lw=2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in reversed(rows)])
    ax.set_xlabel("identity budget")
    ax.set_xlim(0.6, 2.1)
    ax.plot([], [], "o", color="black", label="model")
    ax.plot([], [], "D", mfc="white", color="#555555", label="respondents")
    ax.plot([], [], color="#c0504d", lw=2, label="planted one-feature")
    ax.plot([], [], color="#3b6ea8", lw=2, label="planted two-feature")
    ax.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "models.pdf", metadata=PDF_META)
    plt.close(fig)


def figure_cells(rows):
    """Per-cell budgets on each model's headline cells, and the respondents' on
    the primary model's. Values outside the range are drawn in the edge bins."""
    lo, hi = -2, 5
    bins = np.linspace(lo, hi, 57)
    panels = [(r["label"], headline_cells(r["cells_csv"])[0], "black") for r in rows]
    panels.append(("respondents", headline_cells(rows[0]["cells_csv"])[1], "#555555"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(5.4, 0.8 * len(panels) + 0.6),
                             sharex=True)
    for ax, (label, v, colour) in zip(axes, panels):
        ax.hist(np.clip(v, lo, hi), bins=bins, color=colour, alpha=0.7)
        ax.axvline(np.median(v), color="#c0504d", lw=1)
        for x in (1, 2):
            ax.axvline(x, color="grey", lw=0.5, ls=":")
        ax.set_yticks([])
        ax.text(0.99, 0.85, f"{label} ({count(len(v))} cells)", transform=ax.transAxes,
                ha="right", va="top", fontsize=7)
    axes[-1].set_xlabel(f"per-cell identity budget (clipped to [{lo}, {hi}]; "
                        f"median in red)")
    axes[-1].set_xlim(lo, hi)
    fig.tight_layout(h_pad=0.2)
    fig.savefig(FIG / "cells.pdf", metadata=PDF_META)
    plt.close(fig)


def table_arms():
    """Every run: generations per profile, the two signal-to-noise figures, the
    planted readings where they exist, and what became of the run."""
    runs = [
        ("Gemma 2 9B", "chat", "depth2_snr_gemma_c_rerun.json",
         "planted_blend_gemma_c_rerun.json", "reported"),
        ("Gemma 2 27B", "chat", "depth2_snr_gemma27_c_rerun.json",
         "planted_blend_gemma27_c_rerun.json", "reported"),
        ("Mistral 7B", "chat", "depth2_snr_mistral_c_rerun.json",
         "planted_blend_mistral_c.json", "reported"),
        ("Mistral Small 24B", "chat", "depth2_snr_mistral24_c.json",
         "planted_blend_mistral24_c.json", "reported"),
        ("Qwen 2.5 7B", "chat", "depth2_snr_qwen7_c_rerun.json",
         "planted_blend_qwen7_c.json", "reported"),
        ("Qwen 2.5 32B", "chat", "depth2_snr_qwen32_c.json",
         "planted_blend_qwen32_c.json", "reported"),
        ("Gemma 2 9B", "completion", "depth2_snr_gemma_b_pop24_cal.json",
         "planted_blend_gemma_b.json", "robustness (prompt format)"),
        ("Mistral 7B", "completion", "depth2_snr_mistral_b.json",
         "planted_blend_mistral_b.json", "robustness (prompt format)"),
        ("Gemma 2 9B base", "completion", "google_gemma-2-9b", None,
         "not measurable at density bought"),
        ("Mistral 7B base", "completion", "mistralai_Mistral-7B-v0.3", None,
         "not measurable at density bought"),
        ("Llama 3.1 8B", "chat", "depth2_snr_llama8_c.json", None,
         "stopped after first purchase"),
    ]
    # The base checkpoints never reached depth 2 at the density the others did,
    # so no depth2_snr artefact exists for them; the cost model's per-arm
    # figures are the only committed SNRs, on a different estimator.
    cost = load("remedy_cost_gemma27.json")
    body = [f"% SNRs: depth2_snr*.json tracer_snr/pair_snr_now; base checkpoints "
            f"remedy_cost_gemma27.json results/<slug> tracer_snr_corrected_median, "
            f"pair_snr_corrected_median; planted: planted_blend*.json plants/shared; "
            f"generations bought: planted_blend*.json _run_basis (Llama: depth2_snr runs max)",
            r"\begin{tabular}{llccccc>{\raggedright\arraybackslash}p{2.1cm}}", r"\toprule",
            r"& & generations & single-feature & intersection & "
            r"\multicolumn{2}{c}{planted reading} & \\",
            r"\cmidrule(lr){6-7}",
            r"model & prompt & (0 / 1 / 2) & SNR & SNR & one & two & outcome \\",
            r"\midrule"]
    for label, prompt, f, planted, outcome in runs:
        if f.endswith(".json"):
            d = load(f)
            # Generations bought, failed parses included: the run files on disk
            # when the planted artefact was computed (its _run_basis, one arm).
            # depth2_snr's runs are parsed counts, whose maximum falls short of
            # the purchase when no cell parsed on every run (Mistral Small 24B).
            # Llama has no planted artefact and keeps that maximum.
            bought = (next(iter(load(planted)["_run_basis"].values())) if planted
                      else {k: max(v) for k, v in d["runs"].items()})
            gens = " / ".join(str(bought[k]) for k in ("depth0", "depth1", "depth2"))
            snrs = [f"{d['tracer_snr']['snr']:.2f}", f"{d['pair_snr_now']['snr']:.2f}"]
        else:
            c = cost["results"][f]
            gens = " / ".join(str(cost["_run_basis"][f][k])
                              for k in ("depth0", "depth1", "depth2"))
            snrs = [f"{x:.2f}$^\\dagger$" if x is not None else "--"
                    for x in (c["tracer_snr_corrected_median"],
                              c["pair_snr_corrected_median"])]
        if planted:
            p = load(planted)["plants"]["shared"]
            b1, b2 = p["collapse"]["model"]["budget"], p["additive"]["model"]["budget"]
            one, two = num(b1["point"]), num(b2["point"])
        else:
            one = two = "--"
        body.append(f"{label} & {prompt} & {gens} & {snrs[0]} & {snrs[1]} & "
                    f"{one} & {two} & {outcome} \\\\")
        if planted:
            body.append(f" & & & & & {small(b1['ci'])} & {small(b2['ci'])} & \\\\")
    runs_note = cost["results"]["google_gemma-2-9b"]["_pair_snr_basis_runs"]
    body += [r"\bottomrule",
             r"\multicolumn{8}{l}{\footnotesize $^\dagger$ cost-model estimator; "
             f"intersection SNR at {WORDS[runs_note]} generation.}} \\\\",
             r"\end{tabular}"]
    (GEN / "table_arms_tmlr.tex").write_text("\n".join(body) + "\n")


def table_cell_flow():
    """Planned intersection cells through each filter to the headline set, for
    the reported models in MODELS order: the Gemma reruns' file carries the four
    smaller checkpoints, its larger-checkpoint sibling the other two."""
    d = load("cell_flow_reported_gemma_rerun.json")
    d["arms"].update(load("cell_flow_reported_larger.json")["arms"])
    arms = [r[2] for r in MODELS]
    label = {a: r[0] for a in arms for r in MODELS if r[2] == a}

    def tex(k):
        k = k.replace("removed: profile carries education or income (not covered)",
                      "survey covers both dimensions").replace("removed: ", "")
        return gte(k).replace("option count matches K", "option count matches $K$")

    body = ["% cell_flow_reported_{gemma_rerun,larger}.json; survey-side steps are the arm's "
            "matching_step_split removals, applied in _matching_split_order",
            r"\begin{tabular}{l" + "c" * len(arms) + "}", r"\toprule",
            # Six models do not fit the page on one header line: family above, size below.
            " & " + " & ".join(label[a].rsplit(" ", 1)[0] for a in arms) + r" \\",
            "cells remaining after & " + " & ".join(label[a].rsplit(" ", 1)[1] for a in arms)
            + r" \\",
            r"\midrule",
            r"\multicolumn{" + str(len(arms) + 1) + r"}{l}{\emph{model side}} \\"]
    for k in d["arms"][arms[0]]["model_side"]:
        body.append(f"{tex(k)} & " + " & ".join(
            count(d["arms"][a]["model_side"][k]) for a in arms) + r" \\")
    body.append(r"\multicolumn{" + str(len(arms) + 1) + r"}{l}{\emph{survey side}} \\")
    left = {a: d["arms"][a]["matching_step_split"]["model survivors after K >= 4"]
            for a in arms}
    for k in d["arms"][arms[0]]["matching_step_split"]:
        if not k.startswith("removed: "):
            continue
        for a in arms:
            left[a] -= d["arms"][a]["matching_step_split"][k]
        body.append(f"{tex(k)} & "
                    + " & ".join(count(left[a]) for a in arms) + r" \\")
    for a in arms:
        assert left[a] == d["arms"][a]["matching_step_split"]["matched"], a
    body += [r"\midrule",
             "matched & " + " & ".join(
                 count(d["arms"][a]["matching_step_split"]["matched"]) for a in arms) + r" \\",
             "headline (\\NDefectItems{} questions dropped) & " + " & ".join(
                 count(d["arms"][a]["insert-defect items dropped (headline)"])
                 for a in arms) + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_cell_flow_tmlr.tex").write_text("\n".join(body) + "\n")


def table_independent(rows):
    """The gap on intersections whose two features are nearly independent."""
    d = independent()
    body = ["% independent_pairings.json, independent_pairings_larger.json, "
            "independent_pairings_gemma_rerun.json (Gemma chat arms)",
            r"\begin{tabular}{lcccc}", r"\toprule",
            r"model & cells & model & respondents & gap \\", r"\midrule"]
    for r in rows:
        a = d[r["arm"]]
        g = a["gap_human_minus_model"]
        body.append(f"{r['label']} & {count(a['n_cells'])} & {num(a['model_budget']['point'])} & "
                    f"{num(a['human_budget']['point'])} & {signed(g['point'])} "
                    f"{ci(g['ci'], signed)} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_independent.tex").write_text("\n".join(body) + "\n")


def table_curve(rows):
    """Planted readings over (alpha, beta), the shrunk plants and the observed
    budget, model side per model and the respondents on the primary model's
    cells. Points only; the intervals are in the artefacts."""
    def frac(x):
        return r"\tfrac{1}{2}" if x == 0.5 else f"{x:g}"

    def line(label, c, side, observed):
        p, s = c["plants"], c["shrunk"]
        zero = p["0,0"][side]["budget_counting_zero_regressands"]["point"]
        rest = [p[k][side]["budget"]["point"] for k in plants[1:]]
        shr = [s[k][side]["budget"]["point"] for k in ("1,0", "1,1")]
        return f"{label} & " + " & ".join(num(x, 2) for x in [zero, *rest, *shr, observed]) + r" \\"

    curves = {r["arm"]: load(f"planted_curve_{r['arm']}.json") for r in rows}
    first = curves[rows[0]["arm"]]
    plants = list(first["plants"])
    assert plants[0] == "0,0" and all(k in first["shrunk"] for k in ("1,0", "1,1"))
    heads = [f"$({frac(first['plants'][k]['alpha'])}, {frac(first['plants'][k]['beta'])})$"
             for k in plants]
    n = len(plants)
    body = ["% planted_curve_<arm>.json plants/<a,b>/<model|human>/budget, (0, 0) "
            "budget_counting_zero_regressands; shrunk/<1,0|1,1>; observed: MODELS budgets",
            r"\begin{tabular}{l" + "c" * (n + 3) + "}", r"\toprule",
            rf"& \multicolumn{{{n}}}{{c}}{{planted at $(\alpha, \beta)$}} & "
            r"\multicolumn{2}{c}{shrunk} & \\",
            rf"\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 2}-{n + 3}}}",
            "model & " + " & ".join(heads) + r" & $(1, 0)$ & $(1, 1)$ & observed \\",
            r"\midrule"]
    for r in rows:
        body.append(line(r["label"], curves[r["arm"]], "model", r["model"]["point"]))
    body += [r"\midrule",
             line("Respondents", first, "human", rows[0]["human"]["point"]),
             r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_curve.tex").write_text("\n".join(body) + "\n")


def table_fit_copy(rows):
    """Median R^2 observed and under the in-span plants; the per-single copy rate
    against chance, per intersection generation."""
    def points(x):
        return f"{100 * x:+.1f}"

    def fit(c, side):
        f = c["fit_quality"]
        return [f["observed"][side]["point"], f["planted"]["1,0"][side]["point"],
                f["planted"]["1,1"][side]["point"]]

    curves = {r["arm"]: load(f"planted_curve_{r['arm']}.json") for r in rows}
    body = ["% planted_curve_<arm>.json fit_quality; copy_chance_<arm>.json "
            "per_generation/rates/<per_single|chance|per_single_difference>",
            r"\begin{tabular}{lcccccc}", r"\toprule",
            r"& \multicolumn{3}{c}{median $R^2$} & \multicolumn{3}{c}{repeats a generation} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"model & observed & plant $(1, 0)$ & plant $(1, 1)$ & own single & chance & "
            r"difference (points) \\",
            r"\midrule"]
    for r in rows:
        g = load(f"copy_chance_{r['arm']}.json")["per_generation"]["rates"]
        d = g["per_single_difference"]
        body.append(f"{r['label']} & " + " & ".join(num(x, 2) for x in fit(curves[r['arm']], "model"))
                    + f" & {pct(g['per_single']['point'])} & {pct(g['chance']['point'])} & "
                    f"{points(d['point'])} {ci(d['ci'], points)} \\\\")
    body += [r"\midrule",
             "Respondents & " + " & ".join(num(x, 2) for x in fit(curves[rows[0]["arm"]], "human"))
             + r" & -- & -- & -- \\",
             r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_fit_copy.tex").write_text("\n".join(body) + "\n")


def table_saturation(rows):
    """Median shift sizes on each side, the intersection's size over the larger
    single, and the mean accuracy contrast (ii) beside the survey-nearer
    reference, both x 10^3."""
    def milli(x):
        return f"{1000 * x:+.1f}"

    body = ["% shift_accuracy_<arm>.json sizes; shift_accuracy_means_<arm>.json "
            "means/<ii|ii_reference_survey_nearer>",
            r"\begin{tabular}{lcccccccc}", r"\toprule",
            r"& \multicolumn{2}{c}{model} & \multicolumn{2}{c}{survey} & "
            r"\multicolumn{2}{c}{ratio} & "
            r"\multicolumn{2}{c}{intersection minus nearer single, $\times 10^3$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
            r"model & single & intersection & single & intersection & model & survey & "
            r"model & correct model \\",
            r"\midrule"]
    for r in rows:
        s = load(f"shift_accuracy_{r['arm']}.json")["sizes"]
        mm = load(f"shift_accuracy_means_{r['arm']}.json")["means"]
        ii = mm["ii"]
        sides = [x for side in ("model", "survey")
                 for x in (s[side]["s_A_and_s_B_median"], s[side]["s_AB"]["point"])]
        ratios = [s[side]["ratio_AB_over_max_single"]["point"] for side in ("model", "survey")]
        body.append(f"{r['label']} & " + " & ".join(num(x) for x in sides) + " & "
                    + " & ".join(num(x, 2) for x in ratios)
                    + f" & {milli(ii['point'])} {small(ii['ci'], milli)} & "
                    f"{milli(mm['ii_reference_survey_nearer']['point'])} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_saturation.tex").write_text("\n".join(body) + "\n")


def table_pairing(rows):
    """The gap by pair of dimensions, one column per model, interval below."""
    d = load("gap_by_pairing_gemma_rerun.json")["arms"]
    arms = [r["arm"] for r in rows]
    keys = list(d[arms[0]]["pairings"])
    assert all(list(d[a]["pairings"]) == keys for a in arms)

    def two(x):
        return signed(x, 2)

    times = r" $\times$ "
    body = ["% gap_by_pairing_gemma_rerun.json arms/<arm>/pairings/<pair>/gap_human_minus_model",
            r"\begin{tabular}{l" + "c" * len(arms) + "}", r"\toprule",
            # Six models do not fit the page on one header line: family above, size below.
            " & " + " & ".join(r["label"].rsplit(" ", 1)[0] for r in rows) + r" \\",
            "dimensions & " + " & ".join(r["label"].rsplit(" ", 1)[1] for r in rows) + r" \\",
            r"\midrule"]
    for i, k in enumerate(keys):
        g = [d[a]["pairings"][k]["gap_human_minus_model"] for a in arms]
        body += [f"{pairing(k, times)} & " + " & ".join(two(x["point"]) for x in g) + r" \\",
                 " & " + " & ".join(small(x["ci"], two) for x in g) + r" \\"]
        if i < len(keys) - 1:
            body.append(r"\addlinespace")
    body += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_pairing.tex").write_text("\n".join(body) + "\n")


def main():
    rows = model_rows()
    macros(rows)
    table_models(rows)
    table_planted(rows)
    table_robust()
    table_arms()
    table_cell_flow()
    table_independent(rows)
    table_curve(rows)
    table_fit_copy(rows)
    table_saturation(rows)
    table_pairing(rows)
    figure_example()
    figure_density()
    figure_models(rows)
    figure_cells(rows)


if __name__ == "__main__":
    main()
