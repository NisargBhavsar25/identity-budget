#!/usr/bin/env python
"""The worked-example cell's answer distributions, model and survey.

Run:  python scripts/run_example_cell.py --out results/pilot/example_cell.json

Descriptive, for the setup section's figure: the baseline, the two
single-feature profiles and the intersection, on Gemma 2 9B (its rerun
generations, means over runs) and on the survey (weighted shares, with Kish
effective n). The cell is build_paper_numbers.EXAMPLE_CELL, the one the text
already works through. Aggregates only. Append-only: refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from build_paper_numbers import EXAMPLE_CELL  # noqa: E402
from planted_replay import ARMS  # noqa: E402
from run_depth2_snr import means_and_vars  # noqa: E402
from run_planted_additive import human_side  # noqa: E402

ARM = "gemma_c"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    if out.exists():
        raise SystemExit(f"REFUSING to overwrite {out} (append-only)")
    key, item = EXAMPLE_CELL
    a, b = key.split("|")
    cfg = yaml.safe_load(open("configs/pilot.yaml"))
    mv = means_and_vars(ARMS[ARM][0])
    pop0 = {i: v for (_k, i), v in mv[0].items()}
    hpop, h1, h2 = human_side(cfg)
    skey = "|".join(sorted((a, b)))
    q = next(x for x in json.load(open("results/pilot/question_set.json"))["items"]
             if x["var"] == item)

    def model(v):
        return {"p": [float(x) for x in v[0]], "runs": int(v[2])}

    def survey(v):
        return {"p": [float(x) for x in v[0]], "n_eff": float(v[1])}

    doc = {"_purpose": "worked-example figure (setup section); descriptive",
           "arm": ARM, "slug": ARMS[ARM][0], "profile_key": key, "item": item,
           "question": q["question"], "options": q["options"],
           "features": [a, b],
           "model": {"baseline": model(pop0[item]),
                     "single_a": model(mv[1][(a, item)]),
                     "single_b": model(mv[1][(b, item)]),
                     "pair": model(mv[2][(key, item)])},
           "survey": {"baseline": survey(hpop[item]),
                      "single_a": survey(h1[(a, item)]),
                      "single_b": survey(h1[(b, item)]),
                      "pair": survey(h2[(skey, item)])}}
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
