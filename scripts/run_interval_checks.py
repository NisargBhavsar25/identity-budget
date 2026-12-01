#!/usr/bin/env python
"""Table 1's intervals beside a t-based and a paraphrase-widened companion.

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: work for the second review of
the rewrite (2026-11-26, night)", block F6, third bullet. Descriptive.

For every interval Table 1 prints (model budget, respondents' budget, gap; six
arms), read from the artefact build_paper_tmlr.MODELS names (imported, so the
mapping follows the builder when the Gemma rerun repoints it):

  percentile   the committed stem-clustered percentile interval, as printed;
  t            point +/- t(0.975, n_stems - 1) x the artefact's bootstrap SE;
  widened      the percentile interval's half-widths scaled about the point by
               the paraphrase factor, build_paper_numbers._inflation_factor on
               results/pilot/paraphrase_variance.json (the source of
               \\ParaphraseSEInflationClustered, printed there to two places),
               applied by build_paper_numbers._inflate, both imported.

Every artefact carries its SE, so none is derived here. Append-only: refuses to
overwrite --out.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from build_paper_numbers import _inflate, _inflation_factor  # noqa: E402
from build_paper_tmlr import MODELS, PILOT, dig, load  # noqa: E402

OUT = pathlib.Path("results/pilot/interval_checks.json")
PARAPHRASE = "paraphrase_variance.json"
QUANTITIES = ("model_budget", "human_budget", "gap_human_minus_model")


def t_interval(point: float, se: float, n_clusters: int) -> list[float]:
    t = float(stats.t.ppf(0.975, n_clusters - 1))
    return [point - t * se, point + t * se]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only).")
        return 1
    factor = _inflation_factor({"paraphrase_variance": load(PARAPHRASE)})
    out = {"_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: work for the second "
                              "review of the rewrite (2026-11-26, night)', F6"),
           "_paraphrase_factor": {"value": factor,
                                  "source": f"{PILOT.name}/{PARAPHRASE} "
                                            "components/budget, sqrt(1 + paraphrase "
                                            "/ (decoder + stem))",
                                  "macro": "\\ParaphraseSEInflationClustered"},
           "_t_interval": "point +/- t(0.975, n_stems - 1) x se, se as the artefact "
                          "records it (bootstrap SD of the statistic)",
           "arms": {}}
    for label, _family, arm, basis, path, _planted, _cells in MODELS:
        b = dig(load(basis), *path)
        res = {"_label": label, "_source": f"{basis}: {'/'.join(path) or '(top)'}"}
        for q in QUANTITIES:
            s = b[q]
            n_stems = int(s["n_stems"])
            tq = float(stats.t.ppf(0.975, n_stems - 1))
            res[q] = {"point": s["point"], "se": s["se"], "n_stems": n_stems,
                      "t_quantile": tq,
                      "percentile": list(s["ci"]),
                      "t": t_interval(s["point"], s["se"], n_stems),
                      "widened": _inflate(s["point"], s["ci"], factor),
                      "percentile_half_width": (s["ci"][1] - s["ci"][0]) / 2,
                      "t_half_width": tq * s["se"]}
            r = res[q]
            print(f"{arm:12s} {q:22s} {r['point']:+.3f}  pct [{r['percentile'][0]:+.3f}, "
                  f"{r['percentile'][1]:+.3f}]  t [{r['t'][0]:+.3f}, {r['t'][1]:+.3f}]  "
                  f"widened [{r['widened'][0]:+.3f}, {r['widened'][1]:+.3f}]")
        out["arms"][arm] = res
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"factor {factor:.4f}\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
