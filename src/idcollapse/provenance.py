"""What data a committed artefact was computed on, so staleness is detectable.

THE BUG THIS EXISTS FOR

`run_depth2_snr.py` recomputes half of one calculation from the generations and
reads the other half from a committed calibration JSON. When the data behind that
JSON moves, half the calculation moves and half does not.

That happened twice on 2026-09-28. `snr_corrected.json` was written 2026-09-17,
before the depth-1 convergence purchase and before the depth-0 population
purchase, and the separation gate was read for eleven days against a
retained-signal ratio calibrated on four runs of each -- understating separation
by up to 0.0784, on a gate of 0.10. Nothing failed, because nothing was checking.
See docs/PILOT.md, "SEPARATION RESULT".

A committed artefact cannot know that new data arrived. So it records the run
counts it WAS computed on, and `scripts/check_run_basis.py` compares that against
what is on disk now. The artefact stays honest by declaring its own basis rather
than by anybody remembering to regenerate it.

WHY RUN FILES AND NOT RECORDS

The basis counts run FILES, not parsed records. The question is whether the data
under an artefact changed, and a run index appears the moment that run is
generated. Counting parsed records would make the basis drift with parse rate,
which is a different quantity and would fire on re-analysis rather than on new
data.
"""

from __future__ import annotations

import pathlib
import re

RUN_FILE = re.compile(r"^run(\d+)_(?P<order>[a-z]+)\.jsonl$")


def run_basis(arm_dir: str | pathlib.Path,
              feature_order: str = "canonical") -> dict[str, int]:
    """{"depth0": 24, "depth1": 24, "depth2": 4} for one arm directory.

    Depths with no runs are omitted rather than reported as zero, so an arm that
    was never generated at a depth reads differently from one whose runs
    vanished. Returns {} for a directory that does not exist, which is what an
    arm that was never bought looks like.
    """
    arm = pathlib.Path(arm_dir)
    out: dict[str, int] = {}
    if not arm.is_dir():
        return out
    for depth_dir in sorted(arm.glob("depth*")):
        if not depth_dir.is_dir():
            continue
        runs = set()
        for f in depth_dir.iterdir():
            m = RUN_FILE.match(f.name)
            if m and m.group("order") == feature_order:
                runs.add(int(m.group(1)))
        if runs:
            out[depth_dir.name] = len(runs)
    return out


def bases_for(gen_dir: str | pathlib.Path, slugs,
              feature_order: str = "canonical") -> dict[str, dict[str, int]]:
    """{slug: run_basis} for the arms an artefact was computed over.

    EVERY depth, deliberately, and this is not an oversight.

    A `depths=` parameter was added on 2026-10-01 to let an artefact scope its basis
    to the depths it reads, because a depth-1 analysis was being marked stale by a
    depth-2 purchase that could not have moved any of its figures, and a checker that
    cries wolf gets ignored. It was withdrawn within the hour. The first artefact it
    was used on -- instability.json, declared depth-1 only -- turned out to carry a
    per-arm `depth2` block, so the narrow declaration would have hidden a change of
    1,017 cells to 6,462 in exactly the arm that had just been bought.

    A wrong declaration is worse than no declaration, because it converts a noisy
    checker into a silent one, and the noise is cheap: regenerate the artefact and
    diff the figures. That is the whole cost, and it caught a real change here.
    """
    gen = pathlib.Path(gen_dir)
    return {s: run_basis(gen / s, feature_order) for s in sorted(slugs)}


def compare(recorded: dict, current: dict) -> list[str]:
    """Human-readable differences, empty when the recorded basis still holds.

    Arms and depths present in one side and not the other are differences too:
    an artefact computed over four arms is stale once a fifth exists, because
    whatever it says about "every arm" no longer covers them.
    """
    diffs = []
    for slug in sorted(set(recorded) | set(current)):
        r, c = recorded.get(slug), current.get(slug)
        if r is None:
            diffs.append(f"{slug}: not in the recorded basis, now on disk as {c}")
            continue
        if c is None:
            diffs.append(f"{slug}: recorded as {r}, no longer on disk")
            continue
        for depth in sorted(set(r) | set(c)):
            a, b = r.get(depth), c.get(depth)
            if a != b:
                diffs.append(f"{slug}/{depth}: computed on {a} runs, "
                             f"{b} now on disk")
    return diffs
