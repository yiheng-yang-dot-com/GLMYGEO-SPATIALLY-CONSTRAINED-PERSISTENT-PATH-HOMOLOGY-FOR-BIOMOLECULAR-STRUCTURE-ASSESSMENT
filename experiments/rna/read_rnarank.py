"""Summarize complete RNA quality files against the released model list."""

import csv, sys
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import statistics

base = Path(sys.argv[1])
out = Path(sys.argv[2])
paths = {
    Path(line.strip()).stem: base / line.strip()
    for line in (base / "CASP16_models.txt").read_text().splitlines()
    if line.strip()
}
assert len(paths) == 6680


@lru_cache(None)
def count(p):
    with p.open(errors="replace") as f:
        return len({(s[21:22], s[22:27], s[17:20]) for s in f if s.startswith("ATOM")})


def score(p, key):
    lines = [s.strip() for s in p.read_text(errors="replace").splitlines() if s.strip()]
    if len(lines) < 2:
        return
    try:
        avg = float(lines[0])
        vals = [float(v) for i, v in map(str.split, lines[1:])]
        indices = [int(i) for i, v in map(str.split, lines[1:])]
    except ValueError:
        return
    if len(vals) != count(paths[key]) or indices != list(range(1, len(vals) + 1)):
        return
    if not all(0 <= x <= 100 for x in vals + [avg]):
        return
    return avg, tuple(vals)


accepted = defaultdict(set)
for f in (base / "rnarank_predictions_16").rglob("*_plDDT.txt"):
    if any(Path(skip) in f.parents for skip in sys.argv[3:]):
        continue
    key = f.name.removesuffix("_plDDT.txt")
    if key in paths and (v := score(f, key)) is not None:
        accepted[key].add(v)
with out.open("w", newline="") as dest:
    w = csv.writer(dest)
    w.writerow(["structure_id", "predicted_lddt", "residues", "mean_local", "distinct_results"])
    for key in sorted(paths):
        vals = accepted[key]
        if len(vals) == 1:
            avg, local = next(iter(vals))
            w.writerow([key, avg, len(local), statistics.mean(local), 1])
        else:
            w.writerow([key, "", "", "", len(vals)])
print(sum(len(v) == 1 for v in accepted.values()), "accepted")
