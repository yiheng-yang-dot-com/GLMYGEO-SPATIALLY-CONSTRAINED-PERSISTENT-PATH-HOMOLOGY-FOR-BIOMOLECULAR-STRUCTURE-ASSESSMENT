"""Pose diversity for docking. Fit each radius using inner validation predictions."""

import numpy as np

RADII = (0.0, 2.5, 4.0, 5.5, 7.5, 10.0, 13.0)


def diversify_order(sids, scores, sim_pack, r_div):
    """Rank #1 is ALWAYS highest score (Top-1 unchanged).
    Ranks #2..#k greedily pick highest-scoring pose with DNA-pose RMSD >= r_div
    from already-picked top poses; remaining poses appended in score order."""
    order = list(np.argsort(-scores))
    if r_div <= 0.0:
        return order
    smap = {s: i for i, s in enumerate(sim_pack["sids"])}
    idx = [smap.get(s, -1) for s in sids]
    if any(i < 0 for i in idx):
        raise ValueError("Missing pose in similarity matrix")
    R = sim_pack["R_dna"][np.ix_(idx, idx)]
    picked = []
    deferred = []
    for pos in order:
        if len(picked) < 12 and any(R[pos, p] < r_div for p in picked):
            deferred.append(pos)
        else:
            picked.append(pos)
    return picked + deferred


def choose_radius(groups):
    """Each item contains IDs, predicted scores, DNA distances and inner labels."""
    scores = dict.fromkeys(RADII, 0.0)
    for ids, predictions, sim_pack, rmsd in groups:
        for radius in RADII:
            order = diversify_order(ids, predictions, sim_pack, radius)
            hit = rmsd[order[:10]] <= 10.0
            scores[radius] += float(hit.any()) + 0.5 * float(hit[:5].any())
    return max(RADII, key=scores.get), scores
