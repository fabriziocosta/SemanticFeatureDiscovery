"""Plan unsupervised contrasts without letting one source consume the whole budget."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge

from semantic_feature_discovery.discovery import ranked_edges, sample_group
from semantic_feature_discovery.features import feature_matrix, factorize_scores

LANES = ("between_groups", "within_group", "blind_spot")
MIN_GAIN = .025  # Absolute decrease in class-balanced held-out log loss.
PATIENCE = 3


def exploratory_reserve(labels, seed):
    """Disjoint proposal, calibration and validation rows for each cluster."""
    rng = np.random.default_rng(seed)
    blocks = [[], [], []]
    for group in np.unique(labels[labels >= 0]):
        ids = rng.permutation(np.flatnonzero(labels == group))
        if len(ids) < 8:
            continue
        n = min(20, max(3, len(ids) // 4))
        blocks[0].extend(ids[2*n:])
        blocks[1].extend(ids[:n])
        blocks[2].extend(ids[n:2*n])
    return tuple(np.asarray(block, dtype=int) for block in blocks)


def _bank_matrix(features):
    x = np.nan_to_num(np.asarray(features, dtype=float), nan=0.)
    return x


def _binary_groups(labels, groups):
    a, b = groups
    return np.where(labels == a, 0, np.where(labels == b, 1, -1))


def _assign(parent, labels, x, centers):
    rows = np.flatnonzero(labels == parent)
    dist = np.sum((x[rows, None] - centers[None, :]) ** 2, axis=2)
    assigned = np.full(len(labels), -1, dtype=int)
    assigned[rows] = dist.argmin(axis=1)
    return assigned


def _local_packet(mode, parent, x, rows, y):
    groups = tuple(np.unique(y))
    centers = np.array([x[rows[y == group]].mean(axis=0) for group in groups])
    examples = []
    for j, group in enumerate(groups):
        ix = rows[y == group]
        examples.extend(sample_group(x[ix], np.array([f"row-{i}" for i in ix]),
                                     f"subgroup_{j}", centers[j], centers[1-j], per_role=1))
    return dict(mode=mode, cluster_ids=[int(parent)], subgroup_ids=[0, 1], examples=examples), centers


def plan_exploration(labels, coordinates, anchor, features, splits, *, budget, round_number, seed):
    """Return (packet, frozen calibration labels, frozen validation labels).

    The independent anchor is used for a residual split only after subtracting
    what the existing question bank linearly predicts. Both subgroup centers
    and that regression are fitted on proposal rows, never on validation rows.
    """
    prompt, screen, hold = splits
    if not len(prompt):
        return []
    prompts = labels[prompt]
    names = np.unique(prompts)
    queues = {key: [] for key in LANES}
    docs = np.array([f"row-{i}" for i in prompt])
    bank = _bank_matrix(features)
    index = {int(g): prompt[prompts == g] for g in names}

    def usable(y):
        return all(np.count_nonzero(y == g) >= 2 for g in (0, 1))

    def add(packet, y):
        if usable(y[screen]) and usable(y[hold]):
            queues[packet["mode"]].append((packet, y[screen], y[hold]))

    if len(names) >= 2:
        centers = np.stack([coordinates[index[g]].mean(axis=0) for g in names])
        means = {int(g): bank[index[g]].mean(axis=0) for g in names}
        # Prefer weakly separated neighboring boundaries. Offset the start
        # across rounds so the same nearest edge does not monopolize the queue.
        edges = ranked_edges(centers, seed=seed)
        edges.sort(key=lambda e: (float(np.linalg.norm(means[names[e[0]]] - means[names[e[1]]])),
                                  e[2], e[3]))
        # Favor the weaker half on most rounds; periodically explore the rest.
        if edges:
            split = (len(edges)+1)//2
            explore_other = round_number % 3 == 2 and split < len(edges)
            band, other = (edges[split:], edges[:split]) if explore_other else (edges[:split], edges[split:])
            turns = round_number//3 if explore_other else round_number - round_number//3
            offset = turns % len(band)
            edges = band[offset:] + band[:offset] + other
        for a, b, rank, distance in edges:
            group_ids = [int(names[a]), int(names[b])]
            examples = []
            for i, j in ((a, b), (b, a)):
                sel = prompts == names[i]
                examples.extend(sample_group(coordinates[prompt[sel]], docs[sel], f"cluster_{names[i]}",
                                             centers[i], centers[j], per_role=1))
            add(dict(mode="between_groups", cluster_ids=group_ids, examples=examples,
                     mst_rank=rank, distance=distance), _binary_groups(labels, group_ids))

    residual = None
    if bank.shape[1] and np.ptp(bank[prompt], axis=0).max() > 1e-8:
        fit = Ridge(alpha=1.).fit(bank[prompt], anchor[prompt])
        residual = anchor - fit.predict(bank)
    parents = sorted(index, key=lambda g: (-len(index[g]), g))
    if parents:
        offset = round_number % len(parents)
        parents = parents[offset:] + parents[:offset]
    for parent in parents:
        rows = index[parent]
        if len(rows) < 8:
            continue
        for mode, x in (("within_group", coordinates), ("blind_spot", residual)):
            if len(queues[mode]) >= budget:
                continue
            if x is None or np.unique(x[rows], axis=0).shape[0] < 2:
                continue
            # Normalize the local scale to avoid tiny floating-point distances.
            local = x[rows] - x[rows].mean(axis=0)
            scale = np.linalg.norm(local)
            if scale < 1e-8:
                continue
            y = KMeans(n_clusters=2, n_init=5, random_state=seed).fit_predict(local/scale)
            if min(np.bincount(y, minlength=2)) < 4:
                continue
            packet, centers = _local_packet(mode, parent, x, rows, y)
            add(packet, _assign(parent, labels, x, centers))

    # At budgets below three, rotate the lane that gets first refusal. Above
    # three, round-robin without reusing a packet within the round.
    order = LANES
    if budget < len(LANES):
        offset = round_number % len(LANES)
        order = LANES[offset:] + LANES[:offset]
    result = []
    while len(result) < budget and any(queues.values()):
        for lane in order:
            if queues[lane] and len(result) < budget:
                result.append(queues[lane].pop(0))
    return result


def _loss(y, probability):
    p = np.clip(probability, 1e-6, 1-1e-6)
    return float((np.mean(-np.log(1-p[y == 0])) + np.mean(-np.log(p[y == 1]))) / 2)


def _predict(train, y, test):
    if not train.shape[1]:
        return np.full(len(test), .5)
    return LogisticRegression(C=1., class_weight="balanced").fit(train, y).predict_proba(test)[:, 1]


def validate_increment(screen_scores, held_scores, contrast, question, bank,
                       *, min_gain=MIN_GAIN, min_evidence=.4):
    """Test a question against the full retained bank on one frozen contrast.

    Compare on identical assessable rows for both models and fit both models on
    calibration rows only. The new predictor is conditional support, never
    missing evidence or applicability. Require support on both sides.
    """
    s, h = contrast
    sa, sy, _ = factorize_scores(screen_scores[:, question])
    ha, hy, _ = factorize_scores(held_scores[:, question])
    sm = (s >= 0) & (sa >= .5) & np.isfinite(sy)
    hm = (h >= 0) & (ha >= .5) & np.isfinite(hy)
    if any(int((mask & (y == k)).sum()) < max(2, min_evidence * int((y == k).sum()))
           for y, mask in ((s, sm), (h, hm)) for k in (0, 1)):
        return {"accepted": False, "reason": "Too little assessable evidence on both sides"}
    if len(bank):
        prior_app, prior_yes, _ = factorize_scores(screen_scores[:, bank])
        for a, v in zip(prior_app.T, prior_yes.T):
            overlap = sm & (a >= .5) & np.isfinite(v)
            if overlap.sum() < max(4, .9 * sm.sum()):
                continue
            left, right = sy[overlap], v[overlap]
            if left.std() > 1e-8 and right.std() > 1e-8 and abs(np.corrcoef(left, right)[0, 1]) >= .985:
                return {"accepted": False, "reason": "Duplicates a retained answer"}
    # NaN baseline answers are encoded separately from a confident No using
    # the applicability channel. Do not add this candidate's applicability.
    x = _bank_matrix(feature_matrix(screen_scores[sm][:, bank, :]))
    v = _bank_matrix(feature_matrix(held_scores[hm][:, bank, :]))
    y, z = s[sm], h[hm]
    u, w = sy[sm], hy[hm]
    gap = lambda a, b: float(a[b == 1].mean() - a[b == 0].mean())
    delta, check = gap(u, y), gap(w, z)
    old = _loss(z, _predict(x, y, v))
    new = _loss(z, _predict(np.column_stack((x, u)), y, np.column_stack((v, w))))
    gain = old - new
    accepted = gain >= min_gain and abs(delta) >= .10 and abs(check) >= .10 and delta*check > 0
    return dict(accepted=accepted, gain=gain, baseline_loss=old, candidate_loss=new,
                assessed=int(hm.sum()), held=int((h >= 0).sum()),
                reason="Replicated incremental gain" if accepted else "No replicated incremental gain")


def evaluate_candidates(screen_scores, held_scores, plans, origins, existing):
    """Evaluate generation-order candidates, conditioning on earlier survivors."""
    chosen = list(existing)
    reports = {}
    for q, sources in origins.items():
        options = []
        for i in sources:
            packet, screen, hold = plans[i]
            report = validate_increment(screen_scores, held_scores, (screen, hold), q, chosen)
            options.append({**report, "lane": packet["mode"], "packet": i})
        if options:
            result = max(options, key=lambda r: (r["accepted"], r.get("gain", -float("inf"))))
            reports[q] = result
            if result["accepted"]:
                chosen.append(q)
    return reports
