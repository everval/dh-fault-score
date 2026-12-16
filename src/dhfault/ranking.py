"""The two-tier ranking of observation windows."""

import numpy as np
import pandas as pd

#: Time scale (days) of the proximity weight in the joint evidence, as in the paper.
TIME_SCALE = 7.0


def joint_evidence(a, b, time_scale=TIME_SCALE):
    """
    Proximity-weighted joint evidence of two channels of one window.

    With d_i and d'_j the unfavourable (negative) contributions of the two
    channels at days t_i and t'_j,

        P_h = sum_i sum_j |d_i| |d'_j| exp(-|t_i - t'_j| / time_scale).

    A fall in delta_t and a rise in flow caused by the same fault appear at
    about the same time, whereas unfavourable changes weeks or months apart,
    such as a seasonal fall in delta_t in spring and a rise in flow in
    autumn, need not be related. With the paper's time scale of 7 days, the
    weight is 1 for changes on the same day, 0.37 a week apart and about
    0.01 a month apart.

    Parameters
    ----------
    a, b : array-like of float
        Per-day decision scores of the two channels over the same days (see
        ``decision_scores``); the position in the array is the day.
    time_scale : float or None
        Time scale in days of the weight. None drops the weight, so that
        P_h = |sum of unfavourable contributions in a|
              * |sum of unfavourable contributions in b|,
        the rule of version 0.1.0.

    Returns
    -------
    float
        P_h >= 0; 0 if either channel has no unfavourable contribution.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("the two channels must cover the same days")
    if time_scale is not None and not time_scale > 0:
        raise ValueError("time_scale must be positive or None")
    i, j = np.flatnonzero(a < 0), np.flatnonzero(b < 0)
    if not len(i) or not len(j):
        return 0.0
    w = 1.0 if time_scale is None else np.exp(-np.abs(i[:, None] - j[None, :]) / time_scale)
    return float((a[i][:, None] * b[j][None, :] * w).sum())


def rank_windows(scores, channels=("delta_t", "flow"), *, time_scale=TIME_SCALE):
    """
    Rank observation windows by their evidence of fault-like behaviour.

    Windows with unfavourable (negative) contributions in both channels form
    tier 1 and are ranked by the joint evidence P_h (see ``joint_evidence``),
    which multiplies the evidence of every pair of unfavourable changes in
    the two channels and weights each pair by how close in time its two
    changes are, largest first. All other windows form tier 2 and are ranked
    by the summed score S_h, the sum of all contributions of both channels,
    most negative first.

    Parameters
    ----------
    scores : dict
        scores[window][channel] -> per-day decision scores (see
        ``decision_scores``), or a mapping of window -> ``WindowResult``.
    channels : pair of str
        The two channels to combine.
    time_scale : float or None
        Time scale in days of the proximity weight (paper: 7). None ranks
        tier 1 by the unweighted product of the channels' unfavourable
        evidence, as in version 0.1.0. Tier membership does not depend on it.

    Returns
    -------
    pd.DataFrame
        One row per window, in rank order, with columns rank, window, tier,
        joint_evidence (P_h, 0 outside tier 1), summed_score (S_h) and the
        total score of each channel.
    """
    scores = {w: getattr(s, "scores", s) for w, s in scores.items()}
    windows = list(scores)
    a, b = channels
    total = {c: np.array([scores[w][c].sum() for w in windows]) for c in channels}
    joint = np.array([joint_evidence(scores[w][a], scores[w][b], time_scale) for w in windows])
    summed = sum(total.values())
    tier = np.where(joint > 0, 1, 2)

    table = pd.DataFrame({"window": windows, "tier": tier, "joint_evidence": joint, "summed_score": summed,
                          **{f"score_{c}": total[c] for c in channels}})
    # Tier 1 by descending P_h, then tier 2 by ascending S_h; ties keep the input order.
    order = np.lexsort((np.arange(len(windows)), np.where(tier == 1, -joint, summed), tier))
    table = table.iloc[order].reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table
