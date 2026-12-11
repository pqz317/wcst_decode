"""
Do trial outcomes move pre-stimulus activity along feature X's preference and confidence axes the
way the Belief state model's beliefs move? Implements claude_notes/Mean-difference belief axes for
update projections proposal.md, replacing the decoder axes of pref_conf_projection_updates.py.

For each (session, feature X), every trial goes at random to the axis or the test half, stratified
by choice x outcome x partition. From the axis half, per time bin:

    pref = mean x | High X  -  mean x | High Not X
    conf = mean x | High    -  mean x | Low           (High = High X or High Not X)

Each chose-X test trial t contributes dx_t = x_{t+1} - x_t, whatever half t + 1 is in, projected per
bin and averaged over bins. When t + 1 is an axis trial this leaks; the white-noise runs measure
how much.

--split pair instead draws half of each chose-X cell (outcome x partition) as test trials t,
reserves t and t + 1, and puts every other trial, not-X trials included, in the axis. No trial is
then in both the axis and a test change.

Hypotheses, as within-(session, feature) contrasts of chose-X cells signed to predict > 0, tested
by sign flips per (session, feature):

    conf_cor:         cor/Low - cor/High
    conf_inc:         inc/Low - inc/High
    pref_cor:         cor/Low - cor/High X
    pref_inc:         inc/High Not X - inc/High X
    pref_cor_not_x:   cor/Low - cor/High Not X
    pref_inc_low:     inc/Low - inc/High X

--frs_source white_noise replaces the firing rates with N(0, 1) of each session's real
(trials x units x bins) shape, seeded by --noise_seed. The split depends only on --train_test_seed,
so it's identical to the neural run's.

--sig_units restricts each feature's pref axis to its {pref}_99th_no_cond_window_filter_drift units
and its conf axis to its {conf}_99th_no_cond_window_filter_drift units, the sets the old decoder
axes used. A (session, feature) with no such units for an axis is left out of that axis's stats.

One process does both monkeys; no slurm launcher is needed.
"""

import os
import copy
import argparse
import numpy as np
import pandas as pd

import utils.behavioral_utils as behavioral_utils
import utils.stats_utils as stats_utils
from constants.behavioral_constants import *
from constants.decoding_constants import *
from scripts.pseudo_decoding.belief_partitions.belief_partition_configs import BeliefPartitionConfigs, add_defaults_to_parser
import scripts.pseudo_decoding.belief_partitions.belief_partitions_io as belief_partitions_io
from scripts.pseudo_decoding.belief_partitions.stim_belief_vector_alignment import get_feat_to_sessions, load_session_frs
from scripts.pseudo_decoding.belief_partitions.prior_dependent_updates import load_beh, PRE_STIM_RANGE

MODE = "mean_diff_updates"
OUTPUT_PATH = "/data/patrick_res/mean_diff_update_projections"

FRS_SOURCES = ["neural", "white_noise"]

OUTCOMES = {"Correct": "cor", "Incorrect": "inc"}
PARTITIONS = ["Low", "High X", "High Not X"]
AXES = ["pref", "conf"]
SIG_UNIT_LEVEL = "{axis}_99th_no_cond_window_filter_drift"

# strata of the split, as (chose X, outcome, partition); the index seeds each stratum's draw
STRATA = [(c, o, p) for c in [True, False] for o in ["cor", "inc"] for p in PARTITIONS]

PREF_CELLS = [f"{o}/{p}" for o in ["cor", "inc"] for p in PARTITIONS]
CONF_CELLS = [f"{o}/{c}" for o in ["cor", "inc"] for c in ["Low", "High"]]
# conf's High split back into High X and High Not X, summarized on the conf axis too; last, so the
# pooled cells' sign-flip draws are as before they were added
CONF_SPLIT_HIGH_CELLS = [f"{o}/{p}" for o in ["cor", "inc"] for p in ["High X", "High Not X"]]
AXIS_CELLS = {"pref": PREF_CELLS, "conf": CONF_CELLS + CONF_SPLIT_HIGH_CELLS}
# the events columns that label each axis's cells: conf's split High cells are pref_cell's
AXIS_CELL_COLS = {"pref": ["pref_cell"], "conf": ["conf_cell", "pref_cell"]}

# conditions of pref_conf_projection_updates.py, as (chose X only, outcome); the all-choice ones
# need not-X events
CONDITIONS = {
    "chose X / cor": (True, "cor"),
    "chose X / inc": (True, "inc"),
    "cor": (False, "cor"),
    "inc": (False, "inc"),
}

# contrasts as (axis, cell summed with +, cell summed with -), over chose-X test events; the last
# two were added later, after the others, so the others' sign-flip draws are as before
CONTRASTS = {
    "conf_cor": ("conf", "cor/Low", "cor/High"),
    "conf_inc": ("conf", "inc/Low", "inc/High"),
    "pref_cor": ("pref", "cor/Low", "cor/High X"),
    "pref_inc": ("pref", "inc/High Not X", "inc/High X"),
    "pref_cor_not_x": ("pref", "cor/Low", "cor/High Not X"),
    "pref_inc_low": ("pref", "inc/Low", "inc/High X"),
}


def session_activity(sess_name, beh, args):
    """
    (trials x units x bins activity, TrialNumber -> row, ascending PseudoUnitIDs) from the source
    --frs_source names, or None if the session has no firing rates.

    Each (unit, bin) is divided by its sd over the session's valid trials. This scaling sees no
    labels, so it can't create differences between cells. Zero-sd entries go to 0, as in
    spike_utils.zscore_frs.
    """
    session_frs = load_session_frs(sess_name, args)
    if session_frs is None:
        return None
    X, trial_pos, unit_ids = session_frs
    if args.frs_source == "white_noise":
        rng = np.random.default_rng([int(sess_name), args.noise_seed])
        X = rng.standard_normal(X.shape)
    valid = [trial_pos[t] for t in beh.TrialNumber if t in trial_pos]
    sd = X[valid].std(axis=0, ddof=1)
    inv_sd = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 0)
    return X * inv_sd, trial_pos, unit_ids


def load_sig_units(args):
    """
    {axis: DataFrame of feat, PseudoUnitID} for this subject, or None without --sig_units.
    """
    if not args.sig_units:
        return None
    return {
        a: pd.read_pickle(SIG_UNITS_PATH.format(sub=args.subject, event=args.trial_event, level=SIG_UNIT_LEVEL.format(axis=a)))
        for a in AXES
    }


def axis_unit_masks(unit_ids, feat, sig):
    """
    {axis: boolean mask over unit_ids} of the units each axis may use; all True without --sig_units.
    """
    if sig is None:
        return {a: np.ones(len(unit_ids), dtype=bool) for a in AXES}
    return {a: np.isin(unit_ids, sig[a][sig[a].feat == feat].PseudoUnitID) for a in AXES}


def label_trials(beh, feat):
    """
    Per trial: outcome, whether feat was chosen, belief partition relative to feat on that trial,
    the next trial's number, and the chose-X pref and conf cells ("not X" for not-chose-X trials).
    """
    beh = behavioral_utils.get_feat_choice_label(beh.copy(), feat)
    beh = behavioral_utils.get_belief_partitions(beh, feat, use_x=True)
    trials = pd.DataFrame({
        "TrialNumber": beh.TrialNumber.to_numpy(),
        "NextTrialNumber": beh.NextTrialNumber.to_numpy(),
        "outcome": beh.Response.map(OUTCOMES).to_numpy(),
        "partition": beh.BeliefPartition.to_numpy(),
        "chose": (beh.Choice == "Chose").to_numpy(),
    })
    conf_level = np.where(trials.partition == "Low", "Low", "High")
    trials["pref_cell"] = np.where(trials.chose, trials.outcome + "/" + trials.partition, "not X")
    trials["conf_cell"] = np.where(trials.chose, trials.outcome + "/" + conf_level, "not X")
    return trials


def split_halves(sess_name, feat, trials, seed):
    """
    Adds `half`: each stratum (chose x outcome x partition) is split in half, the odd trial of an
    odd-sized stratum going to a random half.

    Drawn over behavioral trial numbers with --train_test_seed, so the split is identical whatever
    --frs_source or --noise_seed is, and deterministic in (session, feat, seed, stratum).
    """
    trials["half"] = "axis"
    for code, (chose, outcome, partition) in enumerate(STRATA):
        in_stratum = (trials.chose == chose) & (trials.outcome == outcome) & (trials.partition == partition)
        stratum = np.sort(trials.loc[in_stratum, "TrialNumber"].to_numpy())
        rng = np.random.default_rng([int(sess_name), FEATURES.index(feat), seed, code])
        perm = rng.permutation(stratum)
        n_test = len(perm) // 2 + rng.integers(len(perm) % 2 + 1)
        trials.loc[trials.TrialNumber.isin(perm[:n_test]), "half"] = "test"
        # each stratum splits within one trial of even
        n_axis = len(perm) - n_test
        assert abs(n_test - n_axis) <= 1
    return trials


def split_pairs(sess_name, feat, trials, seed, split_idx=None, test_frac=0.5):
    """
    Adds `half`: in each chose-X cell, a test_frac fraction of the trials that have a next trial
    are drawn as "test"; each test trial's next trial, if not itself a test trial, is "reserved";
    every other trial is "axis". Seeded like split_halves, per cell. When test_frac x cell size
    isn't a whole number it's rounded down or up at random, so at 0.5 the odd trial of an odd-sized
    cell goes to a random half, as before.

    split_idx, if given, joins the seed, so each index draws an independent split. None keeps the
    seed of the single split this script uses.
    """
    trials["half"] = "axis"
    for code, cell in enumerate(PREF_CELLS):
        in_cell = (trials.pref_cell == cell) & (trials.NextTrialNumber >= 0)
        cell_trials = np.sort(trials.loc[in_cell, "TrialNumber"].to_numpy())
        seed_parts = [int(sess_name), FEATURES.index(feat), seed] + ([] if split_idx is None else [split_idx])
        rng = np.random.default_rng(seed_parts + [code])
        perm = rng.permutation(cell_trials)
        target = test_frac * len(perm)
        n_floor = int(np.floor(target + 1e-9))
        # same draws as the original len // 2 + rng.integers(len % 2 + 1) when test_frac is 0.5
        n_test = n_floor + rng.integers(1 if np.isclose(target, n_floor) else 2)
        trials.loc[trials.TrialNumber.isin(perm[:n_test]), "half"] = "test"
    test_next = trials.loc[trials.half == "test", "NextTrialNumber"]
    trials.loc[trials.TrialNumber.isin(test_next) & (trials.half != "test"), "half"] = "reserved"
    # no trial of any test pair is an axis trial
    axis_trials = set(trials.loc[trials.half == "axis", "TrialNumber"])
    assert axis_trials.isdisjoint(set(trials.loc[trials.half == "test", "TrialNumber"]) | set(test_next))
    return trials


def feature_axes(X, rows, trials):
    """
    Pref and conf axes (each units x bins) from the axis half, as ({axis: u}, {group: n}), or
    (None, counts) if any group is empty.
    """
    axis = trials[(trials.half == "axis") & trials.TrialNumber.isin(list(rows))]
    groups = {
        "high_x": axis.partition == "High X",
        "high_not_x": axis.partition == "High Not X",
        "high": axis.partition.isin(["High X", "High Not X"]),
        "low": axis.partition == "Low",
    }
    means, counts = {}, {}
    for name, mask in groups.items():
        idx = [rows[t] for t in axis[mask].TrialNumber]
        counts[f"n_axis_{name}"] = len(idx)
        if len(idx) == 0:
            return None, counts
        means[name] = X[idx].mean(axis=0)
    axes = {"pref": means["high_x"] - means["high_not_x"], "conf": means["high"] - means["low"]}
    return axes, counts


def project_tests(X, rows, trials, axes, include=None):
    """
    The chose-X test trials whose activity on t and t + 1 both exist, with each axis's projection
    of dx_t, per bin then averaged over bins. Unnormalized: the norm needs every session.

    include, a boolean mask over trials, replaces the chose-X test trials as the trials projected.
    """
    if include is None:
        include = (trials.half == "test") & trials.chose
    test = trials[
        include & trials.TrialNumber.isin(list(rows)) & trials.NextTrialNumber.isin(list(rows))
    ].copy()
    cur = [rows[t] for t in test.TrialNumber]
    nxt = [rows[t] for t in test.NextTrialNumber]
    dX = X[nxt] - X[cur]
    for name, u in axes.items():
        test[f"proj_{name}"] = np.einsum("nub,ub->nb", dX, u).mean(axis=1)
    return test


def process_session(sess_name, feats, args, sig):
    """
    The test events' projections and the axis summaries for every valid feature of one session.
    Behavior and activity are read once and shared across features. Each axis is zeroed outside
    its allowed units, which makes the projection and norm those of the subset.
    """
    beh = load_beh(sess_name, args)
    activity = session_activity(sess_name, beh, args)
    if activity is None:
        return [], []
    X, rows, unit_ids = activity

    events_res, axes_res = [], []
    for feat in feats:
        split = split_pairs if args.split == "pair" else split_halves
        trials = split(sess_name, feat, label_trials(beh, feat), args.train_test_seed)
        assert trials.TrialNumber.is_unique
        axes, counts = feature_axes(X, rows, trials)
        masks = axis_unit_masks(unit_ids, feat, sig)
        axis_row = {"session": sess_name, "subject": args.subject, "feat": feat, "n_units": X.shape[1],
                    **{f"n_units_{a}": int(m.sum()) for a, m in masks.items()}, **counts}
        if axes is None:
            print(f"session {sess_name} feat {feat}: an axis group is empty, dropping", flush=True)
            axes_res.append({**axis_row, **{f"sq_norm_{a}": np.nan for a in AXES}, "dropped": True})
            continue
        axes = {a: u * masks[a][:, None] for a, u in axes.items()}
        axes_res.append({**axis_row, **{f"sq_norm_{a}": float((u ** 2).sum()) for a, u in axes.items()}, "dropped": False})

        test = project_tests(X, rows, trials, axes)
        for a, m in masks.items():
            if not m.any():
                test[f"proj_{a}"] = np.nan
        test["session"] = sess_name
        test["subject"] = args.subject
        test["feat"] = feat
        events_res.append(test[[
            "session", "subject", "feat", "TrialNumber", "outcome", "partition",
            "pref_cell", "conf_cell", "proj_pref", "proj_conf",
        ]])
    return events_res, axes_res


def normalize_projections(events, axes, norm_cols, normalize=True, axis_names=AXES):
    """
    Adds proj_{axis}_n for each of axis_names: each axis's projections divided by its
    pseudo-population norm per norm_cols group, sqrt(sum over sessions and bins of ||u_s||^2), or
    the raw projections when normalize is False, in which case axes may be None.
    """
    kept = axes[~axes.dropped] if normalize else None
    events = events.copy()
    for a in axis_names:
        if normalize:
            norms = np.sqrt(kept.groupby(norm_cols)[f"sq_norm_{a}"].sum()).rename(f"norm_{a}")
            events[f"proj_{a}_n"] = events[f"proj_{a}"] / events.join(norms, on=norm_cols)[f"norm_{a}"]
        else:
            events[f"proj_{a}_n"] = events[f"proj_{a}"]
    return events


def compute_stats(events, axes, num_flips=10000, seed=42, unit_cols=("session", "feat"), normalize=True,
                  session_flips=False, axis_names=AXES):
    """
    Sign-flip tests of CONTRASTS, plus per-cell summaries.

    Each axis's projections are divided by its pseudo-population norm per feature,
    sqrt(sum over sessions and bins of ||u_s||^2), so each feature's axis has unit length across
    all bins. A contrast d_{s,X} is formed for each (session, feat) with both cells non-empty, and
    D = sum d_{s,X} is tested by flipping signs per (session, feat). Conf's High cell is the mean
    over every test trial in High X or High Not X; conf's cells also include High X and High Not X
    separately, which no contrast uses.

    unit_cols sets the replication unit; with ("session", "feat", "split") each split is its own
    unit, and the norm is taken per (feat, split), since each split has its own axis.

    normalize=False skips the norm and uses the raw projections; axes may then be None.

    axis_names limits the cells, and the contrasts, to those axes; events need proj_{axis} only for
    them.

    Each cell's p_vs_0 is a two-sided sign-flip test of its unit means against 0, flipping per unit.

    session_flips=True averages each contrast, and each cell's unit means for p_vs_0, within
    session before the sign flips (see average_within_session), so the flips are per session.
    D, mean_d and n_units are then over sessions. The cells' mean, se and n_units are unchanged.

    Returns (stats, cells):
      stats: one row per contrast -- D, mean_d, n_units, p
      cells: per axis and cell, the mean and SE across (session, feat) units of the cell mean,
             n_units, n_events, p_vs_0
    """
    unit_cols = list(unit_cols)
    norm_cols = [c for c in unit_cols if c != "session"]
    events = normalize_projections(events, axes, norm_cols, normalize, axis_names)
    unit_means = {}
    for a in axis_names:
        # a cell labelled by more than one column (conf's Low, by conf_cell and pref_cell) has the
        # same events, so the same unit means, in each
        means = None
        for col in AXIS_CELL_COLS[a]:
            col_means = events.groupby(unit_cols + [col])[f"proj_{a}_n"].mean().unstack(col)
            means = col_means if means is None else means.combine_first(col_means)
        unit_means[a] = means.reindex(columns=AXIS_CELLS[a])

    rng = np.random.default_rng(seed)
    stats = []
    for name, (a, plus, minus) in CONTRASTS.items():
        if a not in axis_names:
            continue
        d = (unit_means[a][plus] - unit_means[a][minus]).dropna()
        if session_flips:
            d = average_within_session(d, unit_cols)
        D, p = stats_utils.sign_flip_test(d.to_numpy(), num_flips, rng)
        stats.append({"contrast": name, "axis": a, "plus": plus, "minus": minus,
                      "D": D, "mean_d": d.mean(), "n_units": len(d), "p": p})

    cells = []
    for a in axis_names:
        for cell in AXIS_CELLS[a]:
            vals = unit_means[a][cell].dropna()
            in_cell = np.logical_or.reduce([events[col] == cell for col in AXIS_CELL_COLS[a]])
            cells.append({
                "axis": a, "cell": cell, "mean": vals.mean(), "se": vals.std(ddof=1) / np.sqrt(len(vals)),
                "n_units": len(vals), "n_events": int(events.loc[in_cell, f"proj_{a}"].notna().sum()),
                "p_vs_0": p_vs_0(vals, unit_cols, num_flips, rng, session_flips),
            })
    return pd.DataFrame(stats), pd.DataFrame(cells)


def condition_summaries(events, axes, num_flips, seed, unit_cols=("session", "feat"), normalize=True,
                        session_flips=False, include_all_choice=True, axis_names=AXES):
    """
    Per axis and condition of CONDITIONS, the mean and SE across units of the unit's mean
    projection, n_units, n_events, and p_vs_0, a two-sided sign-flip test of the unit means against
    0 (per session with session_flips). Normalized as compute_stats. include_all_choice=False
    leaves out the all-choice conditions, for events with no not-X trials.
    """
    unit_cols = list(unit_cols)
    norm_cols = [c for c in unit_cols if c != "session"]
    events = normalize_projections(events, axes, norm_cols, normalize, axis_names)
    rng = np.random.default_rng(seed)
    res = []
    for a in axis_names:
        for name, (chose_only, outcome) in CONDITIONS.items():
            if not chose_only and not include_all_choice:
                continue
            mask = (events.outcome == outcome) & (events.chose | (not chose_only)) & events[f"proj_{a}"].notna()
            vals = events[mask].groupby(unit_cols)[f"proj_{a}_n"].mean()
            res.append({
                "axis": a, "condition": name, "mean": vals.mean(), "se": vals.std(ddof=1) / np.sqrt(len(vals)),
                "n_units": len(vals), "n_events": int(mask.sum()),
                "p_vs_0": p_vs_0(vals, unit_cols, num_flips, rng, session_flips),
            })
    return pd.DataFrame(res)


def average_within_session(vals, unit_cols):
    """
    vals, indexed by unit_cols, averaged within session over the unit_cols after session, from last
    to first: with ("session", "feat", "split"), over splits, then over features.
    """
    for k in range(len(unit_cols) - 1, 0, -1):
        vals = vals.groupby(level=unit_cols[:k]).mean()
    return vals


def p_vs_0(vals, unit_cols, num_flips, rng, session_flips=False):
    """
    Two-sided sign-flip p of unit means vals, indexed by unit_cols, against 0. With session_flips,
    vals are first averaged within session.
    """
    if session_flips:
        vals = average_within_session(vals, unit_cols)
    return stats_utils.sign_flip_test(vals.to_numpy(), num_flips, rng, two_sided=True)[1]


def file_prefix(args):
    seed_str = "" if args.train_test_seed == 42 else f"_seed_{args.train_test_seed}"
    noise_str = f"_noise_{args.noise_seed}" if args.frs_source == "white_noise" else ""
    sig_str = "_sig_units" if args.sig_units else ""
    split_str = "_pair_split" if args.split == "pair" else ""
    return f"{MODE}_{args.frs_source}{noise_str}{sig_str}{split_str}{seed_str}"


def print_counts(events):
    per_session = events.groupby(["session", "pref_cell"]).size().unstack("pref_cell").fillna(0)
    print("\nchose-X test events per session, pooled over features:", flush=True)
    print(pd.DataFrame({
        "median": per_session.median(), "min": per_session.min(), "sessions with 0": (per_session == 0).sum(),
    }).reindex(PREF_CELLS).to_string(), flush=True)


def main(args):
    if args.frs_source == "white_noise" and args.noise_seed is None:
        raise ValueError("--frs_source white_noise needs --noise_seed")
    args.trial_interval = get_trial_interval(args.trial_event)
    args.time_range = PRE_STIM_RANGE
    subjects = ["SA", "BL"] if args.subject == "both" else [args.subject]

    events, axes = [], []
    for sub in subjects:
        sub_args = copy.deepcopy(args)
        sub_args.subject = sub
        feat_to_sessions, sub_sessions = get_feat_to_sessions(sub_args)
        sig = load_sig_units(sub_args)
        for sess_name in sub_sessions.session_name:
            feats = [f for f in FEATURES if sess_name in feat_to_sessions[f]]
            print(f"{sub} session {sess_name}: {len(feats)} valid features", flush=True)
            sess_events, sess_axes = process_session(sess_name, feats, sub_args, sig)
            events.extend(sess_events)
            axes.extend(sess_axes)
    events = pd.concat(events, ignore_index=True)
    axes = pd.DataFrame(axes)
    stats, cells = compute_stats(events, axes, args.num_flips, args.train_test_seed)

    output_dir = belief_partitions_io.get_dir_name(args)
    prefix = file_prefix(args)
    for name, df in [("events", events), ("axes", axes), ("stats", stats), ("cells", cells)]:
        df.to_pickle(os.path.join(output_dir, f"{prefix}_{name}.pickle"))

    print(f"\nsaved {prefix}_*.pickle to {output_dir}", flush=True)
    print(f"{axes.session.nunique()} sessions, {(~axes.dropped).sum()} (session, feat) units, "
          f"{axes.dropped.sum()} dropped", flush=True)
    print_counts(events)
    print("\ncells:", flush=True)
    print(cells.to_string(), flush=True)
    print("\nstats:", flush=True)
    print(stats.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = add_defaults_to_parser(
        BeliefPartitionConfigs(mode=MODE, subject="both", base_output_path=OUTPUT_PATH), parser
    )
    parser.add_argument("--frs_source", default="neural", choices=FRS_SOURCES)
    parser.add_argument("--noise_seed", default=None, type=int)
    parser.add_argument("--num_flips", default=10000, type=int)
    parser.add_argument("--sig_units", action="store_true")
    parser.add_argument("--split", default="half", choices=["half", "pair"])
    main(parser.parse_args())
