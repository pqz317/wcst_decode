"""
Pre-stimulus activity on the held-out pref and conf decoder axes of decode_update_axes.py, as a
function of relative position across a block and the block after it. See
claude_notes/Block position projections proposal.md.

Axes are those of decoder_update_projections.py: per feature X, mode and split i, coef[high] -
coef[low] of split i's decoder over its BatchNorm std. Unlike the update projections, single trials
are projected, so the BatchNorm running mean doesn't cancel and is subtracted. For each trial t that
split i held out (half != "axis", so "test" or "reserved" of the chunk split),

    proj = mean over bins of  sum over units of  (x[t] - mean) / std * weightsdiff

on session t's units. Each projection is divided by its (feature, split) axis norm, as
--normalize_axes in decoder_update_projections.py, then averaged over the splits that held t out.

Block pairs: every block of a session but the last, followed by the next block whatever its rule.
The first block's trials sit at BlockPosition (TrialInBlock / BlockLength) in 0-1, the next block's
at 1 + BlockPosition, cut into 2 x --num_bins bins. A trial is in up to two pairs. Per feature X, a
pair is "rule" if the first block's rule is X, "same_dim" if it's another feature of X's dimension,
"other_dim" otherwise. "not_rule" pools same_dim and other_dim, and "all" holds every pair, for conf.

PROVISIONAL: a session's last block still appears as the next block of the one before it, with
BlockPosition taken over its truncated length.

Saves per (session, feat, category, bin) the means of both projections and of the Belief state
model's {X}Prob, which the figure notebook sums over sessions (projections) or averages (belief),
then averages over features.

Run with --split_method chunk, after decode_update_axes.py has finished with the same split args.
"""

import os
import copy
import argparse
import numpy as np
import pandas as pd

import utils.behavioral_utils as behavioral_utils
from constants.behavioral_constants import *
from constants.decoding_constants import *
from scripts.pseudo_decoding.belief_partitions.belief_partition_configs import BeliefPartitionConfigs, add_defaults_to_parser
import scripts.pseudo_decoding.belief_partitions.belief_partitions_io as belief_partitions_io
from scripts.pseudo_decoding.belief_partitions.stim_belief_vector_alignment import get_feat_to_sessions, load_session_frs
from scripts.pseudo_decoding.belief_partitions.prior_dependent_updates import load_beh, PRE_STIM_RANGE
from scripts.pseudo_decoding.belief_partitions.decode_update_axes import pair_splits, add_split_args, DEFAULT_TEST_FRAC
from scripts.pseudo_decoding.belief_partitions.decoder_update_projections import (
    load_axes, check_split, session_axis, DEFAULT_MIN_STD,
)
import scripts.pseudo_decoding.belief_partitions.mean_diff_update_projections as md

MODE = "block_position"
OUTPUT_PATH = "/data/patrick_res/block_position_projections"
DEFAULT_NUM_BINS = 15
CATEGORIES = ["rule", "same_dim", "other_dim"]


def session_mean(weights, unit_ids, time_idxs):
    """
    The BatchNorm running mean as a units x bins array over this session's units, in session_axis's
    layout. 0 for units not in the decoder, where the axis is 0 anyway.
    """
    w = weights[weights.PseudoUnitID.isin(unit_ids)]
    if len(w) == 0:
        return np.zeros((len(unit_ids), len(time_idxs)))
    grid = w.pivot(index="PseudoUnitID", columns="TimeIdx", values="mean").reindex(index=unit_ids, columns=time_idxs)
    return grid.fillna(0).to_numpy()


def block_pairs(beh, num_bins):
    """
    One row per (block pair, trial): the first block's number and rule, the trial's position over
    the pair in [0, 2), its bin, and every feature's belief on that trial.
    """
    beh = behavioral_utils.get_relative_block_position(beh.copy())
    assert (beh.groupby("BlockNumber").CurrentRule.nunique() == 1).all()
    blocks = np.sort(beh.BlockNumber.unique())
    prob_cols = [f"{feat}Prob" for feat in FEATURES]
    res = []
    for first, nxt in zip(blocks[:-1], blocks[1:]):
        a = beh[beh.BlockNumber == first]
        b = beh[beh.BlockNumber == nxt]
        pair = pd.concat([a.assign(pos=a.BlockPosition), b.assign(pos=1 + b.BlockPosition)])
        pair = pair[["TrialNumber", "pos"] + prob_cols].copy()
        pair["pair_block"] = first
        pair["pair_rule"] = a.CurrentRule.iloc[0]
        res.append(pair)
    pairs = pd.concat(res, ignore_index=True)
    pairs["bin"] = np.minimum(np.floor(pairs.pos * num_bins).astype(int), 2 * num_bins - 1)
    return pairs


def process_session(sess_name, feats, args, axes, tables):
    """
    Each split's held-out trials projected on that split's centered axes, the axis summaries, the
    trials no split held out, and the session's block pairs.
    """
    beh = load_beh(sess_name, args)
    frs_args = copy.deepcopy(args)
    frs_args.sig_unit_level = None
    session_frs = load_session_frs(sess_name, frs_args)
    if session_frs is None:
        return [], [], [], None
    X, rows, unit_ids = session_frs
    # bins in the order load_session_frs stacks them, as TimeIdx: -10 .. -1 for the pre-stim window
    time_idxs = list(range(int(PRE_STIM_RANGE[0] / 100), int(PRE_STIM_RANGE[1] / 100)))
    assert X.shape[2] == len(time_idxs)

    events_res, axes_res, coverage_res = [], [], []
    for feat in feats:
        held_any = set()
        for split_idx, trials in pair_splits(sess_name, feat, args).items():
            held = trials[(trials.half != "axis") & trials.TrialNumber.isin(list(rows))].copy()
            held_any |= set(held.TrialNumber)
            Xh = X[[rows[t] for t in held.TrialNumber]]
            axis_row = {
                "session": sess_name, "subject": args.subject, "feat": feat, "split": split_idx, "dropped": False,
                "n_trials": int(trials.TrialNumber.isin(list(rows)).sum()), "n_held": len(held),
            }
            for mode in md.AXES:
                if tables[(mode, feat)] is not None and sess_name in set(tables[(mode, feat)].session):
                    check_split(trials, tables[(mode, feat)], sess_name, split_idx)
                weights = axes[(mode, feat)]
                w = weights[weights.split == split_idx]
                u, sq_norm, n, n_low = session_axis(w, unit_ids, time_idxs, args.min_std)
                m = session_mean(w, unit_ids, time_idxs)
                held[f"proj_{mode}"] = np.einsum("nub,ub->nb", Xh - m, u).mean(axis=1) if n > 0 else np.nan
                axis_row[f"sq_norm_{mode}"] = sq_norm
                axis_row[f"n_units_{mode}"] = n
                axis_row[f"n_low_std_{mode}"] = n_low
            axes_res.append(axis_row)
            held["session"] = sess_name
            held["subject"] = args.subject
            held["feat"] = feat
            held["split"] = split_idx
            events_res.append(held[["session", "subject", "feat", "split", "TrialNumber", "partition", "proj_pref", "proj_conf"]])
        in_frs = trials.TrialNumber.isin(list(rows))
        coverage_res.append({
            "session": sess_name, "feat": feat, "n_trials": int(in_frs.sum()),
            "n_never_held": int((in_frs & ~trials.TrialNumber.isin(held_any)).sum()),
        })
    pairs = block_pairs(beh, args.num_bins)
    pairs["session"] = sess_name
    return events_res, axes_res, coverage_res, pairs


def label_pairs(trials):
    """
    Adds each pair's category relative to the trial's feature, and that feature's belief. The belief
    is NaN where the pref projection is, so b(X) covers the same sessions as the pref curves.
    """
    rule_dim = trials.pair_rule.map(FEATURE_TO_DIM)
    feat_dim = trials.feat.map(FEATURE_TO_DIM)
    trials["category"] = np.select(
        [trials.pair_rule == trials.feat, rule_dim == feat_dim], ["rule", "same_dim"], "other_dim"
    )
    trials["belief"] = np.nan
    for feat in trials.feat.unique():
        is_feat = trials.feat == feat
        trials.loc[is_feat, "belief"] = trials.loc[is_feat, f"{feat}Prob"]
    trials.loc[trials.proj_pref_n.isna(), "belief"] = np.nan
    return trials.drop(columns=[f"{feat}Prob" for feat in FEATURES])


def session_means(trials, num_bins):
    """
    Per (session, subject, feat, category, bin): mean projections and belief, and trial count.
    Category "not_rule" pools same_dim and other_dim; "all" pools every pair.
    """
    keys = ["session", "subject", "feat", "bin"]
    cols = {"proj_pref_n": "mean", "proj_conf_n": "mean", "belief": "mean", "TrialNumber": "size"}
    by_cat = trials.groupby(keys + ["category"]).agg(cols).reset_index()
    not_rule = trials[trials.category != "rule"].groupby(keys).agg(cols).reset_index().assign(category="not_rule")
    pooled = trials.groupby(keys).agg(cols).reset_index().assign(category="all")
    means = pd.concat([by_cat, not_rule, pooled], ignore_index=True).rename(columns={"TrialNumber": "n_trials"})
    means["pos"] = (means["bin"] + 0.5) / num_bins
    return means


def print_missing(means, axes_df):
    """
    Per mode and (feat, category), the number of (session, bin) cells with no projection, out of
    the feature's sessions with that mode's decoder units times bins.
    """
    num_bins = means["bin"].nunique()
    for mode in md.AXES:
        sessions = axes_df[axes_df[f"n_units_{mode}"] > 0].groupby("feat").session.nunique()
        num_cells = means[means[f"proj_{mode}_n"].notna()].groupby(["feat", "category"]).size()
        expected = sessions.reindex(num_cells.index.get_level_values("feat")).to_numpy() * num_bins
        missing = pd.Series(expected - num_cells.to_numpy(), index=num_cells.index)
        print(f"\n{mode}: missing (session, bin) cells per (feat, category):", flush=True)
        print(missing.unstack().to_string(), flush=True)


def run(args):
    feats = args.feats.split(",") if args.feats else FEATURES
    axes, accs, tables = load_axes(args, feats)

    events, axes_df, coverage, pairs = [], [], [], []
    for sub in ["SA", "BL"]:
        sub_args = copy.deepcopy(args)
        sub_args.subject = sub
        feat_to_sessions, sub_sessions = get_feat_to_sessions(sub_args)
        for sess_name in sub_sessions.session_name:
            sess_feats = [f for f in feats if sess_name in feat_to_sessions[f]]
            if not sess_feats:
                continue
            print(f"{sub} session {sess_name}: {len(sess_feats)} features", flush=True)
            sess_events, sess_axes, sess_coverage, sess_pairs = process_session(sess_name, sess_feats, sub_args, axes, tables)
            events.extend(sess_events)
            axes_df.extend(sess_axes)
            coverage.extend(sess_coverage)
            if sess_pairs is not None:
                pairs.append(sess_pairs)
    events = pd.concat(events, ignore_index=True)
    axes_df = pd.DataFrame(axes_df)
    coverage = pd.DataFrame(coverage)
    pairs = pd.concat(pairs, ignore_index=True)

    events = md.normalize_projections(events, axes_df, ["feat", "split"])
    per_trial = events.groupby(["session", "subject", "feat", "TrialNumber", "partition"]).agg(
        proj_pref_n=("proj_pref_n", "mean"), proj_conf_n=("proj_conf_n", "mean"), n_splits=("split", "size"),
    ).reset_index()
    trials = label_pairs(per_trial.merge(pairs, on=["session", "TrialNumber"]))
    means = session_means(trials, args.num_bins)

    out_args = copy.deepcopy(args)
    out_args.subject = "both"
    out_args.sig_unit_level = None
    output_dir = belief_partitions_io.get_dir_name(out_args)
    prefix = MODE if not args.feats else f"{MODE}_{'_'.join(feats)}"
    prefix += f"_chunk_{args.chunk_test_len}_train_frac_{args.chunk_train_frac:g}_bins_{args.num_bins}"
    if not np.isclose(args.min_std, DEFAULT_MIN_STD):
        prefix += f"_min_std_{args.min_std:g}"
    for name, df in [("trials", trials), ("session_means", means), ("axes", axes_df), ("coverage", coverage)]:
        df.to_pickle(os.path.join(output_dir, f"{prefix}_{name}.pickle"))

    print(f"\nsaved {prefix}_*.pickle to {output_dir}", flush=True)
    print("\nmean pre-stim decoder test accuracy, over splits:", flush=True)
    print(pd.Series(accs).unstack(0).round(3).to_string(), flush=True)
    print(f"\nheld-out fraction per split: {(axes_df.n_held / axes_df.n_trials).mean():.3f}", flush=True)
    print(f"mean splits holding out each projected trial: {per_trial.n_splits.mean():.2f}", flush=True)
    print(f"trials no split held out: {coverage.n_never_held.sum()} of {coverage.n_trials.sum()}", flush=True)
    print("\nsign check, mean normalized projection of held-out trials by partition:", flush=True)
    print(per_trial.groupby("partition")[["proj_pref_n", "proj_conf_n"]].mean().to_string(), flush=True)
    print_missing(means, axes_df)


def main(args):
    if args.split_method != "chunk":
        raise ValueError("block_position_projections.py needs --split_method chunk: the pair split holds out only chose-X trials")
    args.trial_interval = get_trial_interval(args.trial_event)
    args.time_range = PRE_STIM_RANGE
    # load_axes reads the decode_update_axes.py decoders, not the old no-cond ones
    args.old_axes = False
    run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = add_defaults_to_parser(
        BeliefPartitionConfigs(mode=MODE, subject="both", base_output_path=OUTPUT_PATH), parser
    )
    # comma separated feature names, for checking the pipeline on a subset; default all 12
    parser.add_argument("--feats", default=None, type=str)
    # bins per block; the pair spans twice this many
    parser.add_argument("--num_bins", default=DEFAULT_NUM_BINS, type=int)
    # unused by the chunk split, but decode_update_axes.args_base_path reads it
    parser.add_argument("--test_frac", default=DEFAULT_TEST_FRAC, type=float)
    add_split_args(parser)
    # (unit, bin) axis entries with BatchNorm std below this, in firing-rate units, are left out
    parser.add_argument("--min_std", default=DEFAULT_MIN_STD, type=float)
    main(parser.parse_args())
