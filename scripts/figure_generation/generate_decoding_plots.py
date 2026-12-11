"""
Run through each of the decoding results computed, generate plots: 
- decoding accuracy by time
- cross decoding accuracy by time
Generate svg, png of each
Store in figures/wcst_paper/decoding
"""
import os
import numpy as np
import pandas as pd
import utils.visualization_utils as visualization_utils

import utils.io_utils as io_utils

import utils.glm_utils as glm_utils
from matplotlib import pyplot as plt
import matplotlib
import utils.spike_utils as spike_utils
from constants.behavioral_constants import *
from constants.decoding_constants import *
from scripts.pseudo_decoding.belief_partitions.belief_partition_configs import *
import scripts.pseudo_decoding.belief_partitions.belief_partitions_io as belief_partitions_io
import itertools

import argparse
import copy
from tqdm import tqdm

SUB_REGION_LEVEL_REGIONS = [
    ("both", None, None),
    ("both", "structure_level2_cleaned", "amygdala_Amy"),
    ("both", "structure_level2_cleaned", "basal_ganglia_BG"),
    ("both", "structure_level2_cleaned", "inferior_temporal_cortex_ITC"),
    ("both", "structure_level2_cleaned", "medial_pallium_MPal"),
    ("both", "structure_level2_cleaned", "lateral_prefrontal_cortex_lat_PFC"),
    ("both", "structure_level2_cleaned", "anterior_cingulate_gyrus_ACgG"),
    # ("SA", None, None),
    # ("BL", None, None),
    # ("SA", "drive", "Anterior"),
    # ("SA", "drive", "Temporal"),
]

DECODE_VARS = ["pref", "conf", "choice", "reward"]
# DECODE_VARS = ["choice"]
CROSS_ALPHA = 0.01

output_dir = "/data/patrick_res/figures/wcst_paper/decoding_updated"

def plot_weights(args):
    all_conts = belief_partitions_io.get_contributions_for_all_time(args, region_level="structure_level2_cleaned")
    peaks, orders = spike_utils.find_peaks(all_conts, value_col="mean_cont", time_col="abs_time", region_level="structure_level2_cleaned")
    return visualization_utils.plot_pop_heatmap_by_time(all_conts, value_col="mean_cont", region_level="structure_level2_cleaned", orders=orders)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--individual_scales",
        action="store_true",
        help="give each region's cross decoding plot its own color scale, instead of one scale shared across regions",
    )
    cli_args = parser.parse_args()

    plt.rcParams.update({'font.size': 16})

    for decode_var in DECODE_VARS:
        args = argparse.Namespace(
            **BeliefPartitionConfigs()._asdict()
        )
        args.mode = decode_var
        args.subject = "both"

        if decode_var in ["choice", "reward"]:
            args.base_output_path = "/data/patrick_res/choice_reward"
        else: 
            args.beh_filters = {"Response": "Correct", "Choice": "Chose"}

        if decode_var == "reward":
            args.sig_unit_level = "response_99th_window_filter_drift"
        else: 
            args.sig_unit_level = f"{decode_var}_99th_window_filter_drift"
        whole_min, whole_max = belief_partitions_io.compute_cross_time_min_max_for_regions(args, regions=[None])
        regions_min, regions_max = belief_partitions_io.compute_cross_time_min_max_for_regions(args, regions=REGIONS_OF_INTEREST)

        for (sub, region_level, regions) in tqdm(SUB_REGION_LEVEL_REGIONS):
            args.region_level = region_level
            args.regions = regions

            fig_acc, _ = visualization_utils.plot_combined_accs(args)
            fig_acc.savefig(f"{output_dir}/{sub}_{regions}_{decode_var}_accs.svg")
            fig_acc.savefig(f"{output_dir}/{sub}_{regions}_{decode_var}_accs.png")
            plt.close(fig_acc)

            # fig_cross, _ = visualization_utils.plot_combined_cross_accs(args, ignore_overlap=True, alpha=CROSS_ALPHA)
            # fig_cross.savefig(f"{output_dir}/{sub}_{regions}_{decode_var}_cross_time_accs_alpha_{CROSS_ALPHA}.svg")
            # fig_cross.savefig(f"{output_dir}/{sub}_{regions}_{decode_var}_cross_time_accs_alpha_{CROSS_ALPHA}.png")
            # plt.close(fig_cross)
            # all_min = whole_min if regions is None else regions_min
            all_min = 0.5
            if cli_args.individual_scales:
                # scale max to this region's own significant cross decoding accuracies
                _, all_max = belief_partitions_io.compute_cross_time_min_max_for_regions(copy.deepcopy(args), regions=[regions], alpha=CROSS_ALPHA)
                scale_suffix = "_individual_scale"
            else:
                all_max = whole_max if regions is None else regions_max
                scale_suffix = ""
            fig_cross_no_diag, _ = visualization_utils.plot_combined_cross_accs_no_diag(args, alpha=CROSS_ALPHA, all_min=all_min, all_max=all_max)
            cross_name = f"{output_dir}/{sub}_{regions}_{decode_var}_cross_time_no_diag_accs_alpha_{CROSS_ALPHA}{scale_suffix}"
            fig_cross_no_diag.savefig(f"{cross_name}.svg")
            fig_cross_no_diag.savefig(f"{cross_name}.png")
            plt.close(fig_cross_no_diag)


            # fig_weights, _ = plot_weights(args)
            # fig_weights.savefig(f"{output_dir}/{sub}_{regions}_{decode_var}_weights.svg")
            # fig_weights.savefig(f"{output_dir}/{sub}_{regions}_{decode_var}_weights.png", dpi=300)
            # plt.close(fig_weights)

if __name__ == "__main__":
    main()