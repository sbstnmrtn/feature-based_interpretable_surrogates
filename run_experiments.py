import sys
import os
from datetime import datetime
import numpy as np
import pandas as pd

import knapsack as ks
import shortest_path as sp


def run_ks(meth, no_scenarios, no_items, no_frag, ind_run, res_dir):
    """
    Parameter:
        - meth (str): "all" or "heu"
        - np_scenarios (int): [1, 200]
        - no_items (int): [1, 200]
        - no_frag (int): [1, no_items]
        - ind_run (int): [0, 99]
        - res_dir (str)
    """
    if meth == "all":
        df_data_test = pd.DataFrame(columns=["no_items", "no_feat", "no_train", "np_seed",
                                             "opt_time", "opt_tr", "opt_te",
                                             "glob2_time", "glob2_gap", "glob2_tr", "glob2_te",
                                             "glob4_time", "glob4_gap", "glob4_tr", "glob4_te",
                                             "micro2_time", "micro2_gap", "micro2_tr", "micro2_te",
                                             "micro4_time", "micro4_gap", "micro4_tr", "micro4_te",
                                             "lh2_time", "lh2_gap", "lh2_tr", "lh2_te",
                                             "lh4_time", "lh4_gap", "lh4_tr", "lh4_te",
                                             "heu_m2m2_tr", "heu_m2m2_te", "heu_m2m4_tr", "heu_m2m4_te",
                                             "one_meta_time", "one_meta_tr", "one_meta_te",
                                             "one_micro_time", "one_micro_tr", "one_micro_te"])
        seeds = [646064, 404062, 293, 648281, 467239, 239750, 210496, 460622, 847814, 695673, 68976, 563570, 815471,
                 884150, 49542, 740011, 448443, 871723, 162567, 114290, 621770, 230755, 435579, 931475, 48827, 210030,
                 93083, 615646, 793348, 977067, 347025, 347809, 502557, 2817, 895298, 896500, 848220, 144604, 441568,
                 430492, 394714, 164295, 684052, 716799, 337783, 871464, 629327, 26082, 412665, 232574, 748517, 378773,
                 113442, 562903, 540310, 782519, 276693, 496382, 362395, 323388, 34898, 447349, 346942, 157708, 852257,
                 102906, 716848, 955079, 231905, 847817, 578407, 220523, 199046, 747591, 24458, 308987, 73653, 851188,
                 724271, 382150, 14334, 536134, 283532, 389027, 533313, 571067, 418147, 423702, 148632, 536463, 450119,
                 78237, 160286, 138733, 842812, 537919, 906873, 562920, 491076, 418727]

        df_data_test = ks.test_approaches(df_data_test, no_scenarios, no_items, no_frag, seeds[ind_run], meth)
        df_data_test.to_csv(res_dir+"ks-all-"+str(no_scenarios)+"-"+str(no_items)+"-"+str(no_frag)+"-"+str(ind_run)+"-"+(
            datetime.now().isoformat())+".csv", index=False, index_label=False, header=False)

    elif meth == "heu":
        df_data_test = pd.DataFrame(columns=["no_items", "no_feat", "no_train", "np_seed",
                                             "opt_time", "opt_tr", "opt_te",
                                             "micro2_time", "micro2_gap", "micro2_tr", "micro2_te",
                                             "micro4_time", "micro4_gap", "micro4_tr", "micro4_te",
                                             "lh2_time", "lh2_gap", "lh2_tr", "lh2_te",
                                             "lh4_time", "lh4_gap", "lh4_tr", "lh4_te",
                                             "heu_m2m2_tr", "heu_m2m2_te", "heu_m2m4_tr", "heu_m2m4_te",
                                             "one_meta_time", "one_meta_tr", "one_meta_te",
                                             "one_micro_time", "one_micro_tr", "one_micro_te"])
        seeds = [677651, 369212, 753695, 537128, 996927, 993068, 362921, 509617, 380186, 459488, 205654, 167583, 304396,
                 84753, 136671, 893415, 620671, 287095, 876638, 843863, 278880, 479062, 338067, 142336, 457515, 536546,
                 325916, 160846, 819484, 372333, 830125, 33352, 931595, 241538, 740917, 273266, 810055, 41196, 392040,
                 587760, 734073, 564538, 358027, 472042, 244613, 517122, 569359, 889604, 971860, 887834, 832904, 487979,
                 443404, 612192, 386996, 293983, 3579, 781627, 693976, 233194, 696749, 360859, 824876, 145030, 623047,
                 365000, 669751, 976652, 586394, 539690, 414639, 797294, 166140, 52171, 235044, 745800, 494719, 866392,
                 874123, 441822, 509375, 924843, 6950, 688025, 290915, 831644, 732270, 254171, 684456, 876854, 415490,
                 492849, 816560, 113700, 80104, 175834, 979378, 565176, 474043, 8730]

        df_data_test = ks.test_approaches(df_data_test, no_scenarios, no_items, no_frag, seeds[ind_run], meth)
        df_data_test.to_csv(
            res_dir+"ks-heu-" + str(no_scenarios) + "-" + str(no_items) + "-" + str(no_frag) + "-" + str(ind_run) + "-"
            + (datetime.now().isoformat()) + ".csv", index=False, index_label=False, header=False)
    else:
        raise NotImplementedError


def run_sp(meth, no_scenarios, grid_size, no_frag, ind_run, res_dir):
    """
    Parameter:
        - meth (str): "all", "heu", "greedy_a", or "greedy_h"
        - np_scenarios (int): [1, 200]
        - grid_size (int): 6, 9 or 12
        - no_frag (int): 1, 4, 9, 36 or 81, not all
        - ind_run (int): [0, 99]
        - res_dir (str)
    """
    max_sec = int(np.sqrt(no_frag) * 2 - 1)
    if meth == "all":
        df_data_test = pd.DataFrame(columns=["grid_size", "no_feat", "no_train", "max_sec", "np_seed",
                                             "opt_time", "opt_tr", "opt_te",
                                             "glob2_time", "glob2_gap", "glob2_tr", "glob2_te",
                                             "glob4_time", "glob4_gap", "glob4_tr", "glob4_te",
                                             "glob2_time_gg", "glob2_gap_gg", "glob2_tr_gg", "glob2_te_gg",
                                             "glob4_time_gg", "glob4_gap_gg", "glob4_tr_gg", "glob4_te_gg",
                                             "micro2_time", "micro2_gap", "micro2_tr", "micro2_te",
                                             "micro4_time", "micro4_gap", "micro4_tr", "micro4_te",
                                             "lh2_time", "lh2_gap", "lh2_tr", "lh2_te",
                                             "lh4_time", "lh4_gap", "lh4_tr", "lh4_te",
                                             "heu_m2m2_tr", "heu_m2m2_te", "heu_m2m4_tr", "heu_m2m4_te",
                                             "one_meta_time", "one_meta_tr", "one_meta_te",
                                             "one_micro_time", "one_micro_tr", "one_micro_te"])
        seeds = [151493, 191669, 957476, 908247, 100773, 638391, 843910, 821367, 918599, 508877, 241558, 932365, 568236,
                 600259, 410031, 601182, 798889, 696436, 9990, 241276, 459694, 391072, 889893, 340886, 974320, 739831,
                 992295, 937156, 647807, 440054, 109257, 729055, 708378, 86702, 57599, 954925, 906837, 519310, 639639,
                 928838, 83717, 572976, 151562, 766416, 903495, 299446, 368592, 213466, 254488, 489714, 922184, 960924,
                 41939, 973500, 429330, 28917, 419567, 987606, 771969, 382814, 78874, 86586, 896559, 510472, 571000,
                 12815, 522468, 785113, 245415, 479870, 658123, 913707, 238662, 227453, 462993, 519990, 449084, 687820,
                 48649, 66646, 828681, 344551, 345169, 416703, 889552, 580376, 509609, 195166, 161083, 589962, 950017,
                 30810, 21593, 988765, 851627, 353693, 677282, 769294, 545518, 529539]
        df_data_test = sp.test_approaches(df_data_test, no_scenarios, grid_size, no_frag, max_sec, seeds[ind_run], meth)
        df_data_test.to_csv(res_dir+"sp-all-"+str(no_scenarios)+"-"+str(grid_size)+"-"+str(no_frag)+"-"+str(ind_run)+"-"+(
            datetime.now().isoformat())+".csv", index=False, index_label=False, header=False)

    elif meth == "heu":
        df_data_test = pd.DataFrame(columns=["grid_size", "no_feat", "no_train", "max_sec", "np_seed",
                                             "opt_time", "opt_tr", "opt_te",
                                             "micro2_time", "micro2_gap", "micro2_tr", "micro2_te",
                                             "micro4_time", "micro4_gap", "micro4_tr", "micro4_te",
                                             "lh2_time", "lh2_gap", "lh2_tr", "lh2_te",
                                             "lh4_time", "lh4_gap", "lh4_tr", "lh4_te",
                                             "heu_m2m2_tr", "heu_m2m2_te", "heu_m2m4_tr", "heu_m2m4_te",
                                             "one_meta_time", "one_meta_tr", "one_meta_te",
                                             "one_micro_time", "one_micro_tr", "one_micro_te"])
        seeds = [836018, 592024, 528037, 8627, 340370, 707582, 759453, 745724, 386964, 484660, 806984, 309336, 86005,
                 769652, 510750, 580565, 362149, 535621, 190578, 70888, 434386, 880162, 975912, 362022, 130887, 479885,
                 737372, 557226, 934922, 640326, 179892, 445786, 574566, 737035, 961673, 829864, 797510, 981763, 153930,
                 235386, 666925, 281590, 912536, 208078, 554971, 271357, 522045, 590286, 44089, 646466, 973667, 328497,
                 335593, 924593, 711969, 143555, 783335, 363700, 323879, 424686, 637373, 401363, 669526, 660811, 691141,
                 297669, 204463, 132470, 897071, 872660, 996902, 625383, 872882, 390108, 602693, 937002, 556816, 106943,
                 238855, 229180, 51259, 178308, 362649, 487802, 203935, 335098, 644238, 809813, 725539, 755977, 711316,
                 798206, 346652, 612353, 34817, 443096, 2541, 447517, 513430, 483393]
        df_data_test = sp.test_approaches(df_data_test, no_scenarios, grid_size, no_frag, max_sec, seeds[ind_run], meth)
        df_data_test.to_csv(res_dir+"sp-heu-"+str(no_scenarios)+"-"+str(grid_size)+"-"+str(no_frag)+"-"+str(ind_run)+"-"+(
            datetime.now().isoformat())+".csv", index=False, index_label=False, header=False)

    else:
        raise NotImplementedError


kind_of_problem = sys.argv[1]
methods = sys.argv[2]
ind_run = int(sys.argv[3])
no_scenarios_in = int(sys.argv[4])

res_dir = "results/"
# create results directory
if not os.path.exists(res_dir):
    os.makedirs(res_dir)

if kind_of_problem == "ks":
    no_fragments_in = int(sys.argv[5])
    no_items_in = int(sys.argv[6])
    run_ks(methods, no_scenarios_in, no_items_in, no_fragments_in, ind_run, res_dir)

elif kind_of_problem == "sp":
    no_fragments_in = int(sys.argv[5])
    grid_size_in = int(sys.argv[6])
    run_sp(methods, no_scenarios_in, grid_size_in, no_fragments_in, ind_run, res_dir)

else:
    raise NotImplementedError
