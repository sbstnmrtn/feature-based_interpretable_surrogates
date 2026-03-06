import copy
import time
import warnings

from gurobipy import *
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

import classes as cl

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
global_time_limit = 300
symmetry = False

no_att = 1301    # 1312
ddd = no_att-4   # 1308
ttt = no_att-3   # 1309
int1 = no_att-2  # 1310
int2 = no_att-1  # 1311


# ++++++++++ functions for instance generation ++++++++++
def make_chicago_instance(seed):
    np.random.seed(seed)
    # read graph structure
    df_graph = pd.read_csv("Chicago_main.csv")  # file from Goerigk et al. (2025): Chicago graph and travel time data
    df_graph = df_graph.iloc[:, 0:8]
    df_graph.columns = ["ind", "s", "t", "lon_s", "lat_s", "lon_t", "lat_t", "len"]
    df_nodes1 = df_graph.drop(["ind", "t", "lon_t", "lat_t", "len"], axis=1).rename(columns={"s": "ind", "lon_s": "lon", "lat_s": "lat"})
    df_nodes2 = df_graph.drop(["ind", "s", "lon_s", "lat_s", "len"], axis=1).rename(columns={"t": "ind", "lon_t": "lon", "lat_t": "lat"})
    df_nodes = pd.concat([df_nodes1, df_nodes2], ignore_index=True)
    df_nodes = df_nodes.groupby(['ind']).mean()
    df_edges = df_graph

    # change indices nodes
    df_nodes.index = df_nodes.index.map(lambda x: 0 if x == 1 else 1 if x == 2 else x - 2 if x >= 4 else x)
    df_edges["s"] = df_edges["s"].map(lambda x: 0 if x == 1 else 1 if x == 2 else x - 2 if x >= 4 else x)
    df_edges["t"] = df_edges["t"].map(lambda x: 0 if x == 1 else 1 if x == 2 else x - 2 if x >= 4 else x)

    # remove parallel edges
    df_edges = df_edges.drop_duplicates(subset=["s", "t"]).reset_index(drop=True)
    df_edges["ind"] = df_edges.index
    df_edges.loc[len(df_edges)] = [int(ddd), int(1), int(1), 0.0, 0.0, 0.0, 0.0, 1]
    df_edges.loc[len(df_edges)] = [int(ttt), int(1), int(1), 0.0, 0.0, 0.0, 0.0, 1]
    df_edges.loc[len(df_edges)] = [int(int1), int(1), int(1), 0.0, 0.0, 0.0, 0.0, 1]
    df_edges.loc[len(df_edges)] = [int(int2), int(1), int(1), 0.0, 0.0, 0.0, 0.0, 1]
    df_edges["ind"] = df_edges["ind"].astype("int64")
    df_edges["s"] = df_edges["s"].astype("int64")
    df_edges["t"] = df_edges["t"].astype("int64")

    label = grid_clustering(df_nodes)

    # generate basis scenario
    nd_costs = np.random.uniform(18, 22, size=(10, no_att))
    blue = [0, 1, 2]
    red = [3, 4]
    yellow = [5, 6]
    green = [7, 8, 9]

    # here we are slowing down the traffic for scenarios red, yellow and green. We are calculating the distance to a
    # point in the center of chicago. The closer to the center, the slower the traffic
    for scenario in red:
        for edge in df_edges.index:
            limit = 4
            dist_s = np.sqrt((51.0 * (df_edges["lon_s"][edge] - (-87.61945))) ** 2 + (69.0 * (df_edges["lat_s"][edge] - 41.86751)) ** 2)
            dist_t = np.sqrt((51.0 * (df_edges["lon_t"][edge] - (-87.61945))) ** 2 + (69.0 * (df_edges["lat_t"][edge] - 41.86751)) ** 2)
            if dist_s <= limit or dist_t <= limit:
                max_dist = max(dist_s, dist_t)
                xx = max([np.random.uniform(0.5, 3) * (limit - max_dist), 0])
                nd_costs[scenario][edge] -= xx
    for scenario in yellow:
        for edge in df_edges.index:
            limit = 8
            dist_s = np.sqrt((51.0 * (df_edges["lon_s"][edge] - (-87.65668))) ** 2 + (69.0 * (df_edges["lat_s"][edge] - 41.86700)) ** 2)
            dist_t = np.sqrt((51.0 * (df_edges["lon_t"][edge] - (-87.65668))) ** 2 + (69.0 * (df_edges["lat_t"][edge] - 41.86700)) ** 2)
            if dist_s <= limit or dist_t <= limit:
                max_dist = max(dist_s, dist_t)
                xx = max([np.random.uniform(1, 2.5) * (limit - max_dist), 0])
                nd_costs[scenario][edge] -= xx
    for scenario in green:
        for edge in df_edges.index:
            limit = 5
            dist_s = np.sqrt((51.0 * (df_edges["lon_s"][edge] - (-87.61945))) ** 2 + (69.0 * (df_edges["lat_s"][edge] - 41.86751)) ** 2)
            dist_t = np.sqrt((51.0 * (df_edges["lon_t"][edge] - (-87.61945))) ** 2 + (69.0 * (df_edges["lat_t"][edge] - 41.86751)) ** 2)
            limit_2 = 4
            dist_s_2 = np.sqrt((51.0 * (df_edges["lon_s"][edge] - (-87.66839))) ** 2 + (69.0 * (df_edges["lat_s"][edge] - 41.93240)) ** 2)
            dist_t_2 = np.sqrt((51.0 * (df_edges["lon_t"][edge] - (-87.66839))) ** 2 + (69.0 * (df_edges["lat_t"][edge] - 41.93240)) ** 2)
            if dist_s <= limit or dist_t <= limit:
                max_dist = max(dist_s, dist_t)
                xx = max([np.random.uniform(0.5, 4) * (limit - max_dist), 0])
                nd_costs[scenario][edge] -= xx
            if dist_s_2 <= limit or dist_t_2 <= limit_2:
                max_dist = max(dist_s_2, dist_t_2)
                xx = max([np.random.uniform(0.5, 4) * (limit_2 - max_dist), 0])
                nd_costs[scenario][edge] -= xx
    nd_costs[nd_costs < 3] = 3
    df_speed = copy.deepcopy(pd.DataFrame(nd_costs, columns=range(no_att)))

    for color in [blue, red, yellow, green]:
        color_list = []
        mean_costs = df_speed.iloc[color].mean()
        for edge in df_edges.index:
            if mean_costs[edge] >= 18:
                color_list.append("black")
            elif mean_costs[edge] >= 16:
                color_list.append("gold")
            elif mean_costs[edge] >= 14:
                color_list.append("orange")
            elif mean_costs[edge] >= 10:
                color_list.append("red")
            else:
                color_list.append("darkred")
        # create graph object
        list_edges = []
        graph = nx.DiGraph()
        for ind_list, node_ind in enumerate(df_nodes.index):
            graph.add_node(node_ind, sector=label[ind_list])
        for edge_ind in df_edges.index:
            graph.add_edge(df_edges["s"][edge_ind], df_edges["t"][edge_ind], edg_ind=edge_ind,
                           wavg=df_speed[edge_ind].mean(), color=color_list[edge_ind])
            list_edges.append((df_edges["s"][edge_ind], df_edges["t"][edge_ind]))

    for e in df_edges.index:
        nd_costs[:, e] = df_edges["len"][e] / nd_costs[:, e]
    df_costs = pd.DataFrame(nd_costs, columns=range(no_att))

    # add meta data
    df_costs[ddd] = [0, 4, 6, 2, 6, 1, 3, 0, 4, 5]          # day
    df_costs[ttt] = [23, 28, 26, 20, 8, 8, 17, 10, 13, 11]  # time
    df_costs[int1] = [1,   1,  1,  1, 0, 0,  0,  1,  1,  1]
    df_costs[int2] = [1,   1,  1,  0, 0, 0,  0, 0,   0,  0]
    c_train = df_costs
    c_test = df_costs
    sectors = range(11)
    list_edge_indices = list(c_train.columns)
    dict_c_to_e = dict(zip(list_edge_indices, list_edges))

    return graph, c_train, c_test, sectors, dict_c_to_e, df_speed, df_nodes


def make_art_tree():
    tree = cl.DTree(2, symmetry, "artificial")
    tree.threshold1 = 0.5
    tree.threshold2 = 4.5
    tree.threshold3 = 0.5
    tree.feature1 = int1
    tree.feature2 = ddd
    tree.feature3 = int2
    tree.meta_sol1 = [(0, 2), (1, 3), (2, 9), (3, 10), (4, 7), (5, 8)]
    tree.meta_sol2 = [(0, 2), (1, 3), (2, 4), (3, 1), (4, 5), (5, 7), (6, 8)]
    tree.meta_sol3 = [(0, 2), (1, 3), (2, 1), (3, 5), (4, 7), (5, 8)]
    tree.meta_sol4 = [(0, 2), (1, 3), (2, 4), (3, 1), (4, 0), (5, 6), (6, 8)]
    return tree


def helper_meta(tree):
    if tree.feature1 == 0:
        tree.feature1 = ddd
    else:
        tree.feature1 = ttt
    if tree.feature2 == 0:
        tree.feature2 = ddd
    else:
        tree.feature2 = ttt
    if tree.feature3 == 0:
        tree.feature3 = ddd
    else:
        tree.feature3 = ttt
    return tree


def grid_clustering(df_nodes):
    cluster = [[[-87.66542, -86], [41.82529, 41.90887], 0], [[-87.742, -87.66542], [41.82317, 41.90887], 1],
               [[-87.80730, -86], [41.95938, 43], 2], [[-88, -87.80730], [41.98998, 43], 2],
               [[-87.80730, -87.72634], [41.90887, 41.95938], 3], [[-88, -87.80730], [41.90887, 41.98998], 3],
               [[-87.72634, 86], [41.90887, 41.95938], 4], [[-87.741, -87.66345], [41.74832, 41.82317], 5],
               [[-87.66345, -86], [41.75039, 41.82529], 6], [[-88, -87.66252], [41, 41.74832], 7],
               [[-87.66252, -86], [41, 41.75039], 8], [[-88, -87.742], [41.82317, 41.90887], 9],
               [[-88, -87.741], [41.74832, 41.82317], 10]]
    label = []
    for index, row in df_nodes.iterrows():
        assigned = False
        for cl in cluster:
            if cl[0][0] <= row["lon"] < cl[0][1] and cl[1][0] < row["lat"] <= cl[1][1]:
                assigned = True
                label.append(cl[2])
        if not assigned:
            label.append(12)

    return label


# ++++++++++ functions for training ++++++++++
def solve_sp_one_micro(graph, c, source, sink):
    sums = c.sum(axis=0)
    df_costs_sum = pd.DataFrame(sums).T

    m = Model(name="sp_one_micro")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    micro_sol = []
    x = m.addVars(graph.edges, vtype=GRB.BINARY)
    m.setObjective(quicksum(x[e] * df_costs_sum[graph.edges[e]["edg_ind"]][0] for e in graph.edges))
    m.addConstr(quicksum(x[e] for e in graph.out_edges(source)) - quicksum(x[e] for e in graph.in_edges(source)) == 1, name="out_s")
    m.addConstrs((quicksum(x[e] for e in graph.in_edges(v)) - quicksum(x[e] for e in graph.out_edges(v)) == 0
                  for v in graph.nodes if v not in (source, sink)), name="flow_cons")
    m.addConstr(quicksum(x[e] for e in graph.in_edges(sink)) == 1, name="in_t")
    m.optimize()

    for i, v in x.items():
        if v.x > 0.5:
            micro_sol.append(graph.edges[i]["edg_ind"])

    return m.ObjVal, micro_sol


def lh_heuristic(graph, costs, source, sink, solutions, no_leaves, graph2, d_c_e):
    # determine the meta path of every solution
    meta_solutions = []
    for solution in solutions:
        meta_sol = []
        finished = False
        for e in solution:
            # find the first edge
            ind = 0
            if e[0] == source:
                # add its sector
                meta_sol.append((ind, graph.nodes[e[0]]["sector"]))
                next_node = e[1]
        while not finished:
            for e in solution:
                if e[0] == next_node:
                    # add only if sector != last sector in list
                    if graph.nodes[next_node]["sector"] != meta_sol[-1][1]:
                        ind += 1
                        meta_sol.append((ind, graph.nodes[e[0]]["sector"]))
                    next_node = e[1]
                    # check if the next node is the sink
                    if next_node == sink:
                        if graph.nodes[next_node]["sector"] != meta_sol[-1][1]:
                            ind += 1
                            meta_sol.append((ind, graph.nodes[next_node]["sector"]))
                        # if sink terminate loop
                        finished = True
        meta_solutions.append(meta_sol)

    # get rid of duplicate meta solutions
    meta_sol_sets = set(map(tuple, meta_solutions))
    meta_solutions_cleaned = list(map(list, meta_sol_sets))

    # calculate objective for every combination of scenario and meta solution
    obj_val_matrix = np.zeros((len(costs), len(meta_solutions_cleaned)))
    for scenario in costs.index:
        for idx, meta_solution in enumerate(meta_solutions_cleaned):
            obj_val = find_sp_w_rest(graph, costs.iloc[scenario, :], meta_solution, source, sink, False, graph2, d_c_e)
            obj_val_matrix[scenario][idx] = obj_val

    label = []
    gap = 0.0
    # if number of meta solutions is >= number of leaves, determine the best ones
    if len(meta_solutions_cleaned) > no_leaves:
        m = Model(name="ip1_heuristic")
        m.Params.OutputFlag = 0
        m.setParam('TimeLimit', global_time_limit)
        scens = costs.index
        sols = range(len(meta_solutions_cleaned))
        x = m.addVars(scens, sols, vtype=GRB.INTEGER, name="x")
        y = m.addVars(sols, vtype=GRB.INTEGER, name="y")
        m.setObjective(quicksum(obj_val_matrix[sc][so]*x[sc, so] for sc in scens for so in sols))
        m.addConstrs((quicksum(x[sc, so] for so in sols) == 1 for sc in scens), name="assign")
        m.addConstrs((x[sc, so] <= y[so] for so in sols for sc in scens), name="activate")
        m.addConstr(quicksum(y[so] for so in sols) <= no_leaves, name="no_sols")
        m.optimize()
        # get the best solution for each scenario
        for (i, j), v in x.items():
            if v.X > 0.9:
                label.append(j)
        gap = m.MIPGap

    else:
        # get the best solution for each scenario
        for scenario in costs.index:
            label.append(np.argmin(obj_val_matrix[scenario]))

    structure_tree = cl.DTree(int(no_leaves/2), symmetry, "heu_sk")
    if no_leaves == 2:
        dt = DecisionTreeClassifier(max_depth=1)
        dt.fit(costs[[ddd, ttt]], pd.Series(label))

        structure = [[], [], [0, 0]]
        # dummy values
        structure[0] = [0]
        structure[1] = [0]
        structure[2][0] = np.argmax(dt.tree_.value[0])
        structure[2][1] = np.argmax(dt.tree_.value[0])

        # check if node 0 is NOT a leaf
        if not dt.tree_.children_left[0] == dt.tree_.children_right[0]:
            structure[0][0] = dt.tree_.feature[0]
            structure[1][0] = dt.tree_.threshold[0]
            structure[2][0] = np.argmax(dt.tree_.value[dt.tree_.children_left[0]])
            structure[2][1] = np.argmax(dt.tree_.value[dt.tree_.children_right[0]])

        # map prediction of the tree on solutions
        for leaf in [0, 1]:
            ind = dt.classes_[structure[2][leaf]]
            structure[2][leaf] = meta_solutions_cleaned[ind]

        # adjust structure to fit in our framework
        structure_tree.feature1 = structure[0][0]
        structure_tree.threshold1 = structure[1][0]
        structure_tree.meta_sol1 = structure[2][0]
        structure_tree.meta_sol2 = structure[2][1]

        return structure_tree, gap

    else:
        dt = DecisionTreeClassifier(max_depth=2)
        dt.fit(costs[[ddd, ttt]], pd.Series(label))

        structure = [[], [], [0, 0, 0, 0]]
        # dummy values
        structure[0] = [0, 0, 0]
        structure[1] = [0, 0, 0]
        structure[2][0] = np.argmax(dt.tree_.value[0])
        structure[2][1] = np.argmax(dt.tree_.value[0])
        structure[2][2] = np.argmax(dt.tree_.value[0])
        structure[2][3] = np.argmax(dt.tree_.value[0])

        # check if node 0 is NOT a leaf
        if not dt.tree_.children_left[0] == dt.tree_.children_right[0]:
            structure[0][0] = dt.tree_.feature[0]
            structure[1][0] = dt.tree_.threshold[0]
            # check if node 1 is NOT a leaf
            if not dt.tree_.children_left[dt.tree_.children_left[0]] == dt.tree_.children_right[dt.tree_.children_left[0]]:
                structure[0][1] = dt.tree_.feature[dt.tree_.children_left[0]]
                structure[1][1] = dt.tree_.threshold[dt.tree_.children_left[0]]
                structure[2][0] = np.argmax(dt.tree_.value[dt.tree_.children_left[dt.tree_.children_left[0]]])
                structure[2][1] = np.argmax(dt.tree_.value[dt.tree_.children_right[dt.tree_.children_left[0]]])
            else:
                structure[2][0] = np.argmax(dt.tree_.value[dt.tree_.children_left[0]])
                structure[2][1] = np.argmax(dt.tree_.value[dt.tree_.children_left[0]])
            # check if node 2 is NOT a leaf
            if not dt.tree_.children_left[dt.tree_.children_right[0]] == dt.tree_.children_right[
                dt.tree_.children_right[0]]:
                structure[0][2] = dt.tree_.feature[dt.tree_.children_right[0]]
                structure[1][2] = dt.tree_.threshold[dt.tree_.children_right[0]]
                structure[2][2] = np.argmax(dt.tree_.value[dt.tree_.children_left[dt.tree_.children_right[0]]])
                structure[2][3] = np.argmax(dt.tree_.value[dt.tree_.children_right[dt.tree_.children_right[0]]])
            else:
                structure[2][2] = np.argmax(dt.tree_.value[dt.tree_.children_right[0]])
                structure[2][3] = np.argmax(dt.tree_.value[dt.tree_.children_right[0]])

        # map prediction of the tree on solutions
        for leaf in [0, 1, 2, 3]:
            ind = dt.classes_[structure[2][leaf]]
            structure[2][leaf] = meta_solutions_cleaned[ind]

        structure_tree.feature1 = structure[0][0]
        structure_tree.feature2 = structure[0][1]
        structure_tree.feature3 = structure[0][2]
        structure_tree.threshold1 = structure[1][0]
        structure_tree.threshold2 = structure[1][1]
        structure_tree.threshold3 = structure[1][2]
        structure_tree.meta_sol1 = structure[2][0]
        structure_tree.meta_sol2 = structure[2][1]
        structure_tree.meta_sol3 = structure[2][2]
        structure_tree.meta_sol4 = structure[2][3]

        return structure_tree, gap


def reformat(meta_sol):
    new_meta_sol = []
    counter = 0
    for tup in meta_sol:
        if counter == tup[0]:
            new_meta_sol.append(tup)
            counter += 1
    return new_meta_sol


def solve_sp_global_4_ART(graph, costs, sectors, source, sink, max_sectors, graph2):
    g2 = graph2

    # Preparing parameter and model
    m = Model(name="sp_glob_4")
    m.Params.OutputFlag = 0
    F = sectors  # Features
    N = range(len(costs[0]))  # Scenarios
    K = range(4)  # Leaves
    n = range(len(costs.columns))  # Edges in the original graph
    br = [ddd, ttt, int1, int2]
    S = [[2, 3], [1, 3]]
    A_L = [[0, 1], [0], [2], []]
    A_R = [[], [1], [0], [0, 2]]

    if symmetry:
        Q = range(2)  # Queries
    else:
        Q = range(3)

    Delta = range(max_sectors)
    Delta2 = range(max_sectors-1)

    # calculating M and epsilon
    epsilon = 0.3
    M = 100

    # Variables
    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    x = m.addVars(N, n, Delta, vtype=GRB.BINARY, name="x")
    y = m.addVars(Delta, F, K, vtype=GRB.BINARY, name="y")
    d = m.addVars(br, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")

    # Objective and constraints
    m.setObjective(quicksum(costs[e][j] * x[j, e, delta] for j in N for e in n for delta in Delta))
    m.addConstrs((quicksum(l[j, k] for k in K) == 1 for j in N), name="assign_data_leaf")
    m.addConstrs((quicksum(d[e, q] for e in br) == 1 for q in Q), name="branching_feature")
    if symmetry:
        m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in br) <= b[q] - epsilon + M * quicksum(l[j, k] for k in S[q]) for j in N for q in Q), name="left_sym")
        m.addConstrs((b[q] + epsilon - M * (1-quicksum(l[j, k] for k in S[q])) <= quicksum(costs[e][j] * d[e, q] for e in br) for j in N for q in Q), name="right_sym")
    else:
        m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in br) <= b[q] - epsilon + M * (1-l[j, k]) for k in K for j in N for q in A_L[k]), name="left_not_sym")
        m.addConstrs((b[q] + epsilon <= quicksum(costs[e][j] * d[e, q] for e in br) + M * (1-l[j, k]) for k in K for j in N for q in A_R[k]), name="right_not_sym")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_in(source, 0))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_out(source, 0)) == -1 for j in N), name="flow_source")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta-1] for e in g2.e_in_dif(v, delta))
                  + quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_in_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_dif(v, delta)) == 0
                  for j in N for delta in Delta for v in (v for v in graph.nodes if v not in (source, sink))), name="flow_conservation")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(sink, delta))
                  -quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_out(sink, delta)) == 1 for j in N), name="flow_sink")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(v, delta)) <= 1 for j in N for v in graph.nodes), name="node_only_once")
    m.addConstrs((quicksum(y[delta, f, k] for f in F) <= 1 for delta in Delta for k in K), name="copy_assignment")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= 1/2 * (y[delta, g2.features(e)[0], k] + y[delta+1, g2.features(e)[1], k]) + (1 - l[j, k]) for delta in Delta2 for e in g2.e_ex() for k in K for j in N), name="test")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= (1 - quicksum(y[delta+1, f, k] for f in F)) + (1 - l[j, k]) for delta in Delta2 for k in K for j in N for e in g2.e_in_same(sink)), name="regulation_layer1")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta - 1] <= (1 - quicksum(y[delta+1, f, k] for f in F)) + (1 - l[j, k]) for delta in Delta2 for k in K for j in N for e in g2.e_in_dif(sink, delta)), name="regulation_layer2")
    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(2, symmetry, "glob_4_FIX")

    assgnmnt = []
    for i in N:
        for k in K:
            if l[i,k].X >= 0.5:
                assgnmnt.append(k)

    for (i), v in d.items():
        if v.X > 0.1:
            if i[1] == 0:
                structure_tree.feature1 = i[0]
            if i[1] == 1:
                structure_tree.feature2 = i[0]
            if i[1] == 2:
                structure_tree.feature3 = i[0]
    for i, v in b.items():
        if i == 0:
            structure_tree.threshold1 = v.X
        if i == 1:
            structure_tree.threshold2 = v.X
        if i == 2:
            structure_tree.threshold3 = v.X
    for i, v in y.items():
        if v.x >= 0.1:
            if i[2] == 0:
                structure_tree.meta_sol1.append((i[0], i[1]))
            elif i[2] == 1:
                structure_tree.meta_sol2.append((i[0], i[1]))
            elif i[2] == 2:
                structure_tree.meta_sol3.append((i[0], i[1]))
            elif i[2] == 3:
                structure_tree.meta_sol4.append((i[0], i[1]))
    structure_tree.meta_sol1 = reformat(structure_tree.meta_sol1)
    structure_tree.meta_sol2 = reformat(structure_tree.meta_sol2)
    structure_tree.meta_sol3 = reformat(structure_tree.meta_sol3)
    structure_tree.meta_sol4 = reformat(structure_tree.meta_sol4)
    return m.ObjVal, m.MIPGap, structure_tree


def solve_sp_global_4(graph, costs, sectors, source, sink, max_sectors, graph2):
    g2 = graph2

    # Preparing parameter and model
    m = Model(name="sp_glob_4")
    m.Params.OutputFlag = 0
    F = sectors  # Sol. feats
    N = range(len(costs[0]))  # Scenarios
    K = range(4)  # Leaves
    n = range(len(costs.columns))  # Edges in the original graph
    br = [ddd, ttt]
    S = [[2, 3], [1, 3]]
    A_L = [[0, 1], [0], [2], []]
    A_R = [[], [1], [0], [0, 2]]

    if symmetry:
        Q = range(2)  # Queries
    else:
        Q = range(3)

    Delta = range(max_sectors)
    Delta2 = range(max_sectors-1)
    epsilon = 0.3
    M = 100

    # Variables
    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    x = m.addVars(N, n, Delta, vtype=GRB.BINARY, name="x")
    y = m.addVars(Delta, F, K, vtype=GRB.BINARY, name="y")
    d = m.addVars(br, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")

    # Objective and constraints
    m.setObjective(quicksum(costs[e][j] * x[j, e, delta] for j in N for e in n for delta in Delta))
    m.addConstrs((quicksum(l[j, k] for k in K) == 1 for j in N), name="assign_data_leaf")
    m.addConstrs((quicksum(d[e, q] for e in br) == 1 for q in Q), name="branching_feature")
    if symmetry:
        m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in br) <= b[q] - epsilon + M * quicksum(l[j, k] for k in S[q]) for j in N for q in Q), name="left_sym")
        m.addConstrs((b[q] + epsilon - M * (1-quicksum(l[j, k] for k in S[q])) <= quicksum(costs[e][j] * d[e, q] for e in br) for j in N for q in Q), name="right_sym")
    else:
        m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in br) <= b[q] - epsilon + M * (1-l[j, k]) for k in K for j in N for q in A_L[k]), name="left_not_sym")
        m.addConstrs((b[q] + epsilon <= quicksum(costs[e][j] * d[e, q] for e in br) + M * (1-l[j, k]) for k in K for j in N for q in A_R[k]), name="right_not_sym")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_in(source, 0))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_out(source, 0)) == -1 for j in N), name="flow_source")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta-1] for e in g2.e_in_dif(v, delta))
                  + quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_in_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_dif(v, delta)) == 0
                  for j in N for delta in Delta for v in (v for v in graph.nodes if v not in (source, sink))), name="flow_conservation")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(sink, delta))
                  -quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_out(sink, delta)) == 1 for j in N), name="flow_sink")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(v, delta)) <= 1 for j in N for v in graph.nodes), name="node_only_once")
    m.addConstrs((quicksum(y[delta, f, k] for f in F) <= 1 for delta in Delta for k in K), name="copy_assignment")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= 1/2 * (y[delta, g2.features(e)[0], k] + y[delta+1, g2.features(e)[1], k]) + (1 - l[j, k]) for delta in Delta2 for e in g2.e_ex() for k in K for j in N), name="test")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= (1 - quicksum(y[delta+1, f, k] for f in F)) + (1 - l[j, k]) for delta in Delta2 for k in K for j in N for e in g2.e_in_same(sink)), name="regulation_layer1")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta - 1] <= (1 - quicksum(y[delta+1, f, k] for f in F)) + (1 - l[j, k]) for delta in Delta2 for k in K for j in N for e in g2.e_in_dif(sink, delta)), name="regulation_layer2")
    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(2, symmetry, "glob_4")

    assgnmnt = []
    for i in N:
        for k in K:
            if l[i,k].X >= 0.5:
                assgnmnt.append(k)

    for (i), v in d.items():
        if v.X > 0.1:
            if i[1] == 0:
                structure_tree.feature1 = i[0]
            if i[1] == 1:
                structure_tree.feature2 = i[0]
            if i[1] == 2:
                structure_tree.feature3 = i[0]
    for i, v in b.items():
        if i == 0:
            structure_tree.threshold1 = v.X
        if i == 1:
            structure_tree.threshold2 = v.X
        if i == 2:
            structure_tree.threshold3 = v.X
    for i, v in y.items():
        if v.x >= 0.1:
            if i[2] == 0:
                structure_tree.meta_sol1.append((i[0], i[1]))
            elif i[2] == 1:
                structure_tree.meta_sol2.append((i[0], i[1]))
            elif i[2] == 2:
                structure_tree.meta_sol3.append((i[0], i[1]))
            elif i[2] == 3:
                structure_tree.meta_sol4.append((i[0], i[1]))
    structure_tree.meta_sol1 = reformat(structure_tree.meta_sol1)
    structure_tree.meta_sol2 = reformat(structure_tree.meta_sol2)
    structure_tree.meta_sol3 = reformat(structure_tree.meta_sol3)
    structure_tree.meta_sol4 = reformat(structure_tree.meta_sol4)
    return m.ObjVal, m.MIPGap, structure_tree


def change_format_micro_sol(sol, no_edges):
    sol_new = [0 for _ in range(no_edges)]
    for entry in sol:
        sol_new[entry] = 1
    return sol_new


# ++++++++++ functions for testing ++++++++++
def find_sp_opt(graph, c, source, sink, get_paths):
    paths = []
    objectives = []
    # Solve the shortest path problem for every scenario
    if isinstance(c, pd.DataFrame):
        for scenario in c.index:
            m = Model("sp_df")
            m.Params.OutputFlag = 0
            x = m.addVars(graph.edges, vtype=GRB.BINARY)
            m.setObjective(quicksum(x[edge]*c[graph.edges[edge]["edg_ind"]][scenario] for edge in graph.edges))
            m.addConstr(quicksum(x[i] for i in graph.out_edges(source)) == 1, name="out_s")
            m.addConstr(quicksum(x[i] for i in graph.in_edges(source)) == 0, name="in_s")
            m.addConstrs((quicksum(x[i] for i in graph.in_edges(k))
                         - quicksum(x[j] for j in graph.out_edges(k)) == 0
                         for k in (k for k in graph.nodes if k not in (source, sink))), name="flow_cons")
            m.addConstr(quicksum(x[i] for i in graph.in_edges(sink)) == 1, name="in_t")
            m.optimize()
            objectives.append(m.ObjVal)

            # Extract the shortest path if demanded
            if get_paths:
                path = []
                for (i), v in x.items():
                    if v.X > 0.9:
                        path.append(i)
                paths.append(path)

    elif isinstance(c, pd.Series):
        m = Model("sp_s")
        m.Params.OutputFlag = 0
        x = m.addVars(graph.edges, vtype=GRB.BINARY)
        m.setObjective(quicksum(x[edge] * c[graph.edges[edge]["edg_ind"]] for edge in graph.edges))
        m.addConstr(quicksum(x[i] for i in graph.out_edges(source)) == 1, name="out_s")
        m.addConstr(quicksum(x[i] for i in graph.in_edges(source)) == 0, name="in_s")
        m.addConstrs((quicksum(x[i] for i in graph.in_edges(k)) - quicksum(x[j] for j in graph.out_edges(k)) == 0
                      for k in (k for k in graph.nodes if k not in (source, sink))), name="flow_cons")
        m.addConstr(quicksum(x[i] for i in graph.in_edges(sink)) == 1, name="in_t")
        m.optimize()
        objectives.append(m.ObjVal)

    objectives_cum = sum(objectives)
    if get_paths:
        return objectives_cum, paths, objectives
    else:
        return objectives_cum, objectives


def find_sp_w_rest(graph, c, meta_solutions, source, sink, get_paths, graph2, d_c_e, test_var=False):
    paths = []
    objectives = []
    # Solve the shortest path problem with restrictions for every scenario
    if isinstance(c, pd.DataFrame):
        for scenario in c.index:
            m = Model("sp_df")
            n = c.columns
            m.Params.OutputFlag = 0
            layers = meta_solutions[scenario]
            ind_layer = range(len(layers))
            x = m.addVars(n, ind_layer, vtype=GRB.BINARY, name="x")
            m.setObjective(quicksum(x[graph.edges[e]["edg_ind"], delta]*c[graph.edges[e]["edg_ind"]][scenario] for e in graph.edges for delta in ind_layer))
            m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], 0] for e in graph2.e_in(source, 0))
                         - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in graph2.e_out_same(source))
                         - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in (e for e in graph2.e_out_dif(source, 0) if
                                                                              graph.nodes[e[1]]["sector"] == layers[1][1])) == -1), name="flow_source")
            m.addConstrs((quicksum(x[graph.edges[e]["edg_ind"], delta - 1] for e in (e for e in graph2.e_in_dif(v, delta) if graph.nodes[e[0]]["sector"] == layers[delta-1][1]))
                          + quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_in_same(v))
                          - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_out_same(v))
                          - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in (e for e in graph2.e_out_dif(v, delta, True, max(ind_layer)) if graph.nodes[e[1]]["sector"] == layers[delta+1][1])) == 0
                          for delta in ind_layer for v in (v for v in graph.nodes if
                                                           v not in (source, sink) and graph.nodes[v]["sector"] == layers[delta][1])), name="flow_conservation")
            m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-1]] for e in graph2.e_in_same(sink))
                         + quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-2]] for e in
                                    (e for e in graph2.e_in_dif(sink, ind_layer[-1])
                                     if graph.nodes[e[0]]["sector"] == layers[-2][1])) == 1), name="flow_sink")
            m.addConstrs(
                (quicksum(x[graph.edges[e]["edg_ind"], delta] for delta in ind_layer for e in graph2.e_in(v, delta)) <= 1
                 for v in graph.nodes), name="node_only_once")
            m.optimize()
            objectives.append(m.ObjVal)

            # Extract the shortest path
            path = []
            for (i), v in x.items():
                if v.X > 0.9:
                    path.append(i)
            paths.append(path)

    elif isinstance(c, pd.Series):
        m = Model("sp_ser")
        n = range(len(c))
        m.Params.OutputFlag = 0
        layers = meta_solutions
        ind_layer = range(len(layers))
        x = m.addVars(n, ind_layer, vtype=GRB.BINARY, name="x")
        m.setObjective(quicksum(
            x[graph.edges[e]["edg_ind"], delta] * c[graph.edges[e]["edg_ind"]] for e in graph.edges for delta in
            ind_layer))
        m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], 0] for e in graph2.e_in(source, 0))
                     - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in graph2.e_out_same(source))
                     - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in (e for e in graph2.e_out_dif(source, 0) if
                                                                          graph.nodes[e[1]]["sector"] == layers[1][1])) == -1), name="flow_source")
        m.addConstrs((quicksum(x[graph.edges[e]["edg_ind"], delta - 1] for e in (e for e in graph2.e_in_dif(v, delta) if
                                                                                 graph.nodes[e[0]]["sector"] == layers[delta - 1][1]))
                      + quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_in_same(v))
                      - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_out_same(v))
                      - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in
                                 (e for e in graph2.e_out_dif(v, delta, True, max(ind_layer)) if
                                  graph.nodes[e[1]]["sector"] == layers[delta + 1][1])) == 0
                      for delta in ind_layer for v in (v for v in graph.nodes if v not in (source, sink) and graph.nodes[v]["sector"] ==
                                                       layers[delta][1])), name="flow_conservation")
        m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-1]] for e in graph2.e_in_same(sink))
                     + quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-2]] for e in
                                (e for e in graph2.e_in_dif(sink, ind_layer[-1])
                                 if graph.nodes[e[0]]["sector"] == layers[-2][1])) == 1), name="flow_sink")
        m.addConstrs(
            (quicksum(x[graph.edges[e]["edg_ind"], delta] for delta in ind_layer for e in graph2.e_in(v, delta)) <= 1
             for v in graph.nodes), name="node_only_once")
        m.optimize()
        objectives.append(m.ObjVal)

        # Extract the shortest path if demanded
        path=[]
        for (i), v in x.items():
            if v.X > 0.9:
                path.append(i)
        paths.append(path)

    objectives_cum = sum(objectives)
    if get_paths:
        return objectives_cum, paths
    else:
        return objectives_cum


def test_global(graph, costs, source, sink, structure_tree, graph2, d_c_e, test_var=False):
    st = structure_tree
    if st.depth == 2:
        visited_sectors = [st.meta_sol1, st.meta_sol2, st.meta_sol3, st.meta_sol4]
    elif st.depth == 1:
        visited_sectors = [st.meta_sol1, st.meta_sol2]

    metas = []
    predictions = []
    test = []
    assignment = []

    for ind, list_m in enumerate(visited_sectors):
        temp = []
        for i in range(len(list_m)):
            temp.append(visited_sectors[ind][i][1])
        metas.append(temp)

    if st.depth == 2:
        for scenario in range(len(costs)):
            q0 = False
            q1 = False
            q2 = False
            if costs[st.feature1][scenario] <= st.threshold1:
                q0 = True
            if costs[st.feature2][scenario] <= st.threshold2:
                q1 = True
            if costs[st.feature3][scenario] <= st.threshold3:
                q2 = True

            if st.symmetry:
                q2 = q1
            if q0 and q1:
                # Leaf 0
                predictions.append(metas[0])
                test.append(visited_sectors[0])
                assignment.append(0)
            if q0 and not q1:
                # Leaf 1
                predictions.append(metas[1])
                test.append(visited_sectors[1])
                assignment.append(1)
            if not q0 and q2:
                # Leaf 2
                predictions.append(metas[2])
                test.append(visited_sectors[2])
                assignment.append(2)
            if not q0 and not q2:
                # Leaf 3
                predictions.append(metas[3])
                test.append(visited_sectors[3])
                assignment.append(3)

    elif st.depth == 1:
        for scenario in range(len(costs)):
            if costs[st.feature1][scenario] <= st.threshold1:
                predictions.append(metas[0])
                test.append(visited_sectors[0])
                assignment.append(0)
            else:
                predictions.append(metas[1])
                test.append(visited_sectors[1])
                assignment.append(1)

    cumulated_objective, paths_used = find_sp_w_rest(graph, costs, test, source, sink, True, graph2, d_c_e, test_var=test_var)

    return cumulated_objective, paths_used, assignment


def test_sp_one_micro(c, one_micro):
    objective = 0
    no_scenarios = len(c.index)
    for scenario in range(no_scenarios):
        for ind_choose_edge in one_micro:
            objective += c[ind_choose_edge][scenario]
    return objective


def get_meta_from_micro4(graph, structure_tree, source, sink, dict_c_to_e):
    st = structure_tree
    if st.depth == 1:
        micro_sols = [st.solution1, st.solution2]
    else:
        micro_sols = [st.solution1, st.solution2, st.solution3, st.solution4]
    for ind_sol, micro_sol in enumerate(micro_sols):
        edges = []
        for ind_entry, entry in enumerate(micro_sol):
            if entry >= 0.9:
                edges.append(dict_c_to_e[ind_entry])
        meta_sol = []
        finished = False
        for e in edges:
            # find the first edge
            ind = 0
            if e[0] == source:
                # add its sector
                meta_sol.append((ind, graph.nodes[e[0]]["sector"]))
                next_node = e[1]
        while not finished:
            for e in edges:
                if e[0] == next_node:
                    # add only if sector != last sector in list
                    if graph.nodes[next_node]["sector"] != meta_sol[-1][1]:
                        ind += 1
                        meta_sol.append((ind, graph.nodes[e[0]]["sector"]))
                    next_node = e[1]
                    # check if the next node is the sink
                    if next_node == sink:
                        if graph.nodes[next_node]["sector"] != meta_sol[-1][1]:
                            ind += 1
                            meta_sol.append((ind, graph.nodes[next_node]["sector"]))
                        # if sink terminate loop
                        finished = True
        st.add_meta_path(ind_sol+1, meta_sol)
    return st


def test_on_micro(c_test, structure_tree):
    st = structure_tree
    list_solutions = []
    obj_cum = 0

    if st.depth == 2:
        for scenario in range(len(c_test)):
            q0 = False
            q1 = False
            q2 = False
            if c_test[st.feature1][scenario] <= st.threshold1:
                q0 = True
            if c_test[st.feature2][scenario] <= st.threshold2:
                q1 = True
            if c_test[st.feature3][scenario] <= st.threshold3:
                q2 = True
            if st.symmetry:
                q2 = q1
            if q0 and q1:
                # Leaf 0
                list_solutions.append(st.solution1)
                for e_ind, val in enumerate(st.solution1):
                    obj_cum += c_test[e_ind][scenario]*val
            if q0 and not q1:
                # Leaf 1
                list_solutions.append(st.solution2)
                for e_ind, val in enumerate(st.solution2):
                    obj_cum += c_test[e_ind][scenario]*val
            if not q0 and q2:
                # Leaf 2
                list_solutions.append(st.solution3)
                for e_ind, val in enumerate(st.solution3):
                    obj_cum += c_test[e_ind][scenario]*val
            if not q0 and not q2:
                # Leaf 3
                list_solutions.append(st.solution4)
                for e_ind, val in enumerate(st.solution4):
                    obj_cum += c_test[e_ind][scenario]*val

    if st.depth == 1:
        for scenario in range(len(c_test)):
            if c_test[st.feature1][scenario] <= st.threshold1:
                list_solutions.append(st.solution1)
                for e_ind, val in enumerate(st.solution1):
                    obj_cum += c_test[e_ind][scenario]*val
            else:
                list_solutions.append(st.solution2)
                for e_ind, val in enumerate(st.solution2):
                    obj_cum += c_test[e_ind][scenario]*val

    return obj_cum


def solve_sp_micro_4(graph, costs, source, sink):
    m = Model("dt_sp")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    E = graph.edges
    N = range(len(costs[0]))  # Scenarios
    K = range(4)  # Leaves
    n = range(len(costs.columns))  # Edges in the original graph
    A_L = [[0, 1], [0], [2], []]
    A_R = [[], [1], [0], [0, 2]]
    S = [[2, 3], [1, 3]]
    br = [ddd, ttt]

    if symmetry:
        Q = range(2)  # Queries
    else:
        Q = range(3)

    epsilon = .3
    M = 100

    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    x = m.addVars(n, K, vtype=GRB.BINARY, name="x")
    a = m.addVars(N, K, vtype=GRB.BINARY, name="a")
    d = m.addVars(br, Q, vtype=GRB.BINARY, name="d")

    m.setObjective(quicksum(a[j, k] * costs[graph.edges[e]["edg_ind"]][j] * x[graph.edges[e]["edg_ind"], k] for e in E for k in K for j in N), GRB.MINIMIZE)

    # construction of the tree
    m.addConstrs(quicksum(a[j, k] for k in K) == 1 for j in N)
    m.addConstrs(quicksum(d[e, q] for e in br) == 1 for q in Q)
    if symmetry:
        m.addConstrs(quicksum(costs[e][j] * d[e, q] for e in br) <= b[q] - epsilon + M * quicksum(a[j, k] for k in S[q]) for q in Q for j in N)
        m.addConstrs(b[q] + epsilon - M * (1 - quicksum(a[j, k] for k in S[q])) <= quicksum(costs[e][j] * d[e, q] for e in br) for q in Q for j in N)
    else:
        m.addConstrs(quicksum(costs[e][j] * d[e, q] for e in br) <= b[q] - epsilon + M * (1-a[j, k]) for k in K for j in N for q in A_L[k])
        m.addConstrs(b[q] + epsilon <= quicksum(costs[e][j] * d[e, q] for e in br) + M * (1-a[j, k]) for k in K for j in N for q in A_R[k])

    # properties of the solution
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(source)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(source)) == 1 for k in K)
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(v)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(v)) == 0 for v in (v for v in graph.nodes if v not in (source, sink)) for k in K)
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(sink)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(sink)) == 1 for k in K)

    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(2, symmetry, "micro_4")

    # features
    for (i), v in d.items():
        if v.X > 0.1:
            if i[1] == 0:
                structure_tree.feature1 = i[0]
            if i[1] == 1:
                structure_tree.feature2 = i[0]
            if i[1] == 2:
                structure_tree.feature3 = i[0]
    # thresholds
    for i, v in b.items():
        if i == 0:
            structure_tree.threshold1 = v.X
        if i == 1:
            structure_tree.threshold2 = v.X
        if i == 2:
            structure_tree.threshold3 = v.X
    # solutions
    for (i), v in x.items():
        if i[1] == 0:
            structure_tree.solution1.append(v.X)
        if i[1] == 1:
            structure_tree.solution2.append(v.X)
        if i[1] == 2:
            structure_tree.solution3.append(v.X)
        if i[1] == 3:
            structure_tree.solution4.append(v.X)

    return m.ObjVal, m.MIPGap, structure_tree


def test_approaches(max_sectors, np_seed):
    # Make instance
    graph, c_train, _, sectors, dict_c_to_e, df_speed, df_nodes = make_chicago_instance(np_seed)

    source = 290
    sink = 271
    graph2 = cl.GraphDouble(graph, max_sectors)
    c_test = pd.read_csv("chicago_test.csv", header=None)

    # MIP4
    st = time.time()
    obj_mip, gap_mip, tree_mip = solve_sp_global_4(graph, c_train, sectors, source, sink, max_sectors, graph2)
    time_mip4 = time.time() - st
    obj_mip4_tr, paths_opt_tr, assgn_tr = test_global(graph, c_train, source, sink, tree_mip, graph2, dict_c_to_e)
    obj_mip4_te, paths_opt_te, assgn_te = test_global(graph, c_test, source, sink, tree_mip, graph2, dict_c_to_e)

    # MICRO4
    st = time.time()
    obj_micro4_opt, gap_micro4_opt, tree_opt_micro4 = solve_sp_micro_4(graph, c_train, source, sink)
    time_micro4 = time.time() - st
    obj_micro4_tr = test_on_micro(c_train, tree_opt_micro4)
    obj_micro4_te = test_on_micro(c_test, tree_opt_micro4)

    # artificial tree
    tree_art = make_art_tree()
    obj_art4_tr, paths_art, assgn_art = test_global(graph, c_train, source, sink, tree_art, graph2, dict_c_to_e)
    obj_art4_te, paths_art_test, assgn_art_test = test_global(graph, c_test, source, sink, tree_art, graph2, dict_c_to_e)

    # M2M heuristic (4)
    st = time.time()
    structure_heu_m2m_4 = get_meta_from_micro4(graph, tree_opt_micro4, source, sink, dict_c_to_e)
    time_heu_m2m4 = time.time() - st
    obj_m2m4_tr, paths_train_heu_m2m_4, assign_train_heu_m2m_4 = test_global(graph, c_train, source, sink, structure_heu_m2m_4, graph2, dict_c_to_e)
    obj_m2m4_te, paths_test_heu_m2m2_4, assign_test_heu_m2m_4 = test_global(graph, c_test, source, sink, structure_heu_m2m_4, graph2, dict_c_to_e)

    # Optimal approach (benchmark)
    st = time.time()
    obj_opt_tr, _ = find_sp_opt(graph, c_train, source, sink, False)
    time_opt = time.time()-st
    obj_opt_te, OPT_list_objectives_TE = find_sp_opt(graph, c_test, source, sink, False)

    # Learning heuristic (4)
    st = time.time()
    obj_opt, sol_opt, _ = find_sp_opt(graph, c_train, source, sink, True)
    structure_lh_4, gap_lh_4 = lh_heuristic(graph, c_train, source, sink, sol_opt, 4, graph2, dict_c_to_e)
    time_lh4 = time.time()-st
    structure_lh_4 = helper_meta(structure_lh_4)
    obj_lh4_tr, paths_train_heu_4, assign_train_heu_4 = test_global(graph, c_train, source, sink, structure_lh_4, graph2, dict_c_to_e)
    obj_lh4_te, paths_test_heu_4, assign_test_heu_4 = test_global(graph, c_test, source, sink, structure_lh_4, graph2, dict_c_to_e, test_var=OPT_list_objectives_TE)

    # One micro solution for all scenarios
    st = time.time()
    obj_micro1_tr, sol_one_micro = solve_sp_one_micro(graph, c_train, source, sink)
    time_micro1 = time.time() - st
    obj_micro1_te = test_sp_one_micro(c_test, sol_one_micro)

    res_array = np.array([[obj_mip4_tr, obj_micro4_tr, obj_lh4_tr, obj_m2m4_tr, obj_art4_tr, obj_micro1_tr, obj_opt_tr],
                          [obj_mip4_te, obj_micro4_te, obj_lh4_te, obj_m2m4_te, obj_art4_te, obj_micro1_te, obj_opt_te],
                          [time_mip4, time_micro4, time_lh4, time_heu_m2m4, 0.0, time_micro1, time_opt]])
    return res_array


res_array = test_approaches(11, 30)
