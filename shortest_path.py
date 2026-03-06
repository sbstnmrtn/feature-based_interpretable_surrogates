import random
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

print_graph = False
global_time_limit = 900
symmetry = False


def make_meta_graph(no_feat):
    """
    Generates a meta graph for grid graphs of a given size and number of features.

    Parameter:
        - no_feat (int): Number of features

    Return:
        - meta_graph (DiGraph) - Meta graph
    """
    meta_graph = nx.DiGraph()
    if no_feat == 1:
        return None
    elif no_feat == 4:
        edges = [(0, 1), (0, 2), (2, 3), (1, 3)]
    elif no_feat == 9:
        edges = [(0, 1), (1, 2), (0, 3), (1, 4), (2, 5),
                 (3, 4), (4, 5), (3, 6), (4, 7), (5, 8),
                 (6, 7), (7, 8)]
    elif no_feat == 36:
        edges = [(0, 1), (0, 6), (1, 2), (1, 7), (2, 3), (2, 8), (3, 4), (3, 9), (4, 5), (4, 10), (5, 11), (6, 7),
                 (6, 12), (7, 8), (7, 13), (8, 9), (8, 14), (9, 10), (9, 15), (10, 11), (10, 16), (11, 17), (12, 13),
                 (12, 18), (13, 14), (13, 19), (14, 15), (14, 20), (15, 16), (15, 21), (16, 17), (16, 22), (17, 23),
                 (18, 19), (18, 24), (19, 20), (19, 25), (20, 21), (20, 26), (21, 22), (21, 27), (22, 23), (22, 28),
                 (23, 29), (24, 25), (24, 30), (25, 26), (25, 31), (26, 27), (26, 32), (27, 28), (27, 33), (28, 29),
                 (28, 34), (29, 35), (30, 31), (31, 32), (32, 33), (33, 34), (34, 35)]
    elif no_feat == 81:
        edges = [(0, 1), (0, 9), (1, 2), (1, 10), (2, 3), (2, 11), (3, 4), (3, 12), (4, 5), (4, 13), (5, 6), (5, 14),
                 (6, 7), (6, 15), (7, 8), (7, 16), (8, 17), (9, 10), (9, 18), (10, 11), (10, 19), (11, 12), (11, 20),
                 (12, 13), (12, 21), (13, 14), (13, 22), (14, 15), (14, 23), (15, 16), (15, 24), (16, 17), (16, 25),
                 (17, 26), (18, 19), (18, 27), (19, 20), (19, 28), (20, 21), (20, 29), (21, 22), (21, 30), (22, 23),
                 (22, 31), (23, 24), (23, 32), (24, 25), (24, 33), (25, 26), (25, 34), (26, 35), (27, 28), (27, 36),
                 (28, 29), (28, 37), (29, 30), (29, 38), (30, 31), (30, 39), (31, 32), (31, 40), (32, 33), (32, 41),
                 (33, 34), (33, 42), (34, 35), (34, 43), (35, 44), (36, 37), (36, 45), (37, 38), (37, 46), (38, 39),
                 (38, 47), (39, 40), (39, 48), (40, 41), (40, 49), (41, 42), (41, 50), (42, 43), (42, 51), (43, 44),
                 (43, 52), (44, 53), (45, 46), (45, 54), (46, 47), (46, 55), (47, 48), (47, 56), (48, 49), (48, 57),
                 (49, 50), (49, 58), (50, 51), (50, 59), (51, 52), (51, 60), (52, 53), (52, 61), (53, 62), (54, 55),
                 (54, 63), (55, 56), (55, 64), (56, 57), (56, 65), (57, 58), (57, 66), (58, 59), (58, 67), (59, 60),
                 (59, 68), (60, 61), (60, 69), (61, 62), (61, 70), (62, 71), (63, 64), (63, 72), (64, 65), (64, 73),
                 (65, 66), (65, 74), (66, 67), (66, 75), (67, 68), (67, 76), (68, 69), (68, 77), (69, 70), (69, 78),
                 (70, 71), (70, 79), (71, 80), (72, 73), (73, 74), (74, 75), (75, 76), (76, 77), (77, 78), (78, 79),
                 (79, 80)]
    for edge in edges:
        meta_graph.add_edge(edge[0], edge[1])
    return meta_graph


def check_meta(meta_sol, no_feat, graph, source, sink, meta_graph):
    infeasible = False
    new_meta_sol = []

    # if only one sector
    if no_feat == 1:
        if meta_sol != [(0, 0)]:
            infeasible = True
            new_meta_sol = [(0, 0)]
    else:
        # check if first feature includes source
        if meta_sol[0][1] != graph.nodes[source]["sector"]:
            infeasible = True
        # check if last feature includes sink
        elif meta_sol[-1][1] != graph.nodes[sink]["sector"]:
            infeasible = True
        else:
            # flow conservation
            path = []
            for entry in meta_sol:
                path.append(entry[1])
            if not nx.is_path(meta_graph, path):
                infeasible = True
        if infeasible:
            feas_paths = list(nx.all_simple_paths(meta_graph, source=graph.nodes[source]["sector"], target=graph.nodes[sink]["sector"]))
            ind_rand_sol = random.choice(range(len(feas_paths)))
            ran_meta_sol = feas_paths[ind_rand_sol]
            for ind, sec in enumerate(ran_meta_sol):
                new_meta_sol.append((ind, sec))
    return infeasible, new_meta_sol


# ++++++++++ functions for instance generation ++++++++++
def sample_costs(np_seed, methods):
    """
    Returns randomly generated costs according to the procedure of Goerigk/ Hartisch (2023).

    Parameter:
        - no_scenarios (int): Number of scenarios to generate
        - no_edges (int): Number of edges to generate
        - np_seed (int): Seed for numpy.random
        - methods (str): Methods, which are used one the created data. If "heu" more scenarios and items are generated.

    Return:
        - costs_con (ndarray) - Costs
    """
    np.random.seed(np_seed)
    if methods == "heu":
        no_scenarios_generated = 300
    else:
        no_scenarios_generated = 150
    costs = np.zeros((no_scenarios_generated, 144))
    midpoints = []
    deviations = []
    # Sampling midpoints and deviations
    for e in range(144):
        t_temp_m = []
        t_temp_d = []
        for i in range(3):
            t_temp_m.append(np.random.random_sample() * 20 + 10)
            t_temp_d.append(np.random.random_sample() * 0.25)
        midpoints.append(t_temp_m)
        deviations.append(t_temp_d)
    # Sampling costs
    for i in range(no_scenarios_generated):
        t = np.random.randint(0, 3)
        for e in range(144):
            ran = np.random.random_sample()
            ub = (1+deviations[e][t])*midpoints[e][t]
            lb = (1-deviations[e][t])*midpoints[e][t]
            costs[i][e] = ran*(ub-lb)+lb
    # For generating a bigger matrix without messing with the existing stuff
    costs2 = np.zeros((no_scenarios_generated, 120))
    midpoints2 = []
    deviations2 = []
    # Sampling midpoints and deviations
    for e in range(120):
        t_temp_m2 = []
        t_temp_d2 = []
        for i in range(3):
            t_temp_m2.append(np.random.random_sample() * 20 + 10)
            t_temp_d2.append(np.random.random_sample() * 0.25)
        midpoints2.append(t_temp_m2)
        deviations2.append(t_temp_d2)
    # Sampling costs
    for i in range(no_scenarios_generated):
        t = np.random.randint(0, 3)
        for e in range(120):
            ran = np.random.random_sample()
            ub = (1+deviations2[e][t])*midpoints2[e][t]
            lb = (1-deviations2[e][t])*midpoints2[e][t]
            costs2[i][e] = ran*(ub-lb)+lb
    costs = np.round(costs, decimals=2)
    costs2 = np.round(costs2, decimals=2)
    costs_con = np.concatenate((costs, costs2), axis=1)
    return costs_con


def get_grid_graph(n, m):
    """
    Returns grid graph.

    Parameter:
        - n (int): Number of nodes per axis
        - m (int): Number of sol. features

    Return:
        - graph (DiGraph) - Directed graph
        - len(edges) (int) - Number of edges
        - dict_ind_to_e (dict) - Dictionary which maps the index of a cost-column on an edge
    """
    graph = nx.DiGraph()
    edges = []

    f_ax = np.sqrt(m)
    t = n/f_ax

    def node_index(row, col):
        return row * n + col

    # make nodes
    for row in range(n):
        for col in range(n):
            arr_r = np.floor(row/t)
            arr_c = np.floor(col/t)
            sec_node = int(arr_c + f_ax * arr_r)
            graph.add_node(node_index(row, col), sector=sec_node)

    # make edges
    for row in range(n):
        for col in range(n):
            if col < n - 1:
                start_node = node_index(row, col)
                end_node = node_index(row, col + 1)
                edges.append((start_node, end_node))
            if row < n - 1:
                start_node = node_index(row, col)
                end_node = node_index(row + 1, col)
                edges.append((start_node, end_node))

    for edge_ind, edge in enumerate(edges):
        graph.add_edge(edge[0], edge[1], edg_ind=edge_ind)

    dict_ind_to_e = dict(zip(range(len(edges)), edges))

    return graph, len(edges), dict_ind_to_e


def get_instance_grid(no_scenarios, np_seed, methods, no_feats, grid_size):
    """
    Returns an instance for shortest path (6x6 grid, 9 sectors).

    Parameter:
        - no_scenarios (int): number of scenarios to be generated
        - np_seed (int): Seed for numpy.random
        - methods (str): Methods, which are used one the created data. If "heu" more scenarios and items are made.
        - no_feats (int): Number of so. feats
        - grid_size (int): Number of nodes per axis

    Return:
        - graph (DiGraph) - Directed graph
        - c_train (ndarray) - Scenarios for training
        - c_test (ndarray) - Scenarios for evaluation
        - sectors (range) - List of all sectors
        - source (int) - Index of the source node
        - sink (int) - Index of the sink node
        - dict_ind_to_e (dict) - Dictionary which maps the index of a cost-column on an edge
    """
    n = grid_size
    source = 0
    sink = n*n-1

    sectors = range(no_feats)

    graph, no_edges, dict_ind_to_e = get_grid_graph(n, no_feats)

    c = sample_costs(np_seed, methods)
    c_train = pd.DataFrame(c[:no_scenarios, :no_edges])
    c_test = pd.DataFrame(c[-100:, :no_edges])
    return graph, c_train, c_test, sectors, source, sink, dict_ind_to_e


# ++++++++++ functions for training ++++++++++
def solve_sp_global_2(graph, costs, sectors, source, sink, max_sectors, meta_graph, graph2):
    """
    Generates a tree by solving the MIP for a potentially optimal tree with depth 2.

    Parameter:
        - graph (DiGraph): Directed Graph
        - costs (DataFrame): Contains edge costs
        - sectors (list): List of the sectors
        - source (int): Startpoint
        - sink (int): Endpoint
        - max_sectors (int): Number of sectors which can be visited as part of one solution
        - meta_graph (DiGraph): Meta graph
        - graph2 (GraphDouble): Contains information about the relationship of the graph and its sectors

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure_tree (DTree) - Structure of the generated decision tree
    """
    g2 = graph2

    # Preparing parameter and model
    m = Model(name="sp_glob_2")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    F = sectors  # Sol. feats
    N = range(len(costs[0]))  # Scenarios
    K = range(2)  # Leaves
    Q = range(1)  # Queries
    n = range(len(costs.columns))  # Edges in the original graph
    S = [[1]]
    Delta = range(max_sectors)
    Delta2 = range(max_sectors-1)

    # calculating M and epsilon
    epsilon = 10000
    for _, row in costs.iterrows():
        pairs = [(a, b) for a in row for b in row if a != b]
        row_min = min(abs(pair[0] - pair[1]) for pair in pairs)
        if row_min < epsilon:
            epsilon = row_min
    M = 2*costs.max(axis=None)+epsilon

    # Variables
    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")
    x = m.addVars(N, n, Delta, vtype=GRB.BINARY, name="x")
    y = m.addVars(Delta, F, K, vtype=GRB.BINARY, name="y")

    # Objective and constraints
    m.setObjective(quicksum(costs[e][j] * x[j, e, delta] for j in N for e in n for delta in Delta))
    m.addConstrs((quicksum(l[j, k] for k in K) == 1 for j in N), name="assign_data_leaf")
    m.addConstrs((quicksum(d[e, q] for e in n) == 1 for q in Q), name="branching_feature")
    m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in n) <= b[q] - epsilon + M * quicksum(l[j, k] for k in S[q]) for j in N for q in Q), name="left")
    m.addConstrs((b[q] + epsilon - M * (1-quicksum(l[j, k] for k in S[q])) <= quicksum(costs[e][j] * d[e, q] for e in n) for j in N for q in Q), name="right")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_in(source, 0)) - quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_out(source, 0)) == -1 for j in N), name="flow_source")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta-1] for e in g2.e_in_dif(v, delta))
                  + quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_in_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_dif(v, delta)) == 0
                  for j in N for delta in Delta for v in (v for v in graph.nodes if v not in (source, sink))), name="flow_conservation")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(sink, delta)) == 1 for j in N), name="flow_sink")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(v, delta)) <= 1 for j in N for v in graph.nodes), name="node_only_once")
    m.addConstrs((quicksum(y[delta, f, k] for f in F) <= 1 for delta in Delta for k in K), name="copy_assignment")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= 1/2 * (y[delta, g2.features(e)[0], k] + y[delta+1, g2.features(e)[1], k]) + (1 - l[j, k]) for delta in Delta2 for e in g2.e_ex() for k in K for j in N), name="test")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= (1 - quicksum(y[delta+1, f, k] for f in F)) + (1 - l[j, k]) for delta in Delta2 for k in K for j in N for e in g2.e_in_same(sink)), name="regulation_layer1")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta - 1] <= (1 - quicksum(y[delta+1, f, k] for f in F)) + (1 - l[j, k]) for delta in Delta2 for k in K for j in N for e in g2.e_in_dif(sink, delta)), name="regulation_layer2")

    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(1, symmetry, "glob_2")
    for (i), v in d.items():
        if v.X > 0.1:
            structure_tree.feature1 = i[0]
    for i, v in b.items():
        structure_tree.threshold1 = v.X
    for i, v in y.items():
        if v.x >= 0.1:
            if i[2] == 0:
                structure_tree.meta_sol1.append((i[0], i[1]))
            if i[2] == 1:
                structure_tree.meta_sol2.append((i[0], i[1]))
    # Check if all meta solutions are feasible (infeasibility is possible if the leaf is no scenarios are assigned
    # to a leaf)
    ms = [structure_tree.meta_sol1, structure_tree.meta_sol2]
    for ind, meta_sol in enumerate(ms):
        infeasible, new_meta_sol = check_meta(meta_sol, len(sectors), graph, source, sink, meta_graph)
        if infeasible:
            structure_tree.add_meta_path(ind + 1, new_meta_sol)
    return m.ObjVal, m.MIPGap, structure_tree


def solve_sp_global_4(graph, costs, sectors, source, sink, max_sectors, meta_graph, graph2):
    """
    Generates a tree by solving the MIP for a potentially optimal tree with depth 4.

    Parameter:
        - graph (DiGraph): Directed Graph
        - costs (DataFrame): Contains edge costs
        - sectors (list): List of the sectors
        - source (int): Startpoint
        - sink (int): Endpoint
        - max_sectors (int): Number of sectors which can be visited as part of one solution
        - meta_graph (DiGraph): Meta graph
        - graph2 (GraphDouble): Contains information about the relationship of the graph and its sectors

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure_tree (DTree) - Structure of the generated decision tree
    """
    g2 = graph2

    # Preparing parameter and model
    m = Model(name="sp_glob_4")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    F = sectors  # Sol. feats
    N = range(len(costs[0]))  # Scenarios
    K = range(4)  # Leaves
    n = range(len(costs.columns))  # Edges in the original graph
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
    epsilon = 10000
    for _, row in costs.iterrows():
        pairs = [(a, b) for a in row for b in row if a != b]
        row_min = min(abs(pair[0] - pair[1]) for pair in pairs)
        if row_min < epsilon:
            epsilon = row_min
    M = 2*costs.max(axis=None)+epsilon

    # Variables
    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    x = m.addVars(N, n, Delta, vtype=GRB.BINARY, name="x")
    y = m.addVars(Delta, F, K, vtype=GRB.BINARY, name="y")
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")

    # Objective and constraints
    m.setObjective(quicksum(costs[e][j] * x[j, e, delta] for j in N for e in n for delta in Delta))
    m.addConstrs((quicksum(l[j, k] for k in K) == 1 for j in N), name="assign_data_leaf")
    m.addConstrs((quicksum(d[e, q] for e in n) == 1 for q in Q), name="branching_feature")
    if symmetry:
        m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in n) <= b[q] - epsilon + M * quicksum(l[j, k] for k in S[q]) for j in N for q in Q), name="left_sym")
        m.addConstrs((b[q] + epsilon - M * (1-quicksum(l[j, k] for k in S[q])) <= quicksum(costs[e][j] * d[e, q] for e in n) for j in N for q in Q), name="right_sym")
    else:
        m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in n) <= b[q] - epsilon + M * (1-l[j, k]) for k in K for j in N for q in A_L[k]), name="left_not_sym")
        m.addConstrs((b[q] + epsilon <= quicksum(costs[e][j] * d[e, q] for e in n) + M * (1-l[j, k]) for k in K for j in N for q in A_R[k]), name="right_not_sym")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_in(source, 0)) - quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_out(source, 0)) == -1 for j in N), name="flow_source")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta-1] for e in g2.e_in_dif(v, delta))
                  + quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_in_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_dif(v, delta)) == 0
                  for j in N for delta in Delta for v in (v for v in graph.nodes if v not in (source, sink))), name="flow_conservation")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(sink, delta)) == 1 for j in N), name="flow_sink")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(v, delta)) <= 1 for j in N for v in graph.nodes), name="node_only_once")
    m.addConstrs((quicksum(y[delta, f, k] for f in F) <= 1 for delta in Delta for k in K), name="copy_assignment")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= 1/2 * (y[delta, g2.features(e)[0], k] + y[delta+1, g2.features(e)[1], k]) + (1 - l[j, k]) for delta in Delta2 for e in g2.e_ex() for k in K for j in N), name="test")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= (1 - quicksum(y[delta+1, f, k] for f in F)) + (1 - l[j, k]) for delta in Delta2 for k in K for j in N for e in g2.e_in_same(sink)), name="regulation_layer1")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta - 1] <= (1 - quicksum(y[delta+1, f, k] for f in F)) + (1 - l[j, k]) for delta in Delta2 for k in K for j in N for e in g2.e_in_dif(sink, delta)), name="regulation_layer2")
    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(2, symmetry, "glob_4")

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
    # Check if all meta solutions are feasible (infeasibility is possible if the leaf is no scenarios are assigned
    # to a leaf
    ms = [structure_tree.meta_sol1, structure_tree.meta_sol2, structure_tree.meta_sol3, structure_tree.meta_sol4]
    for ind, meta_sol in enumerate(ms):
        infeasible, new_meta_sol = check_meta(meta_sol, len(sectors), graph, source, sink, meta_graph)
        if infeasible:
            structure_tree.add_meta_path(ind + 1, new_meta_sol)
    return m.ObjVal, m.MIPGap, structure_tree


def solve_sp_global_2_grid(graph, costs, sectors, source, sink, max_sectors, meta_graph, graph2):
    """
    Generates a tree by solving the MIP for a potentially optimal tree with depth 2. Works only for grid graphs!

    Parameter:
        - graph (DiGraph): Directed graph
        - costs (DataFrame): Contains edge costs
        - sectors (list): List of the sectors
        - source (int): Startpoint
        - sink (int): Endpoint
        - max_sectors (int): Number of sectors which can be visited as part of one solution
        - meta_graph (DiGraph): Meta graph
        - graph2 (GraphDouble): Contains information about the relationship of the graph and its sectors

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure_tree (DTree) - Structure of the generated decision tree
    """
    g2 = graph2

    # Preparing parameter and model
    m = Model(name="sp_glob_2_gg")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    F = sectors  # Sol. feats
    N = range(len(costs[0]))  # Scenarios
    K = range(2)  # Leaves
    Q = range(1)  # Queries
    n = range(len(costs.columns))  # Edges in the original graph
    S = [[1]]
    L_meta = np.sqrt(len(sectors)) * 2 - 1

    # calculating M and epsilon
    epsilon = 10000
    for _, row in costs.iterrows():
        pairs = [(a, b) for a in row for b in row if a != b]
        row_min = min(abs(pair[0] - pair[1]) for pair in pairs)
        if row_min < epsilon:
            epsilon = row_min
    M = 2*costs.max(axis=None)+epsilon

    # Variables
    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")
    x = m.addVars(N, n, vtype=GRB.BINARY, name="x")
    y = m.addVars(F, K, vtype=GRB.BINARY, name="y")

    # Objective and constraints
    m.setObjective(quicksum(costs[e][j] * x[j, e] for j in N for e in n))
    # Tree
    m.addConstrs((quicksum(l[j, k] for k in K) == 1 for j in N), name="assign_data_leaf")
    m.addConstrs((quicksum(d[e, q] for e in n) == 1 for q in Q), name="branching_feature")
    m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in n) <= b[q] - epsilon + M * quicksum(l[j, k] for k in S[q]) for j in N for q in Q), name="left")
    m.addConstrs((b[q] + epsilon - M * (1-quicksum(l[j, k] for k in S[q])) <= quicksum(costs[e][j] * d[e, q] for e in n) for j in N for q in Q), name="right")
    # Flow
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.in_edges(source))
                  - quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.out_edges(source)) == -1 for j in N), name="flow_source")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.in_edges(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.out_edges(v)) == 0
                  for j in N for v in (v for v in graph.nodes if v not in (source, sink))), name="flow_conservation")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.in_edges(sink)) == 1 for j in N), name="flow_sink")
    # Layer
    m.addConstrs((x[j, graph.edges[e]["edg_ind"]] <= 1/2 * (y[f1, k] + y[f2, k]) + (1 - l[j, k])
                  for (f1, f2) in g2.f_pairs for e in (e for e in g2.e_ex() if graph.nodes[e[0]]["sector"] == f1 and
                                                       graph.nodes[e[1]]["sector"] == f2) for k in K for j in N),
                 name="regulation")
    m.addConstrs((quicksum(y[f, k] for f in F) == L_meta for k in K), name="len_path")
    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(1, symmetry, "glob_2_gg")

    for (i), v in d.items():
        if v.X > 0.1:
            structure_tree.feature1 = i[0]
    for i, v in b.items():
        structure_tree.threshold1 = v.X
    for k in K:
        counter = 0
        for f in F:
            if y[f, k].X >= 0.5:
                if k == 0:
                    structure_tree.meta_sol1.append((counter, f))
                elif k == 1:
                    structure_tree.meta_sol2.append((counter, f))

    # Check if all meta solutions are feasible (infeasibility is possible if the leaf is no scenarios are assigned
    # to a leaf)
    ms = [structure_tree.meta_sol1, structure_tree.meta_sol2]
    for ind, meta_sol in enumerate(ms):
        infeasible, new_meta_sol = check_meta(meta_sol, len(sectors), graph, source, sink, meta_graph)
        if infeasible:
            structure_tree.add_meta_path(ind + 1, new_meta_sol)
    return m.ObjVal, m.MIPGap, structure_tree


def solve_sp_global_4_grid(graph, costs, sectors, source, sink, max_sectors, meta_graph, graph2):
    """
    Generates a tree by solving the MIP for a potentially optimal tree with depth 4. Works only for grid graphs!

    Parameter:
        - graph (DiGraph): Directed graph
        - costs (DataFrame): Contains edge costs
        - sectors (list): List of the sectors
        - source (int): Startpoint
        - sink (int): Endpoint
        - max_sectors (int): Number of sectors which can be visited as part of one solution
        - meta_graph (DiGraph): Meta graph
        - graph2 (GraphDouble): Contains information about the relationship of the graph and its sectors

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure_tree (DTree) - Structure of the generated decision tree
    """
    g2 = graph2

    # Preparing parameter and model
    m = Model(name="sp_glob_4_gg")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    F = sectors  # Sol. feats
    N = range(len(costs[0]))  # Scenarios
    K = range(4)  # Leaves
    n = range(len(costs.columns))  # Edges in the original graph
    S = [[2, 3], [1, 3]]
    A_L = [[0, 1], [0], [2], []]
    A_R = [[], [1], [0], [0, 2]]
    L_meta = np.sqrt(len(sectors))*2-1

    Q = range(3)

    # calculating M and epsilon
    epsilon = 10000
    for _, row in costs.iterrows():
        pairs = [(a, b) for a in row for b in row if a != b]
        row_min = min(abs(pair[0] - pair[1]) for pair in pairs)
        if row_min < epsilon:
            epsilon = row_min
    M = 2*costs.max(axis=None)+epsilon

    # Variables
    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    x = m.addVars(N, n, vtype=GRB.BINARY, name="x")
    y = m.addVars(F, K, vtype=GRB.BINARY, name="y")
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")

    # Objective and constraints
    m.setObjective(quicksum(costs[e][j] * x[j, e] for j in N for e in n))
    # Tree
    m.addConstrs((quicksum(l[j, k] for k in K) == 1 for j in N), name="assign_data_leaf")
    m.addConstrs((quicksum(d[e, q] for e in n) == 1 for q in Q), name="branching_feature")
    m.addConstrs((quicksum(costs[e][j] * d[e, q] for e in n) <= b[q] - epsilon + M * (1-l[j, k]) for k in K for j in N for q in A_L[k]), name="left_not_sym")
    m.addConstrs((b[q] + epsilon <= quicksum(costs[e][j] * d[e, q] for e in n) + M * (1-l[j, k]) for k in K for j in N for q in A_R[k]), name="right_not_sym")
    # Flow
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.in_edges(source))
                  - quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.out_edges(source)) == -1 for j in N), name="flow_source")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.in_edges(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.out_edges(v)) == 0
                  for j in N for v in (v for v in graph.nodes if v not in (source, sink))), name="flow_conservation")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"]] for e in graph.in_edges(sink)) == 1 for j in N), name="flow_sink")
    # Layer
    m.addConstrs((x[j, graph.edges[e]["edg_ind"]] <= 1/2 * (y[f1, k] + y[f2, k]) + (1 - l[j, k])
                  for (f1, f2) in g2.f_pairs for e in (e for e in g2.e_ex() if graph.nodes[e[0]]["sector"] == f1 and
                                                       graph.nodes[e[1]]["sector"] == f2) for k in K for j in N),
                 name="regulation")
    m.addConstrs((quicksum(y[f, k] for f in F) == L_meta for k in K), name="len_path")
    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(2, symmetry, "glob_4_gg")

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
    for k in K:
        counter = 0
        for f in F:
            if y[f, k].X >= 0.5:
                if k == 0:
                    structure_tree.meta_sol1.append((counter, f))
                elif k == 1:
                    structure_tree.meta_sol2.append((counter, f))
                elif k == 2:
                    structure_tree.meta_sol3.append((counter, f))
                elif k == 3:
                    structure_tree.meta_sol4.append((counter, f))

    # Check if all meta solutions are feasible (infeasibility is possible if the leaf is no scenarios are assigned
    # to a leaf)
    ms = [structure_tree.meta_sol1, structure_tree.meta_sol2, structure_tree.meta_sol3, structure_tree.meta_sol4]
    for ind, meta_sol in enumerate(ms):
        infeasible, new_meta_sol = check_meta(meta_sol, len(sectors), graph, source, sink, meta_graph)
        if infeasible:
            structure_tree.add_meta_path(ind + 1, new_meta_sol)
    return m.ObjVal, m.MIPGap, structure_tree



def solve_sp_m2m_2(graph, costs, source, sink):
    """
    Solves the IP from Goerigk/Hartisch (2023) for shortest path.

    Parameter:
        - graph (DiGraph): Directed graph
        - c (DataFrame): Scenarios
        - source (int): Index of the source node
        - sink (int): Index of the sink node

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure_tree (DTree) - Structure of the generated decision tree
    """
    m = Model("dt_sp")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    E = graph.edges
    N = range(len(costs[0]))  # Scenarios
    K = range(2)  # Leaves
    Q = range(1)  # Queries
    n = range(len(costs.columns))  # Edges in the original graph
    S = [[1]]

    # calculating M and epsilon
    epsilon = 10000
    for _, row in costs.iterrows():
        pairs = [(a, b) for a in row for b in row if a != b]
        row_min = min(abs(pair[0] - pair[1]) for pair in pairs)
        if row_min < epsilon:
            epsilon = row_min
    M = 2*costs.max(axis=None)+epsilon


    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")
    x = m.addVars(n, K, vtype=GRB.BINARY, name="x")

    m.setObjective(quicksum(l[j, k] * costs[graph.edges[e]["edg_ind"]][j] * x[graph.edges[e]["edg_ind"], k] for e in E for k in K for j in N), GRB.MINIMIZE)

    # construction of the tree
    m.addConstrs(quicksum(l[j, k] for k in K) == 1 for j in N)
    m.addConstrs(quicksum(d[graph.edges[e]["edg_ind"], q] for e in E) == 1 for q in Q)
    m.addConstrs(quicksum(costs[graph.edges[e]["edg_ind"]][j] * d[graph.edges[e]["edg_ind"], q] for e in E) <= b[q] - epsilon + M * quicksum(l[j, k] for k in S[q]) for q in Q for j in N)
    m.addConstrs(b[q] + epsilon - M * (1 - quicksum(l[j, k] for k in S[q])) <= quicksum(costs[graph.edges[e]["edg_ind"]][j] * d[graph.edges[e]["edg_ind"], q] for e in E) for q in Q for j in N)

    # properties of the solution
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(source)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(source)) == 1 for k in K)
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(v)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(v)) == 0 for v in (v for v in graph.nodes if v not in (source, sink)) for k in K)
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(sink)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(sink)) == 1 for k in K)

    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(1, symmetry, "m2m_2")
    for (i), v in d.items():
        if v.X > 0.1:
            structure_tree.feature1 = i[0]
    for i, v in b.items():
        structure_tree.threshold1 = v.X
    for (i), v in x.items():
        if i[1] == 0:
            structure_tree.solution1.append(v.X)
        if i[1] == 1:
            structure_tree.solution2.append(v.X)


    return m.ObjVal, m.MIPGap, structure_tree


def solve_sp_m2m_4(graph, costs, source, sink):
    """
    Solves the IP from Goerigk/Hartisch (2023) for shortest path.

    Parameter:
        - graph (DiGraph): Directed graph
        - c (DataFrame): Scenarios
        - source (int): Index of the source node
        - sink (int): Index of the sink node

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure (DTree) - Structure of the generated decision tree
    """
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

    if symmetry:
        Q = range(2)  # Queries
    else:
        Q = range(3)

    # calculating M and epsilon
    epsilon = 10000
    for _, row in costs.iterrows():
        pairs = [(a, b) for a in row for b in row if a != b]
        row_min = min(abs(pair[0] - pair[1]) for pair in pairs)
        if row_min < epsilon:
            epsilon = row_min
    M = 2*costs.max(axis=None)+epsilon


    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=costs.min(axis=None)-epsilon, ub=costs.max(axis=None))
    x = m.addVars(n, K, vtype=GRB.BINARY, name="x")
    a = m.addVars(N, K, vtype=GRB.BINARY, name="a")
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")

    m.setObjective(quicksum(a[j, k] * costs[graph.edges[e]["edg_ind"]][j] * x[graph.edges[e]["edg_ind"], k] for e in E for k in K for j in N), GRB.MINIMIZE)

    # construction of the tree
    m.addConstrs(quicksum(a[j, k] for k in K) == 1 for j in N)
    m.addConstrs(quicksum(d[graph.edges[e]["edg_ind"], q] for e in E) == 1 for q in Q)
    if symmetry:
        m.addConstrs(quicksum(costs[graph.edges[e]["edg_ind"]][j] * d[graph.edges[e]["edg_ind"], q] for e in E) <= b[q] - epsilon + M * quicksum(a[j, k] for k in S[q]) for q in Q for j in N)
        m.addConstrs(b[q] + epsilon - M * (1 - quicksum(a[j, k] for k in S[q])) <= quicksum(costs[graph.edges[e]["edg_ind"]][j] * d[graph.edges[e]["edg_ind"], q] for e in E) for q in Q for j in N)
    else:
        m.addConstrs(quicksum(costs[graph.edges[e]["edg_ind"]][j] * d[graph.edges[e]["edg_ind"], q] for e in E) <= b[q] - epsilon + M * (1-a[j, k]) for k in K for j in N for q in A_L[k])
        m.addConstrs(b[q] + epsilon <= quicksum(costs[graph.edges[e]["edg_ind"]][j] * d[graph.edges[e]["edg_ind"], q] for e in E) + M * (1-a[j, k]) for k in K for j in N for q in A_R[k])

    # properties of the solution
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(source)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(source)) == 1 for k in K)
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(v)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(v)) == 0 for v in (v for v in graph.nodes if v not in (source, sink)) for k in K)
    m.addConstrs(quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.in_edges(sink)) - quicksum(x[graph.edges[e]["edg_ind"], k] for e in graph.out_edges(sink)) == 1 for k in K)

    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(2, symmetry, "m2m_4")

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


def solve_sp_one_meta(graph, costs, sectors, source, sink, max_sectors):
    """
    Returns one optimal meta solution for given scenarios (min sum).

    Parameter:
        - graph (DiGraph): Directed Graph
        - costs (DataFrame): Contains edge costs
        - sectors (list): List of the sectors
        - source (int): Startpoint
        - sink (int): Endpoint
        - max_sectors (int): Number of sectors which can be visited as part of one solution

    Return:
        - m.ObjVal (float) - Objective value
        - sol (list) - Generated list
    """
    g2 = cl.GraphDouble(graph, max_sectors)
    m = Model(name="sp_one_meta")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    F = sectors  # Sol. feats
    N = range(len(costs[0]))  # Scenarios
    n = range(len(costs.columns))  # Edges in the original graph
    Delta = range(max_sectors)
    Delta2 = range(max_sectors-1)
    x = m.addVars(N, n, Delta, vtype=GRB.BINARY, name="x")
    y = m.addVars(Delta, F, vtype=GRB.BINARY, name="y")
    m.setObjective(quicksum(costs[e][j] * x[j, e, delta] for j in N for e in n for delta in Delta))
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_in(source, 0)) - quicksum(x[j, graph.edges[e]["edg_ind"], 0] for e in g2.e_out(source, 0)) == -1 for j in N), name="flow_source")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta-1] for e in g2.e_in_dif(v, delta))
                  + quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_in_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_same(v))
                  - quicksum(x[j, graph.edges[e]["edg_ind"], delta] for e in g2.e_out_dif(v, delta)) == 0
                  for j in N for delta in Delta for v in (v for v in graph.nodes if v not in (source, sink))), name="flow_conservation")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(sink, delta)) == 1 for j in N), name="flow_sink")
    m.addConstrs((quicksum(x[j, graph.edges[e]["edg_ind"], delta] for delta in Delta for e in g2.e_in(v, delta)) <= 1 for j in N for v in graph.nodes), name="node_only_once")
    m.addConstrs((quicksum(y[delta, f] for f in F) <= 1 for delta in Delta), name="copy_assignment")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= 1/2 * (y[delta, g2.features(e)[0]] + y[delta+1, g2.features(e)[1]]) for delta in Delta2 for e in g2.e_ex() for j in N), name="test")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta] <= (1 - quicksum(y[delta+1, f] for f in F)) for delta in Delta2 for j in N for e in g2.e_in_same(sink)), name="regulation_layer1")
    m.addConstrs((x[j, graph.edges[e]["edg_ind"], delta - 1] <= (1 - quicksum(y[delta+1, f] for f in F)) for delta in Delta2 for j in N for e in g2.e_in_dif(sink, delta)), name="regulation_layer2")


    m.optimize()

    sol = []
    for i, v in y.items():
        if v.x >= 0.1:
            sol.append((i[0], i[1]))
    if max_sectors == 1:
        sol = [(0, 0)]
    return m.ObjVal, sol


def solve_sp_one_micro(graph, c, source, sink):
    """
    Returns one optimal micro solution for given scenarios (min sum).

    Parameter:
        - graph (DiGraph): Directed graph
        - c (DataFrame): Contains edge costs
        - source (int): Startpoint
        - sink (int): Endpoint

    Return:
        - m.ObjVal (float) - Objective value
        - micro_sol (list) - List containing chosen edges
    """
    m = Model(name="sp_one_micro")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    N = range(len(c[0]))  # Scenarios
    micro_sol = []
    x = m.addVars(graph.edges, vtype=GRB.BINARY)
    m.setObjective(quicksum(x[e] * c[graph.edges[e]["edg_ind"]][i] for e in graph.edges for i in N))
    m.addConstr(quicksum(x[e] for e in graph.out_edges(source)) == 1, name="out_s")
    m.addConstr(quicksum(x[e] for e in graph.in_edges(source)) == 0, name="in_s")
    m.addConstrs((quicksum(x[e] for e in graph.in_edges(v)) - quicksum(x[e] for e in graph.out_edges(v)) == 0
                  for v in graph.nodes if v not in (source, sink)), name="flow_cons")
    m.addConstr(quicksum(x[e] for e in graph.in_edges(sink)) == 1, name="in_t")
    m.optimize()

    for i, v in x.items():
        if v.x > 0.5:
            micro_sol.append(graph.edges[i]["edg_ind"])

    return m.ObjVal, micro_sol


def learning_heuristic(graph, costs, source, sink, solutions, no_leaves, graph2):
    """
    Applies the learning heuristic for the generation of decision trees and returns the found tree.

    Parameter:
        - graph (DiGraph): Directed graph
        - costs (DataFrame): Scenarios
        - source (int): Index of the source node
        - sink (int): Index of the sink node
        - solutions (list): Optimal solutions for the given datapoints
        - no_leaves (int): Number of leaves of the tree to generate
        - (GraphDouble): Contains information about the relationship of the graph and its sectors

    Return:
        - structure (DTree) - Structure of the generates decision tree
        - gap (float) - Optimality gap
    """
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
            obj_val = find_sp_w_rest(graph, costs.iloc[scenario, :], meta_solution, source, sink, False, graph2)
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
        dt.fit(costs, pd.Series(label))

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
        dt.fit(costs, pd.Series(label))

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


def change_format_micro_sol(sol, no_edges):
    sol_new = [0 for _ in range(no_edges)]
    for entry in sol:
        sol_new[entry] = 1
    return sol_new


def do_greedy_iteration(graph, costs, splits, source, sink):
    best_obj = 1000000000.0
    best_attribute = None
    best_value = None
    best_sols = None
    best_assignments = [[], []]

    # solve for all scenarios
    obj_start, sol_start = solve_sp_one_micro(graph, costs.reset_index(drop=True), source, sink)

    # iterate over possible splits
    for att in costs.columns:
        for val in splits[att]:
            # ignore value with prob. of 95%
            sample = random.random()
            if sample >= 0.95:
                # start = time.time()
                list_left = []
                list_right = []
                for scen in costs.index:
                    if costs[att][scen] <= val:
                        list_left.append(scen)
                    else:
                        list_right.append(scen)
                # check if both sets contain entries
                if list_left and list_right:
                    # solve micro sol problem for both sets
                    costs_left = costs.iloc[list_left].reset_index(drop=True)
                    obj_left, sol_left = solve_sp_one_micro(graph, costs_left, source, sink)
                    costs_right = costs.iloc[list_right].reset_index(drop=True)
                    obj_right, sol_right = solve_sp_one_micro(graph, costs_right, source, sink)
                    # check if current split is beneficial
                    if obj_left + obj_right < best_obj:
                        best_obj = obj_left + obj_right
                        best_attribute = att
                        best_value = val
                        best_sols = [sol_left, sol_right]
                        best_assignments = [list_left, list_right]

    # if no split is better than the start solution, return start sol
    if not best_assignments[0] and not best_assignments[0]:
        best_obj = obj_start
        best_attribute = 0
        best_value = -1.0
        best_sols = [sol_start, sol_start]
        best_assignments = [[], list(costs.index)]

    return best_obj, best_attribute, best_value, best_sols, best_assignments


def greedy_heuristic(graph, costs, depth, source, sink):
    # get possible splits
    splits = []
    for edge in costs.columns:
        values_col = sorted(costs[edge].unique())
        splits_col = []
        for i in range(len(values_col) - 1):
            splits_col.append(round((values_col[i] + values_col[i + 1]) / 2, 6))
        splits.append(splits_col)

    # find tree
    # first branching node
    best_obj1, best_attribute1, best_value1, best_sols1, best_assignments1 = do_greedy_iteration(graph, costs, splits,
                                                                                                 source, sink)
    tree_object = cl.DTree(depth, False, "greedy")
    tree_object.solution1 = change_format_micro_sol(best_sols1[0], len(costs.columns))
    tree_object.solution2 = change_format_micro_sol(best_sols1[1], len(costs.columns))
    tree_object.threshold1 = best_value1
    tree_object.feature1 = best_attribute1
    best_objective = best_obj1

    # 2nd and 3rd branching node
    if depth == 2:
        # make new dfs from lists, if empty no more splitting in this path
        if best_assignments1[0]:
            costs2 = costs.iloc[best_assignments1[0]].reset_index(drop=True)
            best_obj2, best_attribute2, best_value2, best_sols2, best_assignments2 = do_greedy_iteration(graph, costs2,
                                                                                                         splits, source, sink)
            tree_object.solution1 = change_format_micro_sol(best_sols2[0], len(costs.columns))
            tree_object.solution2 = change_format_micro_sol(best_sols2[1], len(costs.columns))
            tree_object.threshold2 = best_value2
            tree_object.feature2 = best_attribute2
        else:
            best_obj2 = 0.0
            tree_object.solution1 = change_format_micro_sol(best_sols1[0], len(costs.columns))
            tree_object.solution2 = change_format_micro_sol(best_sols1[0], len(costs.columns))
            tree_object.threshold2 = -1.0
            tree_object.feature2 = 0

        if best_assignments1[1]:
            costs3 = costs.iloc[best_assignments1[1]].reset_index(drop=True)
            best_obj3, best_attribute3, best_value3, best_sols3, best_assignments3 = do_greedy_iteration(graph, costs3, splits, source, sink)
            tree_object.solution3 = change_format_micro_sol(best_sols3[0], len(costs.columns))
            tree_object.solution4 = change_format_micro_sol(best_sols3[1], len(costs.columns))
            tree_object.threshold3 = best_value3
            tree_object.feature3 = best_attribute3
        else:
            best_obj3 = 0.0
            tree_object.solution3 = change_format_micro_sol(best_sols1[1], len(costs.columns))
            tree_object.solution4 = change_format_micro_sol(best_sols1[1], len(costs.columns))
            tree_object.threshold2 = -1.0
            tree_object.feature2 = 0

        best_objective = best_obj2 + best_obj3

    return tree_object, best_objective

# ++++++++++ functions for testing ++++++++++
def find_sp_opt(graph, c, source, sink, get_paths):
    """
    Returns the shortest path from the source to the sink for given scenarios and restrictions on the sectors.

    Parameter:
        - graph (DiGraph): Directed graph
        - c (DataFrame): Scenarios
        - source (int): Index of the source node
        - sink (int): Index of the sink node
        - get_paths (bool): If True return solutions

    Returns:
        - objectives_cum (float) - Cumulated objective values
    """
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
        return objectives_cum, paths
    else:
        return objectives_cum


def find_sp_w_rest(graph, c, meta_solutions, source, sink, get_paths, graph2):
    """
    Returns the shortest path from the source to the sink for given scenarios and restrictions on the sectors.

    Parameter:
        - graph (DiGraph): Directed graph
        - c (DataFrame): Scenarios
        - meta_solutions (list): List with a list of allowed sectors for each scenario
        - source (int): Index of the source node
        - sink (int): Index of the sink node
        - get_paths (bool): If True return solutions
        - (GraphDouble): Contains information about the relationship of the graph and its sectors
    Returns:
        - objectives_cum (float) - Cumulated objective values
    """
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
                         - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in (e for e in graph2.e_out_dif(source, 0)
                                                                              if
                                                                              graph.nodes[e[1]]["sector"] == layers[1][1]))
                         == -1), name="flow_source")
            m.addConstrs((quicksum(x[graph.edges[e]["edg_ind"], delta - 1] for e in (e for e in graph2.e_in_dif(v, delta) if graph.nodes[e[0]]["sector"] == layers[delta-1][1]))
                          + quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_in_same(v))
                          - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_out_same(v))
                          - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in (e for e in graph2.e_out_dif(v, delta) if graph.nodes[e[1]]["sector"] == layers[delta+1][1])) == 0
                          for delta in ind_layer for v in (v for v in graph.nodes if
                                                           v not in (source, sink) and graph.nodes[v]["sector"] ==
                                                           layers[delta][1])), name="flow_conservation")
            m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-1]] for e in graph2.e_in_same(sink))
                         + quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-2]] for e in
                                    (e for e in graph2.e_in_dif(sink, ind_layer[-1])
                                     if graph.nodes[e[0]]["sector"] == layers[-2][1])) == 1), name="flow_sink")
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
        m = Model("sp_ser")
        n = range(len(c))
        m.Params.OutputFlag = 0
        layers = meta_solutions
        ind_layer = range(len(layers))
        x = m.addVars(n, ind_layer, vtype=GRB.BINARY, name="x")
        m.setObjective(quicksum(x[graph.edges[e]["edg_ind"], delta] * c[graph.edges[e]["edg_ind"]] for e in graph.edges for delta in ind_layer))
        m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], 0] for e in graph2.e_in(source, 0))
                     - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in graph2.e_out_same(source))
                     - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in (e for e in graph2.e_out_dif(source, 0)
                                                                          if
                                                                          graph.nodes[e[1]]["sector"] == layers[1][1]))
                     == -1), name="flow_source")
        m.addConstrs((quicksum(x[graph.edges[e]["edg_ind"], delta - 1] for e in (e for e in graph2.e_in_dif(v, delta) if graph.nodes[e[0]]["sector"] == layers[delta - 1][1]))
                      + quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_in_same(v))
                      - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_out_same(v))
                      - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in (e for e in graph2.e_out_dif(v, delta) if
                                                                               graph.nodes[e[1]]["sector"] == layers[delta + 1][1])) == 0
                      for delta in ind_layer for v in (v for v in graph.nodes if v not in (source, sink) and graph.nodes[v]["sector"] == layers[delta][1])), name="flow_conservation")
        m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-1]] for e in graph2.e_in_same(sink))
                     + quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-2]] for e in
                                (e for e in graph2.e_in_dif(sink, ind_layer[-1])
                                 if graph.nodes[e[0]]["sector"] == layers[-2][1])) == 1), name="flow_sink")
        m.optimize()
        objectives.append(m.ObjVal)

        # Extract the shortest path if demanded
        if get_paths:
            path = []
            for (i), v in x.items():
                if v.X > 0.9:
                    path.append(i)
            paths.append(path)

    objectives_cum = sum(objectives)
    if get_paths:
        return objectives_cum, paths
    else:
        return objectives_cum


def test_global(graph, costs, source, sink, structure_tree, graph2):
    """
    Calculates the objective for a given global tree and scenarios.

    Parameter:
        - graph (DiGraph): Directed Graph
        - costs (DataFrame): Contains edge costs
        - source (int): Startpoint
        - sink (int): Endpoint
        - structure_tree (DTree) - Contains the structure of the decision tree including the meta solutions
        - graph2 (GraphDouble) - Contains information about the relationship of the graph and its sectors

    Return:
        - cumulated_objective (float) - cumulated objective value
    """
    st = structure_tree
    if st.depth == 2:
        visited_sectors = [st.meta_sol1, st.meta_sol2, st.meta_sol3, st.meta_sol4]
    elif st.depth == 1:
        visited_sectors = [st.meta_sol1, st.meta_sol2]

    metas = []
    predictions = []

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
            if q0 and not q1:
                # Leaf 1
                predictions.append(metas[1])
            if not q0 and q2:
                # Leaf 2
                predictions.append(metas[2])
            if not q0 and not q2:
                # Leaf 3
                predictions.append(metas[3])

    elif st.depth == 1:
        for scenario in range(len(costs)):
            if costs[st.feature1][scenario] <= st.threshold1:
                predictions.append(metas[0])
            else:
                predictions.append(metas[1])

    # Find for every scenario the shortest path given the restrictions from the meta solution
    cumulated_objective = 0
    for scenario in range(len(costs)):
        layers = predictions[scenario]
        ind_layer = range(len(layers))
        m = Model("sp_constrained")
        m.Params.OutputFlag = 0
        x = m.addVars(range(len(costs.columns)), ind_layer, vtype=GRB.BINARY, name="x")
        m.setObjective(quicksum(costs[e][scenario] * x[e, delta] for e in range(len(costs.columns)) for delta in ind_layer))
        m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], 0] for e in graph2.e_in(source, 0))
                     - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in graph2.e_out_same(source))
                     - quicksum(x[graph.edges[e]["edg_ind"], 0] for e in (e for e in graph2.e_out_dif(source, 0)
                                                                          if graph.nodes[e[1]]["sector"] == layers[1]))
                     == -1), name="flow_source")
        m.addConstrs((quicksum(x[graph.edges[e]["edg_ind"], delta - 1] for e in (e for e in graph2.e_in_dif(v, delta) if
                                                                                 graph.nodes[e[0]]["sector"] == layers[delta - 1]))
                      + quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_in_same(v))
                      - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in graph2.e_out_same(v))
                      - quicksum(x[graph.edges[e]["edg_ind"], delta] for e in (e for e in graph2.e_out_dif(v, delta) if
                                                                               graph.nodes[e[1]]["sector"] == layers[delta + 1])) == 0
                      for delta in ind_layer for v in (v for v in graph.nodes if v not in (source, sink) and
                                                       graph.nodes[v]["sector"] == layers[delta])), name="flow_conservation")
        m.addConstr((quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-1]] for e in graph2.e_in_same(sink))
                     + quicksum(x[graph.edges[e]["edg_ind"], ind_layer[-2]] for e in
                                (e for e in graph2.e_in_dif(sink, ind_layer[-1])
                                 if graph.nodes[e[0]]["sector"] == layers[-2])) == 1), name="flow_sink")
        m.optimize()

        cumulated_objective += m.ObjVal

    return cumulated_objective


def test_sp_one_meta(graph, c, one_meta, source, sink, graph2):
    """
    Returns objective for given scenarios and meta solution.

    Parameter:
        - graph (DiGraph): Directed graph
        - c (DataFrame): Contains edge costs
        - one_meta (list): Meta solution
        - source (int): Startpoint
        - sink (int): Endpoint
        - graph2 (GraphDouble): Contains information about the relationship of the graph and its sectors

    Return:
        - objective (float) - Objective value
    """
    no_scenarios = len(c.index)
    meta_solutions = [one_meta for _ in range(no_scenarios)]
    objective = find_sp_w_rest(graph, c, meta_solutions, source, sink, False, graph2)
    return objective


def test_sp_one_micro(c, one_micro):
    """
    Returns objective for given scenarios and micro solution.

    Parameter:
        - c (DataFrame): Contains edge costs
        - one_micro (list): Meta solution

    Return:
        - objective (float) - Objective value
    """
    objective = 0
    no_scenarios = len(c.index)
    for scenario in range(no_scenarios):
        for ind_choose_edge in one_micro:
            objective += c[ind_choose_edge][scenario]
    return objective


def get_meta_from_m2m(graph, structure_tree, source, sink, dict_c_to_e):
    """
    Generates a decision tree with meta solutions in its leaves given a tree with micro solutions.

    Parameter:
        - graph (DiGraph): Directed graph
        - structure_tree (DTree): Contains the structure of the decision tree including the micro solutions
        - costs (DataFrame): Contains edge costs
        - source (int): Startpoint
        - sink (int): Endpoint
        - dict_c_to_e (dict): maps costs on edges

    Return:
        - structure_tree (DTree) - Contains the structure of the decision tree including the meta solutions
    """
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


def test_on_m2m(c_test, structure_tree):
    """
    Returns the objective value and the solution for given scenarios and (global) decision tree which was generated using
    the approach from Goerigk/ Hartisch (2023).

    Parameter:
        - costs (DataFrame): Cost array
        - tree_structure (DTree) - Structure of the generated decision tree

    Return:
        - obj_cum (float) - Cumulative objective value
    """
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


def test_approaches(df, no_scenarios, grid_size, no_feats, max_sectors, np_seed, methods):
    """
    Creates an instance for shortest path and uses the following approaches for generating solutions: Opt, MICRO2, MICRO4,
    MIP2, MIP4, M2M2, M2M4, LH2, LH4. Returns objectives and runtime.

    Parameter:
        - df (DataFrame): Dataframe for saving the results
        - no_scenarios (int): number of scenarios to generate (includes training and testing)
        - grid_size (int): Number of nodes per axis
        - no_feats (int): Number of districts
        - max_sectors (int): Number of sectors which can be visited as part of one solution
        - np_seed (int): Seed for numpy.random
        - methods (str): Methods, which are used one the created data. If "heu" more scenarios are created.

    Return:
        - results (Results) - Contains objectives and runtime information
        - df (DataFrame): Dataframe containing the results
    """
    # Make instance
    graph, c_train, c_test, sectors, source, sink, dict_c_to_e = get_instance_grid(no_scenarios, np_seed, methods,
                                                                                   no_feats, grid_size)
    graph2 = cl.GraphDouble(graph, max_sectors)
    meta_graph = make_meta_graph(no_feats)

    # Optimal approach (benchmark)
    st = time.time()
    obj_train_opt = find_sp_opt(graph, c_train, source, sink, False)
    opt_time = time.time()-st
    obj_test_opt = find_sp_opt(graph, c_test, source, sink, False)

    if methods == "all":
        # Global decision tree (2)
        st = time.time()
        obj_train_glob_2, gap_glob_2, structure_glob_2 = solve_sp_global_2(graph, c_train, sectors, source,
                                                                           sink, max_sectors, meta_graph, graph2)
        glob_2_time = time.time()-st
        obj_test_glob_2 = test_global(graph, c_test, source, sink, structure_glob_2, graph2)

        # Global decision tree (2) - gg
        st = time.time()
        obj_train_glob_2_gg, gap_glob_2_gg, structure_glob_2_gg = solve_sp_global_2_grid(graph, c_train, sectors,
                                                                                         source, sink, max_sectors,
                                                                                         meta_graph, graph2)
        glob_2_time_gg = time.time()-st
        obj_test_glob_2_gg = test_global(graph, c_test, source, sink, structure_glob_2_gg, graph2)

        # # Global decision tree (4)
        st = time.time()
        obj_train_glob_4, gap_glob_4, structure_glob_4 = solve_sp_global_4(graph, c_train, sectors, source, sink,
                                                                           max_sectors, meta_graph, graph2)
        glob_4_time = time.time()-st
        obj_test_glob_4 = test_global(graph, c_test, source, sink, structure_glob_4, graph2)

        # # Global decision tree (4) - gg
        st = time.time()
        obj_train_glob_4_gg, gap_glob_4_gg, structure_glob_4_gg = solve_sp_global_4_grid(graph, c_train, sectors,
                                                                                         source, sink, max_sectors,
                                                                                         meta_graph, graph2)
        glob_4_time_gg = time.time()-st
        obj_test_glob_4_gg = test_global(graph, c_test, source, sink, structure_glob_4_gg, graph2)

    # MG/MH 2023 (benchmark) (2)
    st = time.time()
    obj_train_m2m_2, gap_m2m_2, structure_m2m_2 = solve_sp_m2m_2(graph, c_train, source, sink)
    m2m_2_time = time.time()-st
    obj_test_m2m_2 = test_on_m2m(c_test, structure_m2m_2)

    # # MG/MH 2023 (benchmark) (4)
    st = time.time()
    obj_train_m2m_4, gap_m2m_4, structure_m2m_4 = solve_sp_m2m_4(graph, c_train, source, sink)
    m2m_4_time = time.time()-st
    obj_test_m2m_4 = test_on_m2m(c_test, structure_m2m_4)

    # Learning heuristic (2)
    obj_opt, sol_opt = find_sp_opt(graph, c_train, source, sink, True)
    st = time.time()
    structure_heuristic_2, gap_heu_2 = learning_heuristic(graph, c_train, source, sink, sol_opt, 2, graph2)
    heu_2_time = time.time()-st
    obj_train_heu_2 = test_global(graph, c_train, source, sink, structure_heuristic_2, graph2)
    obj_test_heu_2 = test_global(graph, c_test, source, sink, structure_heuristic_2, graph2)

    # Learning heuristic (4)
    st = time.time()
    structure_heuristic_4, gap_heu_4 = learning_heuristic(graph, c_train, source, sink, sol_opt, 4, graph2)
    heu_4_time = time.time()-st
    obj_train_heu_4 = test_global(graph, c_train, source, sink, structure_heuristic_4, graph2)
    obj_test_heu_4 = test_global(graph, c_test, source, sink, structure_heuristic_4, graph2)

    # M2M heuristic (2)
    structure_heu_m2m_2 = get_meta_from_m2m(graph, structure_m2m_2, source, sink, dict_c_to_e)
    obj_train_heu_m2m_2 = test_global(graph, c_train, source, sink, structure_heu_m2m_2, graph2)
    obj_test_heu_m2m_2 = test_global(graph, c_test, source, sink, structure_heu_m2m_2, graph2)

    # M2M heuristic (4)
    structure_heu_m2m_4 = get_meta_from_m2m(graph, structure_m2m_4, source, sink, dict_c_to_e)
    obj_train_heu_m2m_4 = test_global(graph, c_train, source, sink, structure_heu_m2m_4, graph2)
    obj_test_heu_m2m_4 = test_global(graph, c_test, source, sink, structure_heu_m2m_4, graph2)

    # One meta solution for all scenarios
    st = time.time()
    obj_train_one_meta, sol_one_meta = solve_sp_one_meta(graph, c_train, sectors, source, sink,
                                                         max_sectors)
    one_meta_time = time.time()-st
    obj_test_one_meta = test_sp_one_meta(graph, c_test, sol_one_meta, source, sink, graph2)

    # One micro solution for all scenarios
    st = time.time()
    obj_train_one_micro, sol_one_micro = solve_sp_one_micro(graph, c_train, source, sink)
    one_micro_time = time.time() - st
    obj_test_one_micro = test_sp_one_micro(c_test, sol_one_micro)

    # save results
    if methods == "all":
        df.loc[len(df)] = [grid_size, no_feats, no_scenarios, max_sectors, np_seed,
                           opt_time, obj_train_opt, obj_test_opt,
                           glob_2_time, gap_glob_2, obj_train_glob_2, obj_test_glob_2,
                           glob_4_time, gap_glob_4, obj_train_glob_4, obj_test_glob_4,
                           glob_2_time_gg, gap_glob_2_gg, obj_train_glob_2_gg, obj_test_glob_2_gg,
                           glob_4_time_gg, gap_glob_4_gg, obj_train_glob_4_gg, obj_test_glob_4_gg,
                           m2m_2_time, gap_m2m_2, obj_train_m2m_2, obj_test_m2m_2,
                           m2m_4_time, gap_m2m_4, obj_train_m2m_4, obj_test_m2m_4,
                           heu_2_time, gap_heu_2, obj_train_heu_2, obj_test_heu_2,
                           heu_4_time, gap_heu_4, obj_train_heu_4, obj_test_heu_4,
                           obj_train_heu_m2m_2, obj_test_heu_m2m_2, obj_train_heu_m2m_4, obj_test_heu_m2m_4,
                           one_meta_time, obj_train_one_meta, obj_test_one_meta,
                           one_micro_time, obj_train_one_micro, obj_test_one_micro]
    else:
        df.loc[len(df)] = [grid_size, no_feats, no_scenarios, max_sectors, np_seed,
                           opt_time, obj_train_opt, obj_test_opt,
                           m2m_2_time, gap_m2m_2, obj_train_m2m_2, obj_test_m2m_2,
                           m2m_4_time, gap_m2m_4, obj_train_m2m_4, obj_test_m2m_4,
                           heu_2_time, gap_heu_2, obj_train_heu_2, obj_test_heu_2,
                           heu_4_time, gap_heu_4, obj_train_heu_4, obj_test_heu_4,
                           obj_train_heu_m2m_2, obj_test_heu_m2m_2, obj_train_heu_m2m_4, obj_test_heu_m2m_4,
                           one_meta_time, obj_train_one_meta, obj_test_one_meta,
                           one_micro_time, obj_train_one_micro, obj_test_one_micro]

    return df

