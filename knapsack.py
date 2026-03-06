import time
import warnings

from gurobipy import *
import numpy as np
from sklearn.tree import DecisionTreeClassifier

import classes as cl

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

global_time_limit = 900
symmetry = False


# ++++++++++ functions for instance generation ++++++++++
def get_ks_instance(no_scenarios, no_items, no_feats, np_seed, methods):
    """
    Returns an instance for knapsack (4 groups, items equally distributed).

    Parameter:
        - no_scenarios (int): Number of scenarios to generate for training
        - no_items (int): Number of items per scenario
        - no_feats (int): Number of sol features
        - np_seed (int): Seed for numpy
        - methods (str): Methods, which are used one the created data. If "heu" more scenarios and items are made.

    Returns:
        - c_test (ndarray) - Cost array, evaluation
        - c_train (ndarray) - Cost array, tests
        - w (ndarray) - Weight vector
        - budget (float) - Budget
        - grouping (list) - Indices of items grouped
        - big_m (float) - Big M for MIP
        - epsilon (float) - Epsilon for MIP
    """
    np.random.seed(np_seed)
    if methods == "heu":
        no_scenarios_generated = 300
        no_items_generated = 200
    else:
        no_scenarios_generated = 150
        no_items_generated = 50
    c = np.zeros((no_scenarios_generated, no_items_generated))
    midpoints = []
    deviations = []
    # Sampling midpoints and deviations
    for e in range(no_items_generated):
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
        for e in range(no_items_generated):
            ran = np.random.random_sample()
            ub = (1 + deviations[e][t]) * midpoints[e][t]
            lb = (1 - deviations[e][t]) * midpoints[e][t]
            c[i][e] = ran * (ub - lb) + lb
    c = np.round(c, decimals=2)
    w = np.random.uniform(0.1, 10, no_items_generated)
    w = np.round(w, decimals=2)
    budget = 0.5 * w[:no_items].sum()
    grouping = np.array_split(range(no_items), no_feats)
    c_train = c[:no_scenarios, :no_items]
    c_test = c[-100:, :no_items]
    epsilon = 100000
    big_m = 0
    for i in range(no_items):
        for j in range(no_scenarios):
            for k in range(j+1, no_scenarios):
                epsilon = min(epsilon, max(abs(c_train[j][i]-c_train[k][i]), 0.0001))
    for l in range(no_scenarios):
        big_m = max(big_m, sum(c_train[l]))
    return c_test, c_train, w, budget, grouping, big_m, epsilon


# ++++++++++ functions for training ++++++++++
def solve_ks_global_2(c, w, budget_glob, grouping, big_m, epsilon):
    """
    Returns the objective value and the gap for a knapsack instance after 5 minutes of
    solving. Tree has a fixed depth of 1.

    Parameter:
        - c (ndarray): Cost array
        - w (ndarray): Weight vector
        - budget_glob (float): Budget
        - grouping (list): Indices of items grouped
        - big_m (float): Big M for MIP
        - epsilon (float): Epsilon for MIP

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure_tree (DTree) - Structure of the generated decision tree
    """
    m = Model("knapsack_new2")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    F = range(len(grouping))  # Sol. feats
    N = range(len(c))  # Scenarios
    K = range(2)  # Leaves
    Q = range(1)  # Queries
    n = range(len(c[0]))  # Items
    S = [[1]]
    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=c.min()-epsilon-0.0000001, ub=c.max())
    C = m.addVars(K, F, vtype=GRB.CONTINUOUS, name="C")
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")
    x = m.addVars(N, n, vtype=GRB.BINARY, name="x")
    m.setObjective(quicksum(c[j][i] * x[j, i] for i in n for j in N), GRB.MAXIMIZE)
    m.addConstrs(quicksum(l[j, k] for k in K) == 1 for j in N)
    m.addConstrs(quicksum(d[i, q] for i in n) == 1 for q in Q)
    m.addConstrs(quicksum(c[j][i] * d[i, q] for i in n) <= b[q] - epsilon + big_m * quicksum(l[j, k] for k in S[q]) for q in Q for j in N)
    m.addConstrs(b[q] + epsilon - big_m * (1 - quicksum(l[j, k] for k in S[q])) <= quicksum(c[j][i] * d[i, q] for i in n) for q in Q for j in N)
    m.addConstrs(quicksum(w[i] * x[j, i] for i in grouping[f]) <= C[k, f] + big_m * (1-l[j, k]) for f in F for k in K for j in N)
    m.addConstrs(quicksum(C[k, f] for f in F) <= budget_glob for k in K)
    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(1, symmetry, "glob_2")
    for (i), v in d.items():
        if v.X > 0.1:
            structure_tree.feature1 = i[0]
    for i, v in b.items():
        structure_tree.threshold1 = v.X
    for (i), v in C.items():
        if i[0] == 0:
            structure_tree.meta_sol1.append(v.X)
        if i[0] == 1:
            structure_tree.meta_sol2.append(v.X)

    assignment = []
    for (i), v in l.items():
        if v.X > 0.1:
            assignment.append(i[1])
    structure_tree.assignment_mip = assignment
    buy_dec = []
    for (i), v in x.items():
        if v.X > 0.1:
            buy_dec.append(i)
    structure_tree.buy_dec_mip = buy_dec

    structure_tree.scale_ms(budget_glob)

    return m.ObjVal, m.MIPGap, structure_tree


def solve_ks_global_4(c, w, budget_glob, grouping, big_m, epsilon):
    """
    Returns the objective value and the gap for a knapsack instance after 5 minutes of
    solving. Tree has a fixed depth of 2.

    Parameter:
        - c (ndarray): Cost array
        - w (ndarray): Weight vector
        - budget_glob (float): Budget
        - grouping (list): Indices of items grouped
        - big_m (float): Big M for MIP
        - epsilon (float): Epsilon for MIP

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure (DTree) - Structure of the generated decision tree
    """
    m = Model("knapsack_new4")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    F = range(len(grouping))  # Sol. Features
    N = range(len(c))  # Scenarios
    K = range(4)  # Leaves

    Q = range(3)

    n = range(len(c[0]))  # Items
    S = [[2, 3], [1, 3]]
    A_L = [[0, 1], [0], [2], []]
    A_R = [[], [1], [0], [0, 2]]

    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=c.min()-epsilon-0.0000001, ub=c.max())
    C = m.addVars(K, F, vtype=GRB.CONTINUOUS, name="C")
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")
    x = m.addVars(N, n, vtype=GRB.BINARY, name="x")
    m.setObjective(quicksum(c[j][i] * x[j, i] for i in n for j in N), GRB.MAXIMIZE)
    m.addConstrs(quicksum(l[j, k] for k in K) == 1 for j in N)
    m.addConstrs(quicksum(d[i, q] for i in n) == 1 for q in Q)

    m.addConstrs((quicksum(c[j][i] * d[i, q] for i in n) <= b[q] - epsilon + big_m * (1-l[j, k]) for k in K for j in N for q in A_L[k]), name="left_not_sym")
    m.addConstrs((b[q] + epsilon <= quicksum(c[j][i] * d[i, q] for i in n) + big_m * (1-l[j, k]) for k in K for j in N for q in A_R[k]), name="right_not_sym")

    m.addConstrs((quicksum(w[i] * x[j, i] for i in grouping[f]) <= C[k, f] + big_m * (1-l[j, k]) for f in F for k in K for j in N), name="budget_frag")
    m.addConstrs((quicksum(C[k, f] for f in F) <= budget_glob for k in K), name="budget_all")
    m.optimize()

    # Extract tree structure
    structure_tree = cl.DTree(2, symmetry, "glob_4")
    for (i), v in d.items():
        if v.X > 0.1:
            if i[1] == 0:
                structure_tree.feature1 = i[0]
            elif i[1] == 1:
                structure_tree.feature2 = i[0]
            elif i[1] == 2:
                structure_tree.feature3 = i[0]
    for i, v in b.items():
        if i == 0:
            structure_tree.threshold1 = v.X
        elif i == 1:
            structure_tree.threshold2 = v.X
        elif i == 2:
            structure_tree.threshold3 = v.X
    for (i), v in C.items():
        if i[0] == 0:
            structure_tree.meta_sol1.append(v.X)
        elif i[0] == 1:
            structure_tree.meta_sol2.append(v.X)
        elif i[0] == 2:
            structure_tree.meta_sol3.append(v.X)
        elif i[0] == 3:
            structure_tree.meta_sol4.append(v.X)

    group_dict = {}
    for index, sublist in enumerate(grouping):
        for val in sublist:
            group_dict[val] = index

    arr_weight_check = np.zeros((len(c), len(grouping)))

    assignment = []
    for (i), v in l.items():
        if v.X > 0.1:
            assignment.append(i[1])
    structure_tree.assignment_mip = assignment
    buy_dec = []
    for (i), v in x.items():
        if v.X > 0.1:
            buy_dec.append(i)
            arr_weight_check[i[0]][group_dict[i[1]]] += w[i[1]]
    structure_tree.buy_dec_mip = buy_dec

    structure_tree.scale_ms(budget_glob)

    m.update()

    return m.ObjVal, m.MIPGap, structure_tree, m


def solve_ks_m2m_2(c, w, budget_glob, big_m, epsilon):
    """
    Returns the objective value and the gap for a knapsack instance by solving the MIP formulation of Goerigk/ Hartisch (2023).
    Tree has a fixed depth of 1.

    Parameter:
        - c (ndarray): Cost array
        - w (ndarray): Weight vector
        - budget_glob (float): Budget
        - big_m (float): Big M for MIP
        - epsilon (float): Epsilon for MIP

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure (DTree) - Structure of the generated decision tree
    """
    m = Model("dt_knapsack")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    N = range(len(c))  # Scenarios
    K = range(2)  # Leaves
    Q = range(1)  # Queries
    n = range(len(c[0]))  # Items
    S = [[1]]
    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=c.min()-epsilon-0.0000001, ub=c.max())
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")
    x = m.addVars(n, K, vtype=GRB.BINARY, name="x")
    m.setObjective(quicksum(l[j, k] * c[j][i] * x[i, k] for i in n for k in K for j in N), GRB.MAXIMIZE)
    m.addConstrs(quicksum(l[j, k] for k in K) == 1 for j in N)
    m.addConstrs(quicksum(d[i, q] for i in n) == 1 for q in Q)
    m.addConstrs(quicksum(c[j][i] * d[i, q] for i in n) <= b[q] - epsilon + big_m * quicksum(l[j, k] for k in S[q]) for q in Q for j in N)
    m.addConstrs(b[q] + epsilon - big_m * (1 - quicksum(l[j, k] for k in S[q])) <= quicksum(c[j][i] * d[i, q] for i in n) for q in Q for j in N)
    m.addConstrs(quicksum(w[i] * x[i, k] for i in n) <= budget_glob for k in K)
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

    structure_tree.eps = epsilon

    return m.ObjVal, m.MIPGap, structure_tree


def solve_ks_m2m_4(c, w, budget_glob, big_m, epsilon):
    """
    Returns the objective value and the gap for a knapsack instance by solving the MIP formulation of Goerigk/ Hartisch
    (2023). Tree has a fixed depth of 2.

    Parameter:
        - c (ndarray): Cost array
        - w (ndarray): Weight vector
        - budget_glob (float): Budget
        - big_m (float): Big M for MIP
        - epsilon (float): Epsilon for MIP

    Return:
        - m.ObjVal (float) - Objective value
        - m.MIPGap (float) - Gap
        - structure (DTree) - Structure of the generates decision tree
    """
    m = Model("dt_knapsack")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    N = range(len(c))  # Scenarios
    K = range(4)  # Leaves
    Q = range(3)

    n = range(len(c[0]))  # Items
    S = [[2, 3], [1, 3]]
    A_L = [[0, 1], [0], [2], []]
    A_R = [[], [1], [0], [0, 2]]

    b = m.addVars(Q, vtype=GRB.CONTINUOUS, name="b", lb=c.min()-epsilon-0.0000001, ub=c.max())
    d = m.addVars(n, Q, vtype=GRB.BINARY, name="d")
    l = m.addVars(N, K, vtype=GRB.BINARY, name="l")
    x = m.addVars(n, K, vtype=GRB.BINARY, name="x")
    m.setObjective(quicksum(l[j, k] * c[j][i] * x[i, k] for i in n for k in K for j in N), GRB.MAXIMIZE)
    m.addConstrs(quicksum(l[j, k] for k in K) == 1 for j in N)
    m.addConstrs(quicksum(d[i, q] for i in n) == 1 for q in Q)

    m.addConstrs((quicksum(c[j][i] * d[i, q] for i in n) <= b[q] - epsilon + big_m * (1-l[j, k]) for k in K for j in N for q in A_L[k]), name="left_not_sym")
    m.addConstrs((b[q] + epsilon <= quicksum(c[j][i] * d[i, q] for i in n) + big_m * (1-l[j, k]) for k in K for j in N for q in A_R[k]), name="right_not_sym")

    m.addConstrs(quicksum(w[i] * x[i, k] for i in n) <= budget_glob for k in K)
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

    structure_tree.eps = epsilon

    return m.ObjVal, m.MIPGap, structure_tree, m


def solve_ks_opt(c, w, budget_glob):
    """
    Returns the objective value and solution for a knapsack instance by solving each scenario to optimality.

    Parameter:
        - c (ndarray): Cost array
        - w (ndarray): Weight vector
        - budget_glob (float): Budget

    Returns:
        - obj_cum (float) - Objective value
        - solutions (ndarray) - Optimal solutions
    """
    obj_cum = 0
    solutions = np.empty(c.shape)
    items = range(len(c[0]))
    # Solve each scenario as independent knapsack problem and cumulate the objective values
    for j in range(len(c)):
        m = Model("knapsack_opt")
        m.Params.OutputFlag = 0
        x = m.addVars(items, vtype=GRB.BINARY)
        m.setObjective(quicksum(c[j][i]*x[i] for i in items), GRB.MAXIMIZE)
        m.addConstr(quicksum(x[i]*w[i] for i in items) <= budget_glob, name="budget")
        m.optimize()
        obj_cum += m.ObjVal
        for v in m.getVars():
            solutions[j][v.index] = v.X
    return obj_cum, solutions


def learning_heuristic(c, w, budget_glob, grouping, solutions, no_leaves):
    """
    Applies the learning heuristic for the generation of decision trees and returns the found tree.

    Parameter:
        - c (ndarray): Cost array
        - w (ndarray): Weight vector
        - budget_glob (float): Budget
        - grouping (list): Indices of items grouped
        - solutions (list): Optimal solutions for the given datapoints
        - no_leaves (int): Number of leaves of the tree to generate

    Return:
        - structure (DTree) - Structure of the generates decision tree
        - gap (float) - Optimality gap
    """
    # determine the budget used
    meta_solutions = []
    for scenario in range(len(c)):
        meta_solution = []
        for fragment in range(len(grouping)):
            C_frag = 0
            for item in grouping[fragment]:
                C_frag += w[item] * solutions[scenario][item]
            meta_solution.append(C_frag)
        meta_solutions.append(meta_solution)

    # scale to budget
    meta_solutions_scaled = []
    for ms in meta_solutions:
        ms_sc = []
        for entry in ms:
            ms_sc.append(entry / sum(ms) * budget_glob)
        meta_solutions_scaled.append(ms_sc)

    # get rid of duplicates
    meta_sol_sets = set(map(tuple, meta_solutions_scaled))
    meta_solutions_cleaned = list(map(list, meta_sol_sets))

    # calculate objective for every combination of scenario and meta solution
    obj_val_matrix = np.zeros((len(c), len(meta_solutions_cleaned)))
    for scenario in range(len(c)):
        for idx, meta_solution in enumerate(meta_solutions_cleaned):
            obj_val, sol = solve_ks_frag(c[scenario], w, grouping, meta_solutions_cleaned[idx])
            obj_val_matrix[scenario][idx] = obj_val

    label = []
    gap = 0.0
    # if number of meta solutions is >= number of leaves, determine the best ones
    if len(meta_solutions_cleaned) > no_leaves:
        m = Model(name="ip1_heuristic")
        m.Params.OutputFlag = 0
        m.setParam('TimeLimit', global_time_limit)
        scens = range(len(c))
        sols = range(len(meta_solutions_cleaned))
        x = m.addVars(scens, sols, vtype=GRB.INTEGER, name="x")
        y = m.addVars(sols, vtype=GRB.INTEGER, name="y")
        m.setObjective(quicksum(obj_val_matrix[sc][so]*x[sc, so] for sc in scens for so in sols), GRB.MAXIMIZE)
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
        for scenario in range(len(c)):
            label.append(np.argmax(obj_val_matrix[scenario]))

    structure_tree = cl.DTree(int(no_leaves/2), symmetry, "heu_sk")
    if no_leaves == 2:
        dt = DecisionTreeClassifier(max_depth=1)
        dt.fit(c, np.array(label))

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

        structure_tree.feature1 = structure[0][0]
        structure_tree.threshold1 = structure[1][0]
        structure_tree.sc_meta_s1 = structure[2][0]
        structure_tree.sc_meta_s2 = structure[2][1]

        structure_tree.scale_ms(budget_glob)

        return structure_tree, gap

    else:
        dt = DecisionTreeClassifier(max_depth=2)
        dt.fit(c, np.array(label))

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
            if not dt.tree_.children_left[dt.tree_.children_right[0]] == \
                   dt.tree_.children_right[dt.tree_.children_right[0]]:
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
        structure_tree.sc_meta_s1 = structure[2][0]
        structure_tree.sc_meta_s2 = structure[2][1]
        structure_tree.sc_meta_s3 = structure[2][2]
        structure_tree.sc_meta_s4 = structure[2][3]

        return structure_tree, gap


def solve_ks_one_meta(c, w, budget_glob, grouping):
    """
    Returns one optimal meta solution for given scenarios (max sum).

    Parameter:
        - c (ndarray): Cost array
        - w (ndarray): Weight vector
        - budget_glob (float): Budget
        - grouping (list): Indices of items grouped

    Return:
        - m.ObjVal (float) - Objective value
        - scaled_sol (list) - Meta solution (scaled)
    """
    m = Model("ks_1_meta")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    F = range(len(grouping))  # Sol. Feats
    N = range(len(c))  # Scenarios
    n = range(len(c[0]))  # Items
    C = m.addVars(F, vtype=GRB.CONTINUOUS, name="C")
    x = m.addVars(N, n, vtype=GRB.BINARY, name="x")
    m.setObjective(quicksum(c[j][i] * x[j, i] for i in n for j in N), GRB.MAXIMIZE)
    m.addConstrs(quicksum(w[i] * x[j, i] for i in grouping[f]) <= C[f] for f in F for j in N)
    m.addConstr(quicksum(C[f] for f in F) <= budget_glob)
    m.optimize()
    sol = []
    # get solution
    for _, v in C.items():
        sol.append(v.X)
    # scale meta solution
    scaled_sol = []
    for val in sol:
        if sum(sol) == 0:
            scaled_sol.append(0.0)
        else:
            scaled_sol.append(val / sum(sol) * budget_glob)
    return m.ObjVal, scaled_sol


def solve_ks_one_micro(c, w, budget_glob):
    """
    Returns one optimal micro solution for given scenarios (max sum).

    Parameter:
        - c (ndarray): Cost array
        - w (ndarray): Weight vector
        - budget_glob (float): Budget

    Return:
        - m.ObjVal (float) - Objective value
        - micro_sol (list) - Micro solution
    """
    m = Model("ks_1_micro")
    m.Params.OutputFlag = 0
    m.setParam('TimeLimit', global_time_limit)
    N = range(len(c))  # Scenarios
    n = range(len(c[0]))  # Items
    x = m.addVars(n, vtype=GRB.BINARY, name="x")
    m.setObjective(quicksum(c[j][i] * x[i] for i in n for j in N), GRB.MAXIMIZE)
    m.addConstr(quicksum(x[i]*w[i] for i in n) <= budget_glob)
    m.optimize()
    micro_sol = []
    for i in n:
        micro_sol.append(round(x[i].x, 0))
    return m.ObjVal, micro_sol


# ++++++++++ functions for testing ++++++++++
def test_ks_global(costs, w, grouping, structure_tree):
    """
    Returns the objective value and the solution for given scenarios and (global) decision tree which was generated.

    Parameter:
        - costs (ndarray): Cost array
        - w (ndarray): Weight vector
        - grouping (list): Indices of items grouped
        - tree_structure (DTree) - Structure of the generated decision tree

    Return:
        - obj_cum (float) - Cumulative objective value
        - solutions (ndarray) - Solutions for the data
    """
    st = structure_tree
    predictions = []

    assign_eval = []

    if st.depth == 2:
        for scenario in range(len(costs)):
            q0 = False
            q1 = False
            q2 = False
            if costs[scenario][st.feature1] <= st.threshold1:
                q0 = True
            if costs[scenario][st.feature2] <= st.threshold2:
                q1 = True
            if costs[scenario][st.feature3] <= st.threshold3:
                q2 = True

            if st.symmetry:
                q2 = q1
            if q0 and q1:
                # Leaf 0
                predictions.append(st.sc_meta_s1)
                assign_eval.append(0)
            if q0 and not q1:
                # Leaf 1
                predictions.append(st.sc_meta_s2)
                assign_eval.append(1)
            if not q0 and q2:
                # Leaf 2
                predictions.append(st.sc_meta_s3)
                assign_eval.append(2)
            if not q0 and not q2:
                # Leaf 3
                predictions.append(st.sc_meta_s4)
                assign_eval.append(3)

    elif st.depth == 1:
        for scenario in range(len(costs)):
            if costs[scenario][st.feature1] <= st.threshold1:
                predictions.append(st.sc_meta_s1)
                assign_eval.append(0)
            else:
                predictions.append(st.sc_meta_s2)
                assign_eval.append(1)

    labels = np.vstack(predictions)

    obj_cum, solutions = solve_ks_frag(costs, w, grouping, labels)
    return obj_cum


def test_on_m2m(costs, structure_tree):
    """
    Returns the objective value and the solution for given scenarios and (global) decision tree which was generated
    using the approach from Goerigk/ Hartisch (2023).

    Parameter:
        - costs (ndarray): Cost array
        - tree_structure (DTree) - Structure of the generated decision tree

    Return:
        - obj_cum (float) - Cumulative objective value
        - solutions (ndarray) - Solutions for the data
    """
    st = structure_tree
    list_solutions = []
    obj_cum = 0

    if st.depth == 2:
        for scenario in range(len(costs)):
            q0 = False
            q1 = False
            q2 = False
            if costs[scenario][st.feature1] <= st.threshold1:
                q0 = True
            if costs[scenario][st.feature2] <= st.threshold2:
                q1 = True
            if costs[scenario][st.feature3] <= st.threshold3:
                q2 = True
            if st.symmetry:
                q2 = q1
            if q0 and q1:
                # Leaf 0
                list_solutions.append(st.solution1)
                obj_cum += np.matmul(st.solution1, costs[scenario])
            if q0 and not q1:
                # Leaf 1
                list_solutions.append(st.solution2)
                obj_cum += np.matmul(st.solution2, costs[scenario])
            if not q0 and q2:
                # Leaf 2
                list_solutions.append(st.solution3)
                obj_cum += np.matmul(st.solution3, costs[scenario])
            if not q0 and not q2:
                # Leaf 3
                list_solutions.append(st.solution4)
                obj_cum += np.matmul(st.solution4, costs[scenario])

    if st.depth == 1:
        for scenario in range(len(costs)):
            if costs[scenario][st.feature1] <= st.threshold1:
                list_solutions.append(st.solution1)
                obj_cum += np.matmul(st.solution1, costs[scenario])
            else:
                list_solutions.append(st.solution2)
                obj_cum += np.matmul(st.solution2, costs[scenario])

    return obj_cum


def test_ks_one_meta(costs, w, grouping, meta_sol):
    """
    Calculates the objective for given scenarios and one meta solution.

    Parameter:
        - c (DataFrame): Scenarios
        - w (ndarray): Weight vector
        - grouping (list): Indices of items grouped
        - meta_sol (list): Knapsack meta solution

    Return:
        - obj (float) - Objective value
    """
    no_scenarios = len(costs)
    sol_array = np.tile(np.array(meta_sol), (no_scenarios, 1))
    obj, solutions = solve_ks_frag(costs, w, grouping, sol_array)
    return obj


def test_ks_one_micro(c, micro_sol):
    """
    Calculates the objective for given scenarios and one micro solution.

    Parameter:
        - c (DataFrame): Scenarios
        - micro_sol (list): Knapsack solution

    Return:
        - cum_obj (float) - Objective value
    """
    cum_obj = 0
    for j in range(len(c)):
        for i in range(len(c[0])):
            cum_obj += c[j][i]*micro_sol[i]
    return cum_obj


def get_meta_from_m2m(w, global_budget, grouping, structure_tree):
    """
    Generates for a given decision tree which was build using the scheme from Goerigk/ Hartisch (2023) a corresponding
    tree with meta solutions in the leaves.

    Parameter:
        - w (ndarray): Weight vector
        - grouping (list): Indices of items grouped
        - tree_structure (DTree) - Structure of the decision tree generated using the approach from Goerigk/ Hartisch
        (2023)
    Return:
        - st (DTree) - Structure of the decision tree generated but with meta solution
    """
    st = structure_tree

    if int(st.depth) == 1:
        solutions = [st.solution1, st.solution2]
    elif int(st.depth) == 2:
        solutions = [st.solution1, st.solution2, st.solution3, st.solution4]

    for ind_sol, sol in enumerate(solutions):
        for ind_feat, feature in enumerate(grouping):
            budget_feat = 0.0
            for item in feature:
                if sol[item] > 0.9:
                    budget_feat += w[item]
            st.add_budget(ind_sol+1, budget_feat)

    st.scale_ms(global_budget)

    return st


def solve_ks_frag(costs, w, grouping, labels):
    """
    Returns the optimal objective value and the optimal solution for a knapsack instance with budgets for the groups.

    Parameter:
        - costs (ndarray): Cost array
        - w (ndarray): Weight vector
        - grouping (list): Indices of items grouped
        - labels (ndarray): Assigned budget for every pair of group and scenario

    Returns:
        - obj_cum (float) - Cumulative objective value
        - solutions (ndarray) - Solutions for the data
    """
    if costs.ndim != 1:
        items = range(len(costs[0]))
        fragments = range(len(grouping))
        obj_cum = 0
        solutions = np.empty(costs.shape)
        for j in range(len(costs)):
            m = Model("opt_knapsack_frag_nd")
            m.Params.OutputFlag = 0
            x = m.addVars(items, vtype=GRB.BINARY)
            m.setObjective(quicksum(costs[j][i]*x[i] for i in items), GRB.MAXIMIZE)
            m.addConstrs(quicksum(x[i]*w[i] for i in grouping[frag]) <= labels[j][frag] for frag in fragments)
            m.optimize()
            obj_cum += m.ObjVal
            for v in m.getVars():
                solutions[j][v.index] = v.X
    else:
        items = range(len(costs))
        fragments = range(len(grouping))
        obj_cum = 0
        solutions = np.empty(costs.shape)
        m = Model("opt_knapsack_frag_1d")
        m.Params.OutputFlag = 0
        x = m.addVars(items, vtype=GRB.BINARY)
        m.setObjective(quicksum(costs[i]*x[i] for i in items), GRB.MAXIMIZE)
        m.addConstrs(quicksum(x[i]*w[i] for i in grouping[frag]) <= labels[frag] for frag in fragments)
        m.optimize()
        obj_cum += m.ObjVal
        for v in m.getVars():
            solutions[v.index] = v.X
    return obj_cum, solutions


def test_approaches(df, no_scenarios, no_items, no_feats, np_seed, methods):
    """
    Creates an instance for knapsack and uses the following approaches for generating solutions: Opt, MICRO2, MICRO4,
    MIP2, MIP4, M2M2, M2M4, LH2, LH4. Returns objectives and runtime.

    Parameter:
        - df (DataFrame): Dataframe for saving the results
        - no_scenarios (int): Number of scenarios to generate
        - no_items (int): Number of items per scenario
        - no_feats (int): Number of sol. features
        - np_seed (int): Seed for numpy.random
        - methods (str): "all": execute all methods,
                         "heu": execute only heuristics

    Return:
        - df (DataFrame): Dataframe containing the results
    """
    # Make instance
    costs_test, costs_train, weights, budget, grouping, big_m, epsilon = get_ks_instance(no_scenarios, no_items,
                                                                                         no_feats, np_seed, methods)
    # Optimal approach (benchmark)
    st = time.time()
    obj_train_opt, sol_train_opt = solve_ks_opt(costs_train, weights, budget)
    opt_time = time.time() - st
    obj_test_opt, sol_test_opt = solve_ks_opt(costs_test, weights, budget)

    if methods == "all":
        # Global decision tree (2)
        st = time.time()
        obj_train_glob_2, gap_glob_2, tree_structure_glob_2 = solve_ks_global_2(costs_train, weights, budget,
                                                                                grouping, big_m, epsilon)
        glob_2_time = time.time() - st
        obj_test_glob_2 = test_ks_global(costs_test, weights, grouping, tree_structure_glob_2)

        # Global decision tree (4)
        st = time.time()
        obj_train_glob_4, gap_glob_4, tree_structure_glob_4, model = solve_ks_global_4(costs_train, weights, budget,
                                                                                       grouping, big_m, epsilon)
        glob_4_time = time.time() - st
        obj_test_glob_4 = test_ks_global(costs_test, weights, grouping, tree_structure_glob_4)

    # MG/MH 2023 (benchmark) (2)
    st = time.time()
    obj_train_m2m_2, gap_m2m_2, tree_structure_m2m_2 = solve_ks_m2m_2(costs_train, weights, budget, big_m, epsilon)
    m2m_2_time = time.time() - st
    obj_test_m2m_2 = test_on_m2m(costs_test, tree_structure_m2m_2)

    # MG/MH 2023 (benchmark) (4)
    st = time.time()
    obj_train_m2m_4, gap_m2m_4, tree_structure_m2m_4, assign = solve_ks_m2m_4(costs_train, weights, budget, big_m, epsilon)
    m2m_4_time = time.time() - st
    obj_test_m2m_4 = test_on_m2m(costs_test, tree_structure_m2m_4)

    # Learning heuristic (2)
    st = time.time()
    tree_structure_heuristic_2, gap_heu_2 = learning_heuristic(costs_train, weights, budget, grouping, sol_train_opt, 2)
    heu_2_time = time.time() - st
    obj_train_heu_2 = test_ks_global(costs_train, weights, grouping, tree_structure_heuristic_2)
    obj_test_heu_2 = test_ks_global(costs_test, weights, grouping, tree_structure_heuristic_2)

    # Learning heuristic (4)
    st = time.time()
    tree_structure_heuristic_4, gap_heu_4 = learning_heuristic(costs_train, weights, budget, grouping, sol_train_opt, 4)
    heu_4_time = time.time() - st
    obj_train_heu_4 = test_ks_global(costs_train, weights, grouping, tree_structure_heuristic_4)
    obj_test_heu_4 = test_ks_global(costs_test, weights, grouping, tree_structure_heuristic_4)

    # Heuristic MG/MH (2)
    tree_structure_heu_m2m_2 = get_meta_from_m2m(weights, budget, grouping, tree_structure_m2m_2)
    obj_train_heu_m2m_2 = test_ks_global(costs_train, weights, grouping, tree_structure_heu_m2m_2)
    obj_test_heu_m2m_2 = test_ks_global(costs_test, weights, grouping, tree_structure_heu_m2m_2)

    # Heuristic MG/MH (4)
    tree_structure_heu_m2m_4 = get_meta_from_m2m(weights, budget, grouping, tree_structure_m2m_4)
    obj_train_heu_m2m_4 = test_ks_global(costs_train, weights, grouping, tree_structure_heu_m2m_4)
    obj_test_heu_m2m_4 = test_ks_global(costs_test, weights, grouping, tree_structure_heu_m2m_4)

    # One meta solution for all scenarios
    st = time.time()
    obj_train_one_meta, one_meta_sol = solve_ks_one_meta(costs_train, weights, budget, grouping)
    one_meta_time = time.time() - st
    obj_test_one_meta = test_ks_one_meta(costs_test, weights, grouping, one_meta_sol)

    # One micro solution for all scenarios
    st = time.time()
    obj_train_one_micro, one_micro_sol = solve_ks_one_micro(costs_train, weights, budget)
    one_micro_time = time.time() - st
    obj_test_one_micro = test_ks_one_micro(costs_test, one_micro_sol)

    # save results
    if methods == "all":
        df.loc[len(df)] = [no_items, no_feats, no_scenarios, np_seed, opt_time, obj_train_opt, obj_test_opt,
                           glob_2_time, gap_glob_2, obj_train_glob_2, obj_test_glob_2,
                           glob_4_time, gap_glob_4, obj_train_glob_4, obj_test_glob_4,
                           m2m_2_time, gap_m2m_2, obj_train_m2m_2, obj_test_m2m_2,
                           m2m_4_time, gap_m2m_4, obj_train_m2m_4, obj_test_m2m_4,
                           heu_2_time, gap_heu_2, obj_train_heu_2, obj_test_heu_2,
                           heu_4_time, gap_heu_4, obj_train_heu_4, obj_test_heu_4,
                           obj_train_heu_m2m_2, obj_test_heu_m2m_2, obj_train_heu_m2m_4, obj_test_heu_m2m_4,
                           one_meta_time, obj_train_one_meta, obj_test_one_meta,
                           one_micro_time, obj_train_one_micro, obj_test_one_micro]

    else:
        df.loc[len(df)] = [no_items, no_feats, no_scenarios, np_seed, opt_time, obj_train_opt, obj_test_opt,
                           m2m_2_time, gap_m2m_2, obj_train_m2m_2, obj_test_m2m_2,
                           m2m_4_time, gap_m2m_4, obj_train_m2m_4, obj_test_m2m_4,
                           heu_2_time, gap_heu_2, obj_train_heu_2, obj_test_heu_2,
                           heu_4_time, gap_heu_4, obj_train_heu_4, obj_test_heu_4,
                           obj_train_heu_m2m_2, obj_test_heu_m2m_2, obj_train_heu_m2m_4, obj_test_heu_m2m_4,
                           one_meta_time, obj_train_one_meta, obj_test_one_meta,
                           one_micro_time, obj_train_one_micro, obj_test_one_micro]

    return df
