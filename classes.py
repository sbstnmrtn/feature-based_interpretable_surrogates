import random


class GraphDouble:
    def __init__(self, graph, no_copies):
        """
        Provides functions for the global approach for shortest path.

        Parameter:
            - graph (DiGraph): Graph
            - no_copies (int): Maximal amount of sectors which can be used
        """
        self.graph = graph
        self.no_copies = no_copies
        self.list_e_in_same = [[] for _ in range(len(graph.nodes))]
        self.list_e_in_dif = [[] for _ in range(len(graph.nodes))]
        self.list_e_out_same = [[] for _ in range(len(graph.nodes))]
        self.list_e_out_dif = [[] for _ in range(len(graph.nodes))]
        self.e_out_not_last = [[] for _ in range(len(graph.nodes))]
        self.e_out_last = [[] for _ in range(len(graph.nodes))]
        self.e_in_not_first = [[] for _ in range(len(graph.nodes))]
        self.e_in_first = [[] for _ in range(len(graph.nodes))]
        self.e_same = []
        self.e_not_same = []
        self.f_pairs = []
        for v in graph.nodes:
            for e in graph.out_edges(v):
                if graph.nodes[v]["sector"] == graph.nodes[e[1]]["sector"]:
                    self.list_e_out_same[v].append(e)
                    self.e_out_not_last[v].append(e)
                    self.e_out_last[v].append(e)
                else:
                    self.list_e_out_dif[v].append(e)
                    self.e_out_not_last[v].append(e)
            for e in graph.in_edges(v):
                if graph.nodes[e[0]]["sector"] == graph.nodes[v]["sector"]:
                    self.list_e_in_same[v].append(e)
                    self.e_in_not_first[v].append(e)
                    self.e_in_first[v].append(e)
                else:
                    self.list_e_in_dif[v].append(e)
                    self.e_in_not_first[v].append(e)
        for e in graph.edges:
            if graph.nodes[e[0]]["sector"] != graph.nodes[e[1]]["sector"]:
                self.e_not_same.append(e)
                self.f_pairs.append((graph.nodes[e[0]]["sector"], graph.nodes[e[1]]["sector"]))
            else:
                self.e_same.append(e)
        self.f_pairs = list(set(self.f_pairs))

    def e_in(self, node, delta):
        """
        Returns the ingoing edges for a given node and layer.

        Parameter:
            - node (int): Node
            - delta (int): Layer

        Return:
            - ing_edge (list) - Ingoing edges
        """
        if delta == 0:
            ing_edges = self.e_in_first[node]
        else:
            ing_edges = self.e_in_not_first[node]
        return ing_edges

    def e_in_same(self, node):
        """
        Returns the ingoing edges which belong to the same layer for a given node.

        Parameter:
            - node (int): Node

        Return:
            - ing_edge (list) - Ingoing edges
        """
        return self.list_e_in_same[node]

    def e_in_dif(self, node, delta):
        """
        Returns the ingoing edges which does not belong to the same layer for a given node and layer.

        Parameter:
            - node (int): Node
            - delta (int): Layer

        Return:
            - ing_edge (list) - Ingoing edges
        """
        if delta == 0:
            return []
        else:
            return self.list_e_in_dif[node]

    def e_out_same(self, node):
        """
        Returns the outgoing edges which belong to the same layer for a given node.

        Parameter:
            - node (int): Node

        Return:
            - out_edge (list) - Outgoing edges
        """
        return self.list_e_out_same[node]

    def e_out_dif(self, node, delta, max_l=None, val_max_l=0):
        """
        Returns the outgoing edges which does not belong to the same layer for a given node and layer.

        Parameter:
            - node (int): Node
            - delta (int): Layer
            - max_l (bool): Set True if not all layers are used
            - val_max_l (int): Use id max_l is True to indicate last layer used

        Return:
            - (list) - Outgoing edges
        """
        if not max_l:
            if delta == self.no_copies-1:
                return []
            else:
                return self.list_e_out_dif[node]
        else:
            if delta == val_max_l:
                return []
            else:
                return self.list_e_out_dif[node]

    def e_out(self, node, delta, max_l=None, val_max_l=0):
        """
        Returns the outgoing edges for a given node and layer.

        Parameter:
            - node (int): Node
            - delta (int): Layer
            - max_l (bool): Set True if not all layers are used
            - val_max_l (int): Use id max_l is True to indicate last layer used

        Return:
            - out_edges (list) - Outgoing edges
        """
        if not max_l:
            if delta == self.no_copies-1:
                out_edges = self.e_out_last[node]
            else:
                out_edges = self.e_out_not_last[node]
        else:
            if delta == val_max_l:
                out_edges = self.e_out_last[node]
            else:
                out_edges = self.e_out_not_last[node]
        return out_edges

    def e_ex(self):
        """
        Return the edges from the graph, which start and end in different fragments.

        Return:
            - list_edges (list) - List of edges
        """
        list_edges = []
        for edge in self.graph.edges:
            if self.graph.nodes[edge[0]]["sector"] != self.graph.nodes[edge[1]]["sector"]:
                list_edges.append(edge)
        return list_edges

    def features(self, edge):
        """
        Returns to which fragment the nodes of the edge belong to.

        Parameter:
            - edge (tuple): Edge

        Return:
            - frag0 (int) - Fragment of node 0
            - frag1 (int) - Fragment of node 1
        """
        return (self.graph.nodes[edge[0]]["sector"], self.graph.nodes[edge[1]]["sector"])

    def e_between_sectors(self, sec1, sec2):
        """
        Returns all edged between the given sectors (directed!).

        Parameter:
            - sec1 (int): Start sector
            - sec2 (int): End sector

        Return:
            - list_edges (list): list of demanded edges
        """
        list_edges = []
        for e in self.e_not_same:
            if self.graph.nodes[e[0]]["sector"] == sec1:
                if self.graph.nodes[e[1]]["sector"] == sec2:
                    list_edges.append(e)
        return list_edges


class DTree:
    # TODO: make comments
    def __init__(self, depth, symmetry, name):
        self.depth = depth
        self.name = name
        self.eps = 0.0
        self.symmetry = symmetry
        self.feature1 = 0
        self.feature2 = 0
        self.feature3 = 0
        self.threshold1 = 0.0
        self.threshold2 = 0.0
        self.threshold3 = 0.0
        self.solution1 = []
        self.solution2 = []
        self.solution3 = []
        self.solution4 = []
        self.meta_sol1 = []
        self.meta_sol2 = []
        self.meta_sol3 = []
        self.meta_sol4 = []
        self.sc_meta_s1 = []
        self.sc_meta_s2 = []
        self.sc_meta_s3 = []
        self.sc_meta_s4 = []
        self.assignment_mip = []
        self.assignment_eval = []
        self.buy_dec_mip = []
        self.weights = []

    def add_budget(self, ind_sol, budget):
        if ind_sol == 1:
            self.meta_sol1.append(budget)
        if ind_sol == 2:
            self.meta_sol2.append(budget)
        if ind_sol == 3:
            self.meta_sol3.append(budget)
        if ind_sol == 4:
            self.meta_sol4.append(budget)

    def add_meta_path(self, ind_sol, meta_path):
        if ind_sol == 1:
            self.meta_sol1 = meta_path
        if ind_sol == 2:
            self.meta_sol2 = meta_path
        if ind_sol == 3:
            self.meta_sol3 = meta_path
        if ind_sol == 4:
            self.meta_sol4 = meta_path

    def scale_ms(self, global_budget):
        if self.depth == 1:
            meta_solutions = [self.meta_sol1, self.meta_sol2]
            scaled_meta_solutions = [self.sc_meta_s1, self.sc_meta_s2]
        elif self.depth == 2:
            meta_solutions = [self.meta_sol1, self.meta_sol2, self.meta_sol3, self.meta_sol4]
            scaled_meta_solutions = [self.sc_meta_s1, self.sc_meta_s2, self.sc_meta_s3, self.sc_meta_s4]
        else:
            raise NotImplementedError

        for ind, ms in enumerate(meta_solutions):
            if sum(ms) <= 0.01:
                for ind_entry, entry in enumerate(ms):
                    meta_solutions[ind][ind_entry] = random.random()
            for entry in ms:
                scaled_meta_solutions[ind].append(entry / sum(ms) * global_budget)

        print(scaled_meta_solutions)

    def fit_heu_sp(self):
        if self.depth == 1:
            meta_solutions = [self.meta_sol1, self.meta_sol2]
            meta_solutions2 = [self.meta_sol1, self.meta_sol2]
        elif self.depth == 2:
            meta_solutions = [self.meta_sol1, self.meta_sol2, self.meta_sol3, self.meta_sol4]
            meta_solutions2 = [self.meta_sol1, self.meta_sol2, self.meta_sol3, self.meta_sol4]
        else:
            raise NotImplementedError
        for ind, m_sol in enumerate(meta_solutions):
            meta_solutions2[ind] = list(enumerate(m_sol))
