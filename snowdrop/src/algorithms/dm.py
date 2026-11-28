# Permuting a sparse matrix involves reordering its rows and columns to reveal structural properties, 
# such as a Block Upper Triangular Form (BTF). This transformation isolates independent 
# subsystems, which drastically accelerates linear solvers.The easiest and most efficient way 
# to achieve this in Python is by combining the Dulmage–Mendelsohn decomposition with a 
# Strongly Connected Components (SCC) refinement, a pipeline natively exposed via the 
# scipy.sparse.csgraph.structural_rank utility or the workhorse functions in scipy.sparse.
# Python Implementation (Complete Matrix Permutation)
# The script below takes a sparse matrix, computes its structural row and column permutations, 
# and rearranges the matrix so that the structural blocks sit neatly along the diagonal.python


# MechanismMaximum Matching: The algorithm shifts rows so that every entry along 
# the main diagonal A_{i,i} is non-zero. This maps the linear equations directly to 
# their corresponding variables.Directed Graph Construction: By treating the zero-free diagonal 
# matrix as a directed graph adjacency matrix, a non-zero value at A_{i,j} indicates that equation 
# i depends on variable j.

# Strongly Connected Components (SCC): Subsystems that rely mutually on each other form strongly 
# connected cycles. SCC algorithms group these tightly bound variables and equations together.

# Topological Block Sort: Sorting the SCCs ensures that if block B depends on block A, 
# block A is solved first. Visually, this shifts all remaining off-diagonal elements into the 
# upper triangular half, leaving the lower half completely clean (0).

# Visualizing Sparse Structural TransformationsTo verify that your permutation was successful, 
# look at the structural sparsity pattern (spy plot) of the matrix before and after.

# Before (Left): Non-zero elements are scattered randomly across the coordinates. 
# A solver must process the entire matrix at once.

# After (Right): Non-zero elements cluster tightly into isolated squares along the diagonal. 
# The solver can compute the bottom-right block first, feed its outputs upward, 
# and solve the remaining independent blocks sequentially.

import numpy as np
import networkx as nx
import scipy.sparse as sp
from collections import deque, defaultdict
from scipy.sparse import csr_matrix, csgraph
from scipy.sparse.csgraph import maximum_bipartite_matching

class BipartiteGraph:
    # Maximum bipartite matching using the Hopcroft-Karp algorithm.
    # Partitioning vertices into matched and unmatched sets.
    # Basic Dulmage–Mendelsohn decomposition structure.
    def __init__(self, left_nodes, right_nodes, edges):
        self.left_nodes = left_nodes
        self.right_nodes = right_nodes
        self.graph = defaultdict(list)
        for u, v in edges:
            self.graph[u].append(v)
        self.pair_u = {}
        self.pair_v = {}
        self.dist = {}

    def bfs(self):
        queue = deque()
        for u in self.left_nodes:
            if self.pair_u.get(u, None) is None:
                self.dist[u] = 0
                queue.append(u)
            else:
                self.dist[u] = float('inf')
        self.dist[None] = float('inf')

        while queue:
            u = queue.popleft()
            if self.dist[u] < self.dist[None]:
                for v in self.graph[u]:
                    pu = self.pair_v.get(v, None)
                    if self.dist.get(pu, float('inf')) == float('inf'):
                        self.dist[pu] = self.dist[u] + 1
                        queue.append(pu)
        return self.dist[None] != float('inf')

    def dfs(self, u):
        if u is not None:
            for v in self.graph[u]:
                pu = self.pair_v.get(v, None)
                if self.dist.get(pu, float('inf')) == self.dist[u] + 1:
                    if self.dfs(pu):
                        self.pair_v[v] = u
                        self.pair_u[u] = v
                        return True
            self.dist[u] = float('inf')
            return False
        return True

    def hopcroft_karp(self):
        self.pair_u = {u: None for u in self.left_nodes}
        self.pair_v = {v: None for v in self.right_nodes}
        matching = 0
        while self.bfs():
            for u in self.left_nodes:
                if self.pair_u[u] is None:
                    if self.dfs(u):
                        matching += 1
        return matching

    def dulmage_mendelsohn_decomposition(self):
        # Compute maximum matching
        self.hopcroft_karp()

        # Partition nodes based on matching and alternating paths
        # Left unmatched nodes
        unmatched_left = [u for u in self.left_nodes if self.pair_u[u] is None]
        # Right unmatched nodes
        #unmatched_right = [v for v in self.right_nodes if self.pair_v[v] is None]

        # BFS from unmatched left nodes over alternating paths
        visited_left = set()
        visited_right = set()
        queue = deque(unmatched_left)
        while queue:
            u = queue.popleft()
            visited_left.add(u)
            for v in self.graph[u]:
                if v not in visited_right and self.pair_v[v] != u:
                    visited_right.add(v)
                    pu = self.pair_v.get(v, None)
                    if pu is not None and pu not in visited_left:
                        queue.append(pu)

        # Dulmage-Mendelsohn sets:
        # 1. Left nodes reachable from unmatched left nodes via alternating paths
        # 2. Right nodes reachable similarly
        # 3. Left nodes not reachable
        # 4. Right nodes not reachable

        dm_sets = {
            'left_reachable': visited_left,
            'right_reachable': visited_right,
            'left_non_reachable': set(self.left_nodes) - visited_left,
            'right_non_reachable': set(self.right_nodes) - visited_right
        }
        return dm_sets

def dulmage_mendelsohn_sparse(A):
    """
    Compute Dulmage–Mendelsohn decomposition for bipartite graph given by sparse matrix A.
    Parameters:
      - A: scipy.sparse matrix (m x n), rows = U, columns = V
    Returns:
      - dict with sets of indices partitioned as:
        'U_from_unmatched_U', 'V_from_unmatched_U',
        'U_from_unmatched_V', 'V_from_unmatched_V',
        'core_U', 'core_V',
        plus 'matching' dict row->col and unmatched sets.
    """
    m, n = A.shape
    rows, cols = A.nonzero()

    # Build bipartite graph with node sets U = [0..m-1], V = [m..m+n-1]
    G = nx.Graph()
    U = set(range(m))
    V = set(range(m, m + n))
    G.add_nodes_from(U, bipartite=0)
    G.add_nodes_from(V, bipartite=1)
    edges = [(r, c + m) for r, c in zip(rows, cols)]
    G.add_edges_from(edges)

    # Maximum matching
    matching = nx.algorithms.bipartite.matching.maximum_matching(G, top_nodes=U)

    # Extract row->col matching (shift columns back)
    row_to_col = {k: v - m for k, v in matching.items() if k in U and v in V}

    unmatched_U = set(u for u in U if u not in matching)
    unmatched_V = set(v for v in V if v not in matching)

    # Directed graph for alternating paths from unmatched U:
    # matching edges V->U, non-matching edges U->V
    D_from_U = nx.DiGraph()
    for u in U:
        for v in G[u]:
            if matching.get(u) == v:
                D_from_U.add_edge(v, u)
            else:
                D_from_U.add_edge(u, v)

    def reachable_from(starts, D):
        seen = set(starts)
        q = deque(starts)
        while q:
            x = q.popleft()
            for nb in D.successors(x):
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return seen

    reachable_from_unmatched_U = reachable_from(unmatched_U, D_from_U)
    U_from_unmatched_U = {n for n in reachable_from_unmatched_U if n in U}
    V_from_unmatched_U = {n - m for n in reachable_from_unmatched_U if n in V}

    # Directed graph for alternating paths from unmatched V:
    # matching edges U->V, non-matching edges V->U
    D_from_V = nx.DiGraph()
    for u in U:
        for v in G[u]:
            if matching.get(u) == v:
                D_from_V.add_edge(u, v)
            else:
                D_from_V.add_edge(v, u)

    reachable_from_unmatched_V = reachable_from(unmatched_V, D_from_V)
    U_from_unmatched_V = {n for n in reachable_from_unmatched_V if n in U}
    V_from_unmatched_V = {n - m for n in reachable_from_unmatched_V if n in V}

    core_U = U - (U_from_unmatched_U | U_from_unmatched_V)
    core_V = V - (V_from_unmatched_U | V_from_unmatched_V)
    core_V = {n - m for n in core_V}

    return {
        'U_from_unmatched_U': U_from_unmatched_U,
        'V_from_unmatched_U': V_from_unmatched_U,
        'U_from_unmatched_V': U_from_unmatched_V,
        'V_from_unmatched_V': V_from_unmatched_V,
        'core_U': core_U,
        'core_V': core_V,
        'matching': row_to_col,
        'unmatched_U': unmatched_U,
        'unmatched_V': {n - m for n in unmatched_V},
    }


def permute_sparse_matrix(matrix):
    """
    Permutes a sparse matrix into a Block Upper Triangular Form (BTF)
    using maximum matching and strongly connected components.
    """
    # Ensure matrix is in Compressed Sparse Row format
    A = csr_matrix(matrix)
    num_rows, num_cols = A.shape
   
    # Step 1: Compute Maximum Bipartite Matching to ensure a zero-free diagonal
    # row_perm maps new row positions to original row indices
    row_perm = csgraph.maximum_bipartite_matching(A, perm_type='row')
   
    # Check if a perfect matching exists (matrix must have full structural rank)
    if -1 in row_perm or num_rows != num_cols:
        # If asymmetric or rank-deficient, we fallback to structural_rank analysis
        # For this demonstration, we focus on invertible square blocks
        raise ValueError("Matrix must be square and have full structural rank for pure BTF.")
       
    # Apply row permutation to get a zero-free diagonal
    A_matched = A[row_perm, :]
   
    # Step 2: Find Strongly Connected Components (SCC) on the matched graph
    # Treating the zero-free diagonal matrix as an adjacency matrix
    n_components, labels = csgraph.connected_components(
        csgraph=A_matched, directed=True, connection='strong'
    )
   
    # Step 3: Sort components to achieve an upper triangular block layout
    # Group row/col indices by their SCC label ID
    component_order = np.argsort(labels)
   
    # Final permutation vectors
    # Combined row permutation: matching perm followed by component reordering
    final_row_perm = row_perm[component_order]
    final_col_perm = component_order
   
    # Step 4: Permute the original matrix
    A_permuted = A[final_row_perm, :][:, final_col_perm]
   
    return A_permuted, final_row_perm, final_col_perm

def dulmage_mendelsohn_coarse(matrix_or_adj):
    """
    Computes the coarse Dulmage-Mendelsohn decomposition.
    Assumes rows = U, columns = V of a bipartite graph.
    
    The decomposition can be split into two main structural resolutions:
    1. Coarse Decomposition
    Find a Maximum Matching: Use an algorithm like Hopcroft–Karp to find a maximum cardinality matching in the bipartite graph.
    Breadth-First Search (BFS) from Unmatched Nodes:
    Find all vertices reachable via alternating paths starting from unmatched column vertices. This forms the under-determined block.
    Find all vertices reachable via alternating paths starting from unmatched row vertices. This forms the over-determined block.
    Isolate the Remainder: Any remaining matched row and column vertices that were not reached form the well-determined (square) block.
    
    2. Fine Decomposition
    The square/well-determined block can be further refined:
    Direct the matched edges in one direction and unmatched edges in the opposite direction to build a directed graph.
    Run a Strongly Connected Components (SCC) algorithm (like Tarjan's or Kosaraju's).
    Each individual component forms an independent, irreducible square block.
    """
    graph = csr_matrix(matrix_or_adj)
    num_rows, num_cols = graph.shape
    
    # Step 1: Find maximum bipartite matching
    # row_to_col[i] = j means row i matches with column j. -1 means unmatched.
    row_to_col = maximum_bipartite_matching(graph, perm_type='column')
    
    # Track column to row matches
    col_to_row = np.full(num_cols, -1, dtype=int)
    for r, c in enumerate(row_to_col):
        if c != -1:
            col_to_row[c] = r

    # Step 2: BFS for Under-determined block (Start at unmatched columns)
    under_rows = set()
    under_cols = set(c for c in range(num_cols) if col_to_row[c] == -1)
    queue = list(under_cols)
    
    while queue:
        curr_col = queue.pop(0)
        # Find rows connected to this column
        for r in graph.getcol(curr_col).indices:
            if r not in under_rows:
                under_rows.add(r)
                # If this row is matched, its matched column joins the under-determined block
                matched_c = row_to_col[r]
                if matched_c != -1 and matched_c not in under_cols:
                    under_cols.add(matched_c)
                    queue.append(matched_c)

    # Step 3: BFS for Over-determined block (Start at unmatched rows)
    over_cols = set()
    over_rows = set(r for r in range(num_rows) if row_to_col[r] == -1)
    queue = list(over_rows)
    
    while queue:
        curr_row = queue.pop(0)
        # Find columns connected to this row
        for c in graph.getrow(curr_row).indices:
            if c not in over_cols:
                over_cols.add(c)
                # If this column is matched, its matched row joins the over-determined block
                matched_r = col_to_row[c]
                if matched_r != -1 and matched_r not in over_rows:
                    over_rows.add(matched_r)
                    queue.append(matched_r)

    # Step 4: Well-determined (Square) block is everything else
    square_rows = set(range(num_rows)) - under_rows - over_rows
    square_cols = set(range(num_cols)) - under_cols - over_cols

    return {
        "under-determined": {"rows": list(under_rows), "cols": list(under_cols)},
        "well-determined": {"rows": list(square_rows), "cols": list(square_cols)},
        "over-determined": {"rows": list(over_rows), "cols": list(over_cols)}
    }

if __name__ == "__main__":
    # This code builds a bipartite graph from given left and right nodes and edges.
    # It uses the Hopcroft-Karp algorithm to find the maximum matching.
    # Then it finds alternating paths starting from unmatched left nodes 
    # to partition the graph into Dulmage–Mendelsohn sets.
    # The output partitions the nodes into reachable and non-reachable sets 
    # from unmatched left nodes, which is the core of the Dulmage–Mendelsohn decomposition.
    left = ['u1', 'u2', 'u3', 'u4', 'u5']
    right = ['v1', 'v2', 'v3', 'v4', 'v5']
    edges = [('u1', 'v1'), ('u2', 'v1'), ('u2', 'v2'), ('u3', 'v3'), ('u4', 'v4'), ('u5', 'v1')]
    
    bg = BipartiteGraph(left, right, edges)
    dm_decomposition = bg.dulmage_mendelsohn_decomposition()
    
    print("Dulmage-Mendelsohn decomposition sets:")
    for k, v in dm_decomposition.items():
        print(f"{k}: {v}")
        
    # # Example sparse adjacency matrix (4x4)
    # data = [1, 1, 1, 1, 1]
    # row_ind = [0, 0, 1, 2, 3]
    # col_ind = [0, 1, 1, 1, 2]
    # A = sp.csr_matrix((data, (row_ind, col_ind)), shape=(4, 4))

    # parts = dulmage_mendelsohn_sparse(A)
    # for key, val in parts.items():
    #     if isinstance(val, set):
    #         print(f"{key}: {sorted(val)}")
    #     else:
    #         print(f"{key}: {val}")
            
    # Matrix decomposition
    # Construct a 5x5 sparse matrix with distinct structural blocks
    # Blocks are inter-dependent but can be isolated
    data = np.array([
        [1, 0, 0, 2, 0],
        [0, 3, 4, 0, 0],
        [0, 5, 6, 0, 0],
        [0, 0, 0, 7, 8],
        [0, 0, 0, 0, 9]
    ])
    
    A = csr_matrix(data)
    A_btf, r_perm, c_perm = permute_sparse_matrix(A)
    
    print("Original Row Order:", list(range(A.shape[0])))
    print("Permuted Row Order:", list(r_perm))
    print("Permuted Col Order:", list(c_perm))
    print("\nPermuted Matrix Matrix Structure:\n", A_btf.toarray())
    print()
    
    # --- Example System ---
    # 3 equations (rows), 4 variables (columns)
    # Eq 0: x0, x1
    # Eq 1: x1
    # Eq 2: x2, x3
    incidence_matrix = np.array([
        [1, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 1]
    ])
    
    blocks = dulmage_mendelsohn_coarse(incidence_matrix)
    for block_name, items in blocks.items():
        print(f"{block_name.capitalize()}: Rows {items['rows']}, Cols {items['cols']}")
    
    