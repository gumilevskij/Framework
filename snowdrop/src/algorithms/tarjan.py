# This script implements Tarjan's algorithm with an explicit call stack. 
# It avoids recursion limits and can handle massive datasets directly. 

# Deadlock Detection: If any found SCC contains more than 1 node (or a single node with a self-loop), 
# you have a cyclic dependency, which implies a deadlock in lock-allocation graphs.
# Topological Sort with Cycles: Tarjan's algorithm naturally outputs SCCs in reverse topological order. 
# Reversing the result list gives you a clean topological sort of the components themselves.

# Key Concepts:
#  - Directed Graph: A graph where edges have a direction.
#  - Strongly Connected Component (SCC): A subgraph where every vertex is reachable from every other vertex.
#  - Depth-First Search (DFS): A graph traversal method used by Tarjan's algorithm.
#  - Low Link Values: A key concept in Tarjan's algorithm to identify SCC roots.

# How Tarjan's Algorithm Works:
#  - Perform a DFS traversal of the graph.
#  - Assign each node an index representing the order in which it was visited.
#  - Maintain a stack of nodes that are part of the current DFS path.
#  - Compute a "low link" value for each node, which is the smallest index reachable from that node, including itself.
#  - When a node's index equals its low link value, it is the root of an SCC.
#  - Pop nodes from the stack until the root node is reached, forming one SCC.

def tarjan_scc(graph):
    """
    graph: dict where keys are nodes and values are lists of neighbors
    returns: list of strongly connected components (each component is a list of nodes)
    """
    index = 0
    stack = []
    indices = {}
    lowlink = {}
    on_stack = set()
    sccs = []

    def strongconnect(node):
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in graph.get(node, []):
            if neighbor not in indices:
                # Neighbor not visited, recurse
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                # Neighbor is in stack, update lowlink
                lowlink[node] = min(lowlink[node], indices[neighbor])

        # If node is root of SCC
        if lowlink[node] == indices[node]:
            scc = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == node:
                    break
            sccs.append(scc)

    for node in graph:
        if node not in indices:
            strongconnect(node)

    return sccs

def find_sccs_iterative(graph):
    """
    Finds Strongly Connected Components (SCCs) iteratively to completely avoid Python's recursion limit.
    """
    current_id = 0
    ids = {}
    lowlinks = {}
    on_stack = {}
    stack = []
    result = []

    # Main loop over all nodes to handle disconnected graph regions
    for start_node in graph:
        if start_node in ids:
            continue

        # Explicit call stack to mimic recursive DFS
        # Format: [node, neighbor_iterator_index]
        call_stack = [[start_node, 0]]

        while call_stack:
            curr_node, index = call_stack[-1]
            neighbors = graph.get(curr_node, [])

            # First time visiting this node
            if index == 0:
                ids[curr_node] = current_id
                lowlinks[curr_node] = current_id
                current_id += 1
                stack.append(curr_node)
                on_stack[curr_node] = True

            # Process the next neighbor
            if index < len(neighbors):
                neighbor = neighbors[index]
                # Increment the index for when we return to this node
                call_stack[-1][1] += 1

                if neighbor not in ids:
                    # Neighbor unvisited: push to call stack (simulate recursion)
                    call_stack.append([neighbor, 0])
                elif on_stack.get(neighbor, False):
                    # Neighbor on stack: update lowlink immediately
                    lowlinks[curr_node] = min(lowlinks[curr_node], ids[neighbor])
            
            else:
                # All neighbors processed; pop from call stack
                call_stack.pop()

                # If we have a parent frame, update the parent's lowlink (post-order callback)
                if call_stack:
                    parent_node = call_stack[-1][0]
                    lowlinks[parent_node] = min(lowlinks[parent_node], lowlinks[curr_node])

                # If this node is the root of an SCC, extract it
                if ids[curr_node] == lowlinks[curr_node]:
                    scc = []
                    while True:
                        top_node = stack.pop()
                        on_stack[top_node] = False
                        scc.append(top_node)
                        if top_node == curr_node:
                            break
                    result.append(scc)

    return result


# --- Verification Example ---
if __name__ == "__main__":
    graph = {
    'A': ['B'], 'B': ['C', 'E', 'F'],'E': ['A', 'F'],
    'C': ['D', 'G'], 'D': ['C', 'H'],'H': ['D', 'G'],
    'F': ['G'], 'G': ['F']
    }
    
    sccs = tarjan_scc(graph)
    print("Strongly connected components:", sccs)

    # Directed graph with cycles
    # 0 -> 1 -> 2 -> 0 (cycle)
    # 2 -> 3
    # 3 -> 4 -> 3 (cycle)
    sample_graph = {0:[1],1:[2],2:[0,3],3:[4],4:[3]}
    
    print("SCCs:", find_sccs_iterative(sample_graph))
