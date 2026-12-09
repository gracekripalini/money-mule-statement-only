"""
Local subgraph mini-batch sampler.

This is the actual code-form of the "Graph Construction" + "Bidirectional
BFS" modules from the Review-1 pipeline: given a batch of candidate
transaction edges, expand a bounded k-hop neighborhood (both forward and
backward -- money can be traced both toward the source victim and toward the
cash-out) around their endpoints, with a capped fan-out per node so a single
hub account (one cash-out receiving from hundreds of senders) can't blow up
the subgraph size. TAGAT / TAGCN then only ever run message passing over
this small local subgraph, never the full account graph -- this is what
makes both training and (more importantly) real deployment-time inference
tractable regardless of how many total accounts/transactions exist.
"""
import numpy as np


class GraphIndex:
    """CSR-style directed adjacency (out- and in-edges) over a fixed edge set,
    built once per dataset for O(1) neighbor lookup during sampling."""

    def __init__(self, src, dst, num_nodes):
        self.num_nodes = num_nodes
        self.n_edges = len(src)
        order_out = np.argsort(src, kind="stable")
        self.out_neighbors = dst[order_out]
        self.out_edge_ids = order_out
        self.out_offsets = np.searchsorted(src[order_out], np.arange(num_nodes + 1))

        order_in = np.argsort(dst, kind="stable")
        self.in_neighbors = src[order_in]
        self.in_edge_ids = order_in
        self.in_offsets = np.searchsorted(dst[order_in], np.arange(num_nodes + 1))

    def out_edges_of(self, node):
        s, e = self.out_offsets[node], self.out_offsets[node + 1]
        return self.out_neighbors[s:e], self.out_edge_ids[s:e]

    def in_edges_of(self, node):
        s, e = self.in_offsets[node], self.in_offsets[node + 1]
        return self.in_neighbors[s:e], self.in_edge_ids[s:e]


def sample_batch_subgraph(seed_src, seed_dst, graph_index, k_hops=3, fanout=12,
                           max_nodes=6000, rng=None):
    """Build ONE shared local subgraph for a whole minibatch of seed
    transaction edges (standard GraphSAGE-style minibatching: union the
    sampled neighborhoods of all seeds in the batch so one forward pass
    scores the whole batch).

    Returns:
      local_node_ids   : (M,) global account ids present in the subgraph, in
                          local order 0..M-1
      mp_src, mp_dst    : (E_local,) local-index src/dst arrays for message
                          passing edges (bidirectional-BFS-sampled)
      mp_edge_ids       : (E_local,) original global edge row indices (to
                          look up edge features / labels if needed)
      seed_src_local, seed_dst_local : (B,) local indices of the batch's
                          seed edges' endpoints, for the classifier head
    """
    if rng is None:
        rng = np.random.default_rng()

    seed_nodes = np.unique(np.concatenate([seed_src, seed_dst]))
    visited = {}
    for nid in seed_nodes:
        visited[int(nid)] = len(visited)
    frontier = seed_nodes
    mp_edges = []  # (u_global, v_global, edge_id)

    for hop in range(k_hops):
        if len(frontier) == 0 or len(visited) >= max_nodes:
            break
        next_frontier_set = set()
        for node in frontier:
            node = int(node)
            out_nb, out_eid = graph_index.out_edges_of(node)
            in_nb, in_eid = graph_index.in_edges_of(node)
            if len(out_nb) > fanout:
                pick = rng.choice(len(out_nb), size=fanout, replace=False)
                out_nb, out_eid = out_nb[pick], out_eid[pick]
            if len(in_nb) > fanout:
                pick = rng.choice(len(in_nb), size=fanout, replace=False)
                in_nb, in_eid = in_nb[pick], in_eid[pick]

            for nb, eid in zip(out_nb, out_eid):
                mp_edges.append((node, int(nb), int(eid)))
                if int(nb) not in visited:
                    next_frontier_set.add(int(nb))
            for nb, eid in zip(in_nb, in_eid):
                mp_edges.append((int(nb), node, int(eid)))
                if int(nb) not in visited:
                    next_frontier_set.add(int(nb))

        if len(visited) + len(next_frontier_set) > max_nodes:
            room = max(max_nodes - len(visited), 0)
            next_frontier_set = set(list(next_frontier_set)[:room])
        for nid in next_frontier_set:
            if nid not in visited:
                visited[nid] = len(visited)
        frontier = np.array(list(next_frontier_set), dtype=np.int64)

    # keep only message-passing edges whose endpoints both made it into the
    # (possibly capped) visited set
    mp_src_l, mp_dst_l, mp_eid = [], [], []
    for u, v, eid in mp_edges:
        if u in visited and v in visited:
            mp_src_l.append(visited[u])
            mp_dst_l.append(visited[v])
            mp_eid.append(eid)

    local_node_ids = np.empty(len(visited), dtype=np.int64)
    for gid, lid in visited.items():
        local_node_ids[lid] = gid

    seed_src_local = np.array([visited[int(s)] for s in seed_src], dtype=np.int64)
    seed_dst_local = np.array([visited[int(d)] for d in seed_dst], dtype=np.int64)

    return (local_node_ids,
            np.array(mp_src_l, dtype=np.int64), np.array(mp_dst_l, dtype=np.int64),
            np.array(mp_eid, dtype=np.int64),
            seed_src_local, seed_dst_local)
