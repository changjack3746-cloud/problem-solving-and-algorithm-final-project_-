import heapq
from collections import deque


# ==============================================================================
# 1. 1D Repetition Code (Bit-Flip Code)
# ==============================================================================
def repetition_syndrome(error_vec):
    """Compute adjacent parity-check syndrome bits: s[i] = e[i] XOR e[i + 1]."""
    return [error_vec[i] ^ error_vec[i + 1] for i in range(len(error_vec) - 1)]


def decode_repetition_majority(syndrome):
    """
    Algorithm 1: Syndrome-based majority vote decoder.
    Reconstructs the two complementary error candidates consistent with `syndrome`
    (assuming e[0] = 0 vs. e[0] = 1) and returns the minimum-weight candidate.
    Time: O(d), Extra Space: O(d).
    """
    n = len(syndrome) + 1
    cand0 = [0] * n
    for i in range(n - 1):
        cand0[i + 1] = cand0[i] ^ syndrome[i]

    cand1 = [1 - bit for bit in cand0]
    return cand0 if sum(cand0) <= sum(cand1) else cand1


def decode_repetition_bruteforce(syndrome):
    """Exhaustive brute-force verifier over all 2^n error patterns for small d."""
    n = len(syndrome) + 1
    best_err = None
    best_weight = n + 1
    for mask in range(1 << n):
        cand = [(mask >> i) & 1 for i in range(n)]
        if repetition_syndrome(cand) == syndrome:
            w = sum(cand)
            if w < best_weight:
                best_weight = w
                best_err = cand
    return best_err


# ==============================================================================
# 2. 2D Planar Surface Code (Bit-Flip X-Errors & Z-Stabilizers)
# ==============================================================================
class PlanarSurfaceCode:
    """
    2D Planar Surface Code of code distance d:
    - Z-stabilizer check vertices: d rows x (d - 1) cols = d * (d - 1) vertices
    - Virtual boundary vertex: 1 vertex (ID = d * (d - 1))
    - Data qubits (edges): N = d^2 + (d - 1)^2 edges
    - Logical X operator: path crossing from left boundary to right boundary
    """

    def __init__(self, d):
        if d < 2:
            raise ValueError("Code distance d must be at least 2.")
        self.d = d
        self.num_checks = d * (d - 1)
        self.boundary_node = self.num_checks

        self.qubits = []  # List of (u, v) endpoints for each data qubit edge
        self.is_left_boundary = []  # True if edge touches the left rough boundary
        self.check_incident_qubits = [[] for _ in range(self.num_checks)]
        self.adj = [[] for _ in range(self.num_checks + 1)]

        def check_id(r, c):
            return r * (d - 1) + c

        def add_qubit(u, v, left_boundary=False, weight=1):
            q_idx = len(self.qubits)
            self.qubits.append((u, v))
            self.is_left_boundary.append(left_boundary)
            if u != self.boundary_node:
                self.check_incident_qubits[u].append(q_idx)
            if v != self.boundary_node:
                self.check_incident_qubits[v].append(q_idx)
            self.adj[u].append((v, weight, q_idx))
            self.adj[v].append((u, weight, q_idx))

        # Horizontal data qubits (left boundary, interior, right boundary)
        for r in range(d):
            add_qubit(self.boundary_node, check_id(r, 0), left_boundary=True)
            for c in range(d - 2):
                add_qubit(check_id(r, c), check_id(r, c + 1))
            add_qubit(check_id(r, d - 2), self.boundary_node)

        # Vertical data qubits
        for r in range(d - 1):
            for c in range(d - 1):
                add_qubit(check_id(r, c), check_id(r + 1, c))

        self.num_qubits = len(self.qubits)

    def get_syndrome(self, error_vec):
        """Compute Z-stabilizer parity syndrome for a given data qubit error vector."""
        syndrome = [0] * self.num_checks
        for u in range(self.num_checks):
            parity = 0
            for q_idx in self.check_incident_qubits[u]:
                parity ^= error_vec[q_idx]
            syndrome[u] = parity
        return syndrome

    def has_logical_error(self, residual_error):
        """
        Check whether a syndrome-free residual error (error XOR correction)
        implements a non-trivial logical X operator (odd crossings of left boundary).
        """
        left_flips = sum(
            residual_error[q]
            for q in range(self.num_qubits)
            if self.is_left_boundary[q]
        )
        return (left_flips % 2) == 1

    def shortest_path_dijkstra(self, start, target):
        """
        Min-heap Dijkstra's algorithm returning (distance, path_qubits)
        between `start` and `target` on the syndrome graph.
        """
        dist = {start: 0}
        parent = {}  # node -> (prev_node, qubit_idx)
        heap = [(0, start)]

        while heap:
            d_curr, u = heapq.heappop(heap)
            if u == target:
                break
            if d_curr > dist.get(u, float("inf")):
                continue
            for v, w, q_idx in self.adj[u]:
                nd = d_curr + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    parent[v] = (u, q_idx)
                    heapq.heappush(heap, (nd, v))

        path_qubits = []
        curr = target
        while curr != start:
            prev, q_idx = parent[curr]
            path_qubits.append(q_idx)
            curr = prev
        return dist[target], path_qubits

    def all_pairs_defect_distances(self, defects):
        """
        Compute shortest distances between all defect pairs and from each defect
        to the virtual boundary using BFS.
        """
        m = len(defects)
        defect_set = {node: idx for idx, node in enumerate(defects)}
        pair_dist = [[float("inf")] * m for _ in range(m)]
        boundary_dist = [float("inf")] * m

        for i, src in enumerate(defects):
            visited = {src: 0}
            queue = deque([src])
            while queue:
                u = queue.popleft()
                du = visited[u]
                if u == self.boundary_node:
                    if du < boundary_dist[i]:
                        boundary_dist[i] = du
                    continue  # Do not traverse through the virtual boundary
                if u in defect_set:
                    pair_dist[i][defect_set[u]] = du
                for v, _, _ in self.adj[u]:
                    if v not in visited:
                        visited[v] = du + 1
                        queue.append(v)

        return pair_dist, boundary_dist

    def decode_greedy_matching(self, syndrome):
        """
        Algorithm 2: Shortest-Path + Greedy Minimum-Weight Matching Decoder.
        Pairs defects (or connects a defect to the boundary) in non-decreasing order
        of shortest-path distance (breaking ties in favor of defect-pair matches)
        and flips qubits along the Dijkstra shortest path.
        Time: O(M^2 log M + M(V + E)), Extra Space: O(V + E + M^2).
        """
        defects = [u for u, s in enumerate(syndrome) if s == 1]
        correction = [0] * self.num_qubits
        if not defects:
            return correction

        pair_dist, boundary_dist = self.all_pairs_defect_distances(defects)
        m = len(defects)

        candidates = []
        for i in range(m):
            # Tie-breaking priority: 0 for pair match, 1 for boundary match
            candidates.append((boundary_dist[i], 1, i, -1))
            for j in range(i + 1, m):
                candidates.append((pair_dist[i][j], 0, i, j))
        candidates.sort()

        matched = [False] * m
        for _, _, i, j in candidates:
            if matched[i]:
                continue
            if j == -1:
                matched[i] = True
                _, path = self.shortest_path_dijkstra(defects[i], self.boundary_node)
                for q in path:
                    correction[q] ^= 1
            elif not matched[j]:
                matched[i] = True
                matched[j] = True
                _, path = self.shortest_path_dijkstra(defects[i], defects[j])
                for q in path:
                    correction[q] ^= 1

        return correction

    def decode_exact_mwpm(self, syndrome):
        """
        Algorithm 3: Bitmask-DP Exact Minimum-Weight Perfect Matching (MWPM) Decoder.
        Finds the globally optimal minimum-weight matching over all M defects and
        the virtual boundary using memoized bitmask dynamic programming (for M <= 18;
        falls back to greedy matching if M > 18).
        Time: O(M^2 * 2^M + M(V + E)), Extra Space: O(2^M + M^2).
        """
        defects = [u for u, s in enumerate(syndrome) if s == 1]
        m = len(defects)
        if m == 0:
            return [0] * self.num_qubits
        if m > 18:
            return self.decode_greedy_matching(syndrome)

        pair_dist, boundary_dist = self.all_pairs_defect_distances(defects)
        memo = {}
        choice = {}

        def dp(mask):
            if mask == 0:
                return 0
            if mask in memo:
                return memo[mask]

            # Fix the lowest-indexed unmatched defect i
            i = (mask & -mask).bit_length() - 1

            # Option 1: Match defect i to the boundary
            best_cost = boundary_dist[i] + dp(mask ^ (1 << i))
            best_pair = (i, -1)

            # Option 2: Match defect i with another unmatched defect j
            rem = mask ^ (1 << i)
            while rem:
                lsb = rem & -rem
                j = lsb.bit_length() - 1
                cost = pair_dist[i][j] + dp(mask ^ (1 << i) ^ (1 << j))
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
                rem ^= lsb

            memo[mask] = best_cost
            choice[mask] = best_pair
            return best_cost

        full_mask = (1 << m) - 1
        dp(full_mask)

        correction = [0] * self.num_qubits
        curr_mask = full_mask
        while curr_mask:
            i, j = choice[curr_mask]
            if j == -1:
                _, path = self.shortest_path_dijkstra(defects[i], self.boundary_node)
                curr_mask ^= 1 << i
            else:
                _, path = self.shortest_path_dijkstra(defects[i], defects[j])
                curr_mask ^= (1 << i) | (1 << j)
            for q in path:
                correction[q] ^= 1

        return correction

    def decode_bruteforce_table(self):
        """
        Exhaustive brute-force lookup table over all 2^N error patterns for small d.
        Maps each syndrome tuple to the minimum possible physical error weight.
        """
        min_weight_for_syn = {}
        for mask in range(1 << self.num_qubits):
            cand = [(mask >> i) & 1 for i in range(self.num_qubits)]
            w = sum(cand)
            syn = tuple(self.get_syndrome(cand))
            if syn not in min_weight_for_syn or w < min_weight_for_syn[syn]:
                min_weight_for_syn[syn] = w
        return min_weight_for_syn

    def decode_bruteforce(self, syndrome):
        """Return an exact minimum-weight error vector matching `syndrome` via brute force."""
        target_syn = list(syndrome)
        best_err = None
        best_weight = self.num_qubits + 1
        for mask in range(1 << self.num_qubits):
            cand = [(mask >> i) & 1 for i in range(self.num_qubits)]
            w = sum(cand)
            if w >= best_weight:
                continue
            if self.get_syndrome(cand) == target_syn:
                best_weight = w
                best_err = cand
        return best_err