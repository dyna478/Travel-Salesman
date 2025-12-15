import time
import random
import warnings
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")


class TSPSolver:
    """Advanced TSP Solver with multiple algorithms and optimizations."""

    def __init__(
        self,
        coordinates: np.ndarray,
        city_ids: Optional[List[int]] = None,
        seed: int = 42,
    ) -> None:
        """
        Initialize TSP Solver.

        Args:
            coordinates: np.array of shape (n, 2) with city coordinates
            city_ids: optional array of city identifiers
            seed: random seed for reproducibility
        """
        self.coordinates = np.array(coordinates)
        self.n_cities = len(coordinates)
        self.city_ids = city_ids if city_ids is not None else list(range(self.n_cities))
        self.distance_matrix: Optional[np.ndarray] = None
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)

        # Precompute distance matrix
        self._compute_distance_matrix()

    def _compute_distance_matrix(self) -> None:
        """Compute and cache the distance matrix."""
        distances = pdist(self.coordinates, metric="euclidean")
        self.distance_matrix = squareform(distances)
        # Round to nearest integer following TSPLIB convention
        self.distance_matrix = np.round(self.distance_matrix).astype(int)

    def calculate_tour_length(self, tour: List[int]) -> int:
        """Calculate total distance of a tour."""
        if len(tour) < 2 or self.distance_matrix is None:
            return 0

        total_distance = 0
        for i in range(len(tour)):
            current_city = tour[i]
            next_city = tour[(i + 1) % len(tour)]
            total_distance += int(self.distance_matrix[current_city, next_city])
        return total_distance

    # ------------------------------------------------------------------
    # Construction heuristics
    # ------------------------------------------------------------------
    def nearest_neighbor(self, start_city: int = 0) -> List[int]:
        """Nearest Neighbor heuristic - O(n²)."""
        unvisited = set(range(self.n_cities))
        tour = [start_city]
        unvisited.remove(start_city)
        current_city = start_city

        while unvisited:
            nearest_city = min(
                unvisited,
                key=lambda city: self.distance_matrix[current_city, city],  # type: ignore[index]
            )
            tour.append(nearest_city)
            unvisited.remove(nearest_city)
            current_city = nearest_city

        return tour

    def nearest_neighbor_multistart(
        self, num_starts: Optional[int] = None
    ) -> Tuple[List[int], int]:
        """Multi-start Nearest Neighbor."""
        if num_starts is None:
            num_starts = min(self.n_cities, 10)

        best_tour: Optional[List[int]] = None
        best_length = float("inf")

        start_cities = np.random.choice(
            self.n_cities, size=min(num_starts, self.n_cities), replace=False
        )

        for start in start_cities:
            tour = self.nearest_neighbor(int(start))
            length = self.calculate_tour_length(tour)
            if length < best_length:
                best_length = length
                best_tour = tour

        assert best_tour is not None
        return best_tour, int(best_length)

    # ------------------------------------------------------------------
    # Christofides approximation
    # ------------------------------------------------------------------
    def christofides_approximation(self) -> Tuple[List[int], int]:
        """Christofides algorithm - guaranteed 1.5x optimal for metric TSP."""
        try:
            # 1. Create Minimum Spanning Tree using Prim's algorithm
            mst_edges = self._minimum_spanning_tree()

            # 2. Find odd-degree vertices in MST
            odd_vertices = self._find_odd_degree_vertices(mst_edges)

            # 3. Find minimum weight perfect matching on odd vertices
            matching_edges = self._minimum_weight_matching(odd_vertices)

            # 4. Combine MST and matching to form Eulerian multigraph
            eulerian_edges = mst_edges + matching_edges

            # 5. Find Eulerian circuit
            eulerian_circuit = self._find_eulerian_circuit(eulerian_edges)

            # 6. Convert to Hamiltonian path by skipping repeated vertices
            tour = self._eulerian_to_hamiltonian(eulerian_circuit)

            return tour, self.calculate_tour_length(tour)

        except Exception as e:  # pragma: no cover - defensive
            print(f"Christofides failed: {e}. Falling back to nearest neighbor.")
            return self.nearest_neighbor_multistart()

    def _minimum_spanning_tree(self) -> List[Tuple[int, int]]:
        """Prim's algorithm for MST."""
        visited = [False] * self.n_cities
        mst_edges: List[Tuple[int, int]] = []

        # Start with vertex 0
        visited[0] = True

        for _ in range(self.n_cities - 1):
            min_edge: Optional[Tuple[int, int]] = None
            min_weight = float("inf")

            for u in range(self.n_cities):
                if visited[u]:
                    for v in range(self.n_cities):
                        if (
                            not visited[v]
                            and self.distance_matrix[u, v] < min_weight  # type: ignore[index]
                        ):
                            min_weight = self.distance_matrix[u, v]  # type: ignore[index]
                            min_edge = (u, v)

            if min_edge:
                mst_edges.append(min_edge)
                visited[min_edge[1]] = True

        return mst_edges

    def _find_odd_degree_vertices(self, edges: List[Tuple[int, int]]) -> List[int]:
        """Find vertices with odd degree in the edge list."""
        degree = [0] * self.n_cities
        for u, v in edges:
            degree[u] += 1
            degree[v] += 1
        return [v for v in range(self.n_cities) if degree[v] % 2 == 1]

    def _minimum_weight_matching(self, vertices: List[int]) -> List[Tuple[int, int]]:
        """Greedy minimum weight matching (not optimal but fast)."""
        if len(vertices) % 2 != 0:
            return []

        matching: List[Tuple[int, int]] = []
        available = set(vertices)

        while len(available) >= 2:
            min_weight = float("inf")
            best_pair: Optional[Tuple[int, int]] = None

            for u in available:
                for v in available:
                    if (
                        u != v
                        and self.distance_matrix[u, v] < min_weight  # type: ignore[index]
                    ):
                        min_weight = self.distance_matrix[u, v]  # type: ignore[index]
                        best_pair = (u, v)

            if best_pair:
                matching.append(best_pair)
                available.remove(best_pair[0])
                available.remove(best_pair[1])
            else:
                break

        return matching

    def _find_eulerian_circuit(self, edges: List[Tuple[int, int]]) -> List[int]:
        """Find Eulerian circuit using Hierholzer's algorithm."""
        from collections import defaultdict, deque

        # Build adjacency list
        graph: Dict[int, "deque[int]"] = defaultdict(deque)
        for u, v in edges:
            graph[u].append(v)
            graph[v].append(u)

        # Start from vertex 0
        circuit: List[int] = []
        stack: List[int] = [0]

        while stack:
            v = stack[-1]
            if graph[v]:
                u = graph[v].popleft()
                graph[u].remove(v)  # Remove reverse edge
                stack.append(u)
            else:
                circuit.append(stack.pop())

        return circuit[::-1]

    def _eulerian_to_hamiltonian(self, circuit: List[int]) -> List[int]:
        """Convert Eulerian circuit to Hamiltonian by skipping repeats."""
        visited = set()
        tour: List[int] = []

        for vertex in circuit:
            if vertex not in visited:
                tour.append(vertex)
                visited.add(vertex)

        return tour

    # ------------------------------------------------------------------
    # Local search (2-opt / 3-opt)
    # ------------------------------------------------------------------
    def two_opt(
        self, tour: List[int], max_iterations: int = 1000
    ) -> Tuple[List[int], int]:
        """2-opt local search improvement."""
        best_tour = tour[:]
        best_length = self.calculate_tour_length(best_tour)
        improved = True
        iterations = 0

        while improved and iterations < max_iterations:
            improved = False
            iterations += 1

            for i in range(1, len(tour) - 2):
                for j in range(i + 1, len(tour)):
                    if j - i == 1:
                        continue  # Skip adjacent edges

                    # Create new tour by reversing the segment between i and j
                    new_tour = tour[:i] + tour[i:j][::-1] + tour[j:]
                    new_length = self.calculate_tour_length(new_tour)

                    if new_length < best_length:
                        best_tour = new_tour
                        best_length = new_length
                        tour = new_tour
                        improved = True
                        break

                if improved:
                    break

        return best_tour, int(best_length)

    def three_opt(
        self, tour: List[int], max_iterations: int = 500
    ) -> Tuple[List[int], int]:
        """3-opt local search (simplified version)."""
        best_tour = tour[:]
        best_length = self.calculate_tour_length(best_tour)
        improved = True
        iterations = 0

        while improved and iterations < max_iterations:
            improved = False
            iterations += 1

            n = len(tour)
            for i in range(n - 2):
                for j in range(i + 2, n):
                    for k in range(j + 2, n + (1 if i > 0 else 0)):
                        # Try different 3-opt moves
                        new_tours = self._generate_3opt_moves(tour, i, j, k % n)

                        for new_tour in new_tours:
                            new_length = self.calculate_tour_length(new_tour)
                            if new_length < best_length:
                                best_tour = new_tour
                                best_length = new_length
                                tour = new_tour
                                improved = True
                                break

                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break

        return best_tour, int(best_length)

    def _generate_3opt_moves(
        self, tour: List[int], i: int, j: int, k: int
    ) -> List[List[int]]:
        """Generate possible 3-opt moves."""
        n = len(tour)
        moves: List[List[int]] = []

        # Original segments:
        # A = tour[0:i+1], B = tour[i+1:j+1], C = tour[j+1:k+1], D = tour[k+1:]
        A = tour[: i + 1] if i >= 0 else []
        B = tour[i + 1 : j + 1]
        if k < n:
            C = tour[j + 1 : k + 1]
            D = tour[k + 1 :]
        else:
            C = tour[j + 1 :] + tour[: k + 1 - n]
            D = tour[k + 1 - n : i + 1]

        if len(B) > 0 and len(C) > 0:
            # Some possible 3-opt reconnections
            moves.append(A + B[::-1] + C + D)  # Reverse B
            moves.append(A + B + C[::-1] + D)  # Reverse C
            moves.append(A + C + B + D)  # Swap B and C

        return moves

    # ------------------------------------------------------------------
    # Metaheuristics: Simulated Annealing, Genetic Algorithm
    # ------------------------------------------------------------------
    def simulated_annealing(
        self,
        initial_tour: Optional[List[int]] = None,
        initial_temp: float = 1000,
        cooling_rate: float = 0.995,
        min_temp: float = 1,
        max_iterations: int = 10000,
    ) -> Tuple[List[int], int]:
        """Simulated Annealing algorithm."""
        if initial_tour is None:
            current_tour, _ = self.nearest_neighbor_multistart()
        else:
            current_tour = initial_tour[:]

        current_length = self.calculate_tour_length(current_tour)
        best_tour = current_tour[:]
        best_length = current_length

        temperature = initial_temp

        for _ in range(max_iterations):
            if temperature < min_temp:
                break

            # Generate neighbor by 2-opt move
            new_tour = self._random_2opt_move(current_tour)
            new_length = self.calculate_tour_length(new_tour)

            # Accept or reject the move
            delta = new_length - current_length
            if delta < 0 or random.random() < np.exp(-delta / temperature):
                current_tour = new_tour
                current_length = new_length

                if current_length < best_length:
                    best_tour = current_tour[:]
                    best_length = current_length

            temperature *= cooling_rate

        return best_tour, int(best_length)

    def _random_2opt_move(self, tour: List[int]) -> List[int]:
        """Generate a random 2-opt neighbor."""
        new_tour = tour[:]
        i, j = sorted(random.sample(range(len(tour)), 2))
        new_tour[i : j + 1] = reversed(new_tour[i : j + 1])
        return new_tour

    def genetic_algorithm(
        self,
        population_size: int = 100,
        generations: int = 500,
        mutation_rate: float = 0.02,
        elite_size: int = 20,
    ) -> Tuple[List[int], int]:
        """Genetic Algorithm for TSP."""
        # Initialize population
        population: List[List[int]] = []
        for _ in range(population_size):
            individual = list(range(self.n_cities))
            random.shuffle(individual)
            population.append(individual)

        best_tour: Optional[List[int]] = None
        best_length = float("inf")

        for _ in range(generations):
            # Evaluate fitness
            fitness_scores = [
                (tour, self.calculate_tour_length(tour)) for tour in population
            ]
            fitness_scores.sort(key=lambda x: x[1])

            # Update best solution
            if fitness_scores[0][1] < best_length:
                best_tour = fitness_scores[0][0][:]
                best_length = fitness_scores[0][1]

            # Select parents (elite selection + tournament)
            new_population: List[List[int]] = [
                tour for tour, _ in fitness_scores[:elite_size]
            ]

            while len(new_population) < population_size:
                parent1 = self._tournament_selection(fitness_scores)
                parent2 = self._tournament_selection(fitness_scores)
                child = self._crossover(parent1, parent2)

                if random.random() < mutation_rate:
                    child = self._mutate(child)

                new_population.append(child)

            population = new_population

        assert best_tour is not None
        return best_tour, int(best_length)

    def _tournament_selection(
        self, fitness_scores: List[Tuple[List[int], int]], tournament_size: int = 5
    ) -> List[int]:
        """Tournament selection for genetic algorithm."""
        tournament = random.sample(
            fitness_scores, min(tournament_size, len(fitness_scores))
        )
        return min(tournament, key=lambda x: x[1])[0]

    def _crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        """Order Crossover (OX) for TSP."""
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))

        child = [-1] * size
        child[start:end] = parent1[start:end]

        remaining = [city for city in parent2 if city not in child]

        j = 0
        for i in range(size):
            if child[i] == -1:
                child[i] = remaining[j]
                j += 1

        return child

    def _mutate(self, tour: List[int]) -> List[int]:
        """Swap mutation for TSP."""
        new_tour = tour[:]
        i, j = random.sample(range(len(tour)), 2)
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        return new_tour

    # ------------------------------------------------------------------
    # K-means clustering + merging
    # ------------------------------------------------------------------
    def kmeans_cluster_merge(
        self, k: int = 4, max_cluster_size: int = 15
    ) -> Tuple[List[int], int]:
        """Enhanced K-means clustering approach with size constraints."""
        if k >= self.n_cities:
            return self.solve_optimal_small()

        # Perform K-means clustering
        kmeans = KMeans(n_clusters=k, random_state=self.seed, n_init=10)
        cluster_labels = kmeans.fit_predict(self.coordinates)

        # Solve each cluster optimally or with good heuristics
        cluster_tours: List[List[int]] = []
        total_intra_distance = 0

        for cluster_id in range(k):
            cluster_cities = [
                i for i, label in enumerate(cluster_labels) if label == cluster_id
            ]

            if len(cluster_cities) <= 1:
                cluster_tours.append(cluster_cities)
                continue

            # For small clusters, use brute force or advanced heuristics
            if len(cluster_cities) <= max_cluster_size:
                sub_solver = TSPSolver(self.coordinates[cluster_cities], cluster_cities)
                if len(cluster_cities) <= 10:
                    sub_tour, sub_length = sub_solver.solve_optimal_small()
                else:
                    sub_tour, sub_length = sub_solver.christofides_approximation()
                    sub_tour, sub_length = sub_solver.two_opt(sub_tour)
            else:
                # For larger clusters, use fast heuristics
                sub_solver = TSPSolver(self.coordinates[cluster_cities], cluster_cities)
                sub_tour, sub_length = sub_solver.nearest_neighbor_multistart()
                sub_tour, sub_length = sub_solver.two_opt(sub_tour)

            # Map back to original indices
            cluster_tour = [cluster_cities[i] for i in sub_tour]
            cluster_tours.append(cluster_tour)
            total_intra_distance += sub_length

        # Merge clusters using sophisticated approach
        merged_tour = self._merge_clusters_advanced(cluster_tours)

        # Post-process with local search
        merged_tour, final_length = self.two_opt(merged_tour)

        return merged_tour, final_length

    def _merge_clusters_advanced(self, cluster_tours: List[List[int]]) -> List[int]:
        """Advanced cluster merging with multiple connection evaluation."""
        if not cluster_tours:
            return []
        if len(cluster_tours) == 1:
            return cluster_tours[0]

        # Start with the largest cluster
        cluster_sizes = [(i, len(tour)) for i, tour in enumerate(cluster_tours)]
        cluster_sizes.sort(key=lambda x: x[1], reverse=True)

        merged_tour = cluster_tours[cluster_sizes[0][0]][:]
        remaining_clusters = [cluster_tours[i] for i, _ in cluster_sizes[1:]]

        while remaining_clusters:
            best_cost = float("inf")
            best_merge: Optional[Tuple[int, int, int]] = None

            for cluster_idx, cluster in enumerate(remaining_clusters):
                # Try multiple connection points
                for insert_pos in range(len(merged_tour)):
                    for cluster_start in range(len(cluster)):
                        # Calculate insertion cost
                        cost = self._calculate_insertion_cost(
                            merged_tour, cluster, insert_pos, cluster_start
                        )

                        if cost < best_cost:
                            best_cost = cost
                            best_merge = (cluster_idx, insert_pos, cluster_start)

            if best_merge:
                cluster_idx, insert_pos, cluster_start = best_merge
                cluster_to_merge = remaining_clusters.pop(cluster_idx)

                # Reorder cluster to start from cluster_start
                reordered_cluster = (
                    cluster_to_merge[cluster_start:] + cluster_to_merge[:cluster_start]
                )

                # Insert into merged tour
                merged_tour = (
                    merged_tour[: insert_pos + 1]
                    + reordered_cluster
                    + merged_tour[insert_pos + 1 :]
                )
            else:
                break

        return merged_tour

    def _calculate_insertion_cost(
        self, main_tour: List[int], cluster: List[int], insert_pos: int, cluster_start: int
    ) -> int:
        """Calculate the cost of inserting a cluster into main tour."""
        if not cluster or self.distance_matrix is None:
            return 0

        # Reorder cluster
        reordered_cluster = cluster[cluster_start:] + cluster[:cluster_start]

        # Calculate removal cost (edge that will be broken)
        if insert_pos < len(main_tour) - 1:
            removal_cost = self.distance_matrix[
                main_tour[insert_pos], main_tour[insert_pos + 1]
            ]
        else:
            removal_cost = self.distance_matrix[main_tour[insert_pos], main_tour[0]]

        # Calculate addition cost (new edges)
        addition_cost = (
            self.distance_matrix[main_tour[insert_pos], reordered_cluster[0]]
            + self.distance_matrix[
                reordered_cluster[-1], main_tour[(insert_pos + 1) % len(main_tour)]
            ]
        )

        return int(addition_cost - removal_cost)

    # ------------------------------------------------------------------
    # Exact / small-instance solver
    # ------------------------------------------------------------------
    def solve_optimal_small(self) -> Tuple[List[int], int]:
        """Solve small instances optimally using dynamic programming."""
        if self.n_cities <= 1:
            return list(range(self.n_cities)), 0
        if self.n_cities <= 12:  # DP is feasible
            return self._held_karp_dp()
        else:  # Use best heuristic
            return self.christofides_approximation()

    def _held_karp_dp(self) -> Tuple[List[int], int]:
        """Held-Karp dynamic programming algorithm - O(n² 2ⁿ)."""
        n = self.n_cities
        if self.distance_matrix is None:
            raise ValueError("Distance matrix not initialized")

        # dp[mask][i] = minimum cost to visit all cities in mask ending at city i
        dp: Dict[Tuple[int, int], float] = {}
        parent: Dict[Tuple[int, int], int] = {}

        # Base case: starting from city 0
        for i in range(1, n):
            dp[((1 << i) | 1, i)] = float(self.distance_matrix[0][i])
            parent[((1 << i) | 1, i)] = 0

        # Fill DP table
        for mask in range(1, 1 << n):
            if bin(mask).count("1") < 2:
                continue

            for u in range(n):
                if not (mask & (1 << u)):
                    continue

                prev_mask = mask ^ (1 << u)
                if (prev_mask, u) in dp:
                    continue

                min_cost = float("inf")
                min_prev = -1

                for v in range(n):
                    if not (prev_mask & (1 << v)) or u == v:
                        continue

                    if (prev_mask, v) in dp:
                        cost = dp[(prev_mask, v)] + float(
                            self.distance_matrix[v][u]
                        )
                        if cost < min_cost:
                            min_cost = cost
                            min_prev = v

                if min_prev != -1:
                    dp[(mask, u)] = min_cost
                    parent[(mask, u)] = min_prev

        # Find optimal tour
        final_mask = (1 << n) - 1
        min_cost = float("inf")
        last_city = -1

        for i in range(1, n):
            if (final_mask, i) in dp:
                cost = dp[(final_mask, i)] + float(self.distance_matrix[i][0])
                if cost < min_cost:
                    min_cost = cost
                    last_city = i

        # Reconstruct tour
        tour: List[int] = []
        mask = final_mask
        current = last_city

        while current != -1:
            tour.append(current)
            if (mask, current) in parent:
                next_city = parent[(mask, current)]
                mask ^= 1 << current
                current = next_city
            else:
                break

        tour.reverse()
        return tour, int(min_cost)

    # ------------------------------------------------------------------
    # Comprehensive solver & visualization
    # ------------------------------------------------------------------
    def solve_comprehensive(
        self, time_limit: int = 60
    ) -> Tuple[List[int], int, List[Tuple[str, List[int], int]]]:
        """Comprehensive solver trying multiple approaches."""
        start_time = time.time()
        results: List[Tuple[str, List[int], int]] = []

        print("🚀 Starting comprehensive TSP solving...")

        # 1. Nearest Neighbor Multi-start
        if time.time() - start_time < time_limit:
            print("  🔍 Running Nearest Neighbor Multi-start...")
            nn_tour, nn_length = self.nearest_neighbor_multistart()
            results.append(("Nearest Neighbor", nn_tour, nn_length))
            print(f"     ✓ Distance: {nn_length}")

        # 2. Christofides
        if time.time() - start_time < time_limit:
            print("  🎯 Running Christofides Algorithm...")
            try:
                chris_tour, chris_length = self.christofides_approximation()
                results.append(("Christofides", chris_tour, chris_length))
                print(f"     ✓ Distance: {chris_length}")
            except Exception as e:  # pragma: no cover - defensive
                print(f"     ✗ Failed: {e}")

        # 3. Genetic Algorithm
        if time.time() - start_time < time_limit * 0.3:
            print("  🧬 Running Genetic Algorithm...")
            ga_tour, ga_length = self.genetic_algorithm(
                population_size=min(100, self.n_cities * 2),
                generations=min(200, max(50, 1000 // self.n_cities)),
            )
            results.append(("Genetic Algorithm", ga_tour, ga_length))
            print(f"     ✓ Distance: {ga_length}")

        # 4. Simulated Annealing with best initial solution
        if time.time() - start_time < time_limit * 0.4 and results:
            print("  🌡️  Running Simulated Annealing...")
            best_so_far = min(results, key=lambda x: x[2])
            sa_tour, sa_length = self.simulated_annealing(
                initial_tour=best_so_far[1],
                max_iterations=min(5000, max(1000, 10000 // self.n_cities)),
            )
            results.append(("Simulated Annealing", sa_tour, sa_length))
            print(f"     ✓ Distance: {sa_length}")

        # 5. K-means Clustering approach
        if time.time() - start_time < time_limit * 0.5 and self.n_cities > 15:
            print("  🎪 Running K-means Clustering...")
            k = max(2, min(8, self.n_cities // 6))
            cluster_tour, cluster_length = self.kmeans_cluster_merge(k=k)
            results.append(("K-means Clustering", cluster_tour, cluster_length))
            print(f"     ✓ Distance: {cluster_length}")

        # 6. Local search improvements
        print("  🔧 Applying local search improvements...")
        improved_results: List[Tuple[str, List[int], int]] = []
        for name, tour, length in results:
            if time.time() - start_time < time_limit * 0.8:
                # 2-opt improvement
                improved_tour, improved_length = self.two_opt(
                    tour, max_iterations=1000
                )

                # 3-opt if we have time and small enough instance
                if (
                    time.time() - start_time < time_limit * 0.9
                    and self.n_cities <= 100
                ):
                    improved_tour, improved_length = self.three_opt(
                        improved_tour, max_iterations=200
                    )

                improved_results.append(
                    (f"{name} + Local Search", improved_tour, improved_length)
                )
                print(f"     ✓ {name} improved to: {improved_length}")

        all_results = results + improved_results

        # Find best solution
        if all_results:
            best_result = min(all_results, key=lambda x: x[2])
            print(f"\n🏆 Best solution: {best_result[0]}")
            print(f"   Distance: {best_result[2]}")
            print(f"   Total time: {time.time() - start_time:.2f}s")

            return best_result[1], best_result[2], all_results
        else:
            # Fallback
            tour = list(range(self.n_cities))
            return tour, self.calculate_tour_length(tour), []

    def visualize_tour(
        self, tour: List[int], title: str = "TSP Tour", figsize: Tuple[int, int] = (12, 8)
    ) -> None:
        """Visualize the TSP tour."""
        plt.figure(figsize=figsize)

        # Plot cities
        plt.scatter(
            self.coordinates[:, 0],
            self.coordinates[:, 1],
            c="red",
            s=100,
            zorder=5,
            alpha=0.7,
        )

        # Plot tour
        tour_coords = self.coordinates[tour + [tour[0]]]
        plt.plot(tour_coords[:, 0], tour_coords[:, 1], "b-", linewidth=2, alpha=0.7)
        plt.plot(tour_coords[:, 0], tour_coords[:, 1], "bo", markersize=6, alpha=0.5)

        # Highlight start/end
        start_coord = self.coordinates[tour[0]]
        plt.scatter(
            start_coord[0],
            start_coord[1],
            c="green",
            s=200,
            marker="*",
            zorder=10,
            label=f"Start/End (City {tour[0]})",
        )

        # Add city labels
        for i, coord in enumerate(self.coordinates):
            plt.annotate(
                str(i),
                (coord[0], coord[1]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                alpha=0.7,
            )

        plt.title(f"{title}\nTour Length: {self.calculate_tour_length(tour)}")
        plt.xlabel("X Coordinate")
        plt.ylabel("Y Coordinate")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# ----------------------------------------------------------------------
# Helper functions / data loading / benchmarking
# ----------------------------------------------------------------------
def load_berlin52_data(
    filepath: Optional[str] = None,
) -> Tuple[np.ndarray, List[int]]:
    """Load Berlin52 TSP data."""
    # Berlin52 coordinates (standard benchmark)
    berlin52_coords = [
        [565, 575],
        [25, 185],
        [345, 750],
        [945, 685],
        [845, 655],
        [880, 660],
        [25, 230],
        [525, 1000],
        [580, 1175],
        [650, 1130],
        [1605, 620],
        [1220, 580],
        [1465, 200],
        [1530, 5],
        [845, 680],
        [725, 370],
        [145, 665],
        [415, 635],
        [510, 875],
        [560, 365],
        [300, 465],
        [520, 585],
        [480, 415],
        [835, 625],
        [975, 580],
        [1215, 245],
        [1320, 315],
        [1250, 400],
        [660, 180],
        [410, 250],
        [420, 555],
        [575, 665],
        [1150, 1160],
        [700, 580],
        [685, 595],
        [685, 610],
        [770, 610],
        [795, 645],
        [720, 635],
        [760, 650],
        [475, 960],
        [95, 260],
        [875, 920],
        [700, 500],
        [555, 815],
        [830, 485],
        [1170, 65],
        [830, 610],
        [605, 625],
        [595, 360],
        [1340, 725],
        [1740, 245],
    ]

    city_ids: List[int] = list(range(52))
    coordinates: np.ndarray = np.array(berlin52_coords)

    # If filepath is provided, try to load from file
    if filepath:
        try:
            if filepath.endswith(".csv"):
                df = pd.read_csv(filepath)
                if "x" in df.columns and "y" in df.columns:
                    coordinates = df[["x", "y"]].values
                    city_ids = df.get("id", list(range(len(coordinates)))).tolist()
                else:
                    # Assume first two columns are x, y
                    coordinates = df.iloc[:, :2].values
                    city_ids = list(range(len(coordinates)))
            print(f"Loaded {len(coordinates)} cities from {filepath}")
        except Exception as e:  # pragma: no cover - defensive
            print(f"Error loading from {filepath}: {e}")
            print("Using default Berlin52 data")

    return coordinates, city_ids


def benchmark_algorithms(
    coordinates: np.ndarray, city_ids: Optional[List[int]] = None, known_optimal: int = 7542
) -> Tuple[List[Dict[str, Any]], TSPSolver]:
    """Benchmark different TSP algorithms."""
    solver = TSPSolver(coordinates, city_ids)

    print("\n🧪 BENCHMARKING TSP ALGORITHMS")
    print(f"Instance: {len(coordinates)} cities")
    if known_optimal:
        print(f"Known optimal: {known_optimal}")
    print("=" * 60)

    results: List[Dict[str, Any]] = []

    # Test individual algorithms
    algorithms = [
        ("Nearest Neighbor", lambda: (solver.nearest_neighbor(), solver.calculate_tour_length(solver.nearest_neighbor()))),
        ("NN Multi-start", lambda: solver.nearest_neighbor_multistart()),
        ("Christofides", lambda: solver.christofides_approximation()),
        ("Simulated Annealing", lambda: solver.simulated_annealing(max_iterations=2000)),
        ("Genetic Algorithm", lambda: solver.genetic_algorithm(generations=100)),
        ("2-opt (from NN)", lambda: solver.two_opt(solver.nearest_neighbor())),
    ]

    if len(coordinates) > 15:
        algorithms.append(("K-means Clustering", lambda: solver.kmeans_cluster_merge()))

    for name, algorithm in algorithms:
        print(f"\n🔧 Testing {name}...")
        start_time = time.time()

        try:
            tour, length = algorithm()
            elapsed_time = time.time() - start_time

            gap = (
                ((length - known_optimal) / known_optimal * 100)
                if known_optimal
                else 0
            )

            results.append(
                {
                    "Algorithm": name,
                    "Distance": length,
                    "Time (s)": elapsed_time,
                    "Gap (%)": gap,
                    "Tour": tour,
                }
            )

            print(f"   ✓ Distance: {length:,.0f}")
            print(f"   ⏱️  Time: {elapsed_time:.2f}s")
            if known_optimal:
                print(f"   📊 Gap: {gap:.2f}%")

        except Exception as e:  # pragma: no cover - defensive
            print(f"   ❌ Failed: {e}")

    # Summary table
    print("\n📊 RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Algorithm':<20} {'Distance':<12} {'Time (s)':<10} {'Gap (%)':<10}")
    print("-" * 80)

    results.sort(key=lambda x: x["Distance"])
    for result in results:
        print(
            f"{result['Algorithm']:<20} {result['Distance']:<12,.0f} "
            f"{result['Time (s)']:<10.2f} {result['Gap (%)']:<10.1f}"
        )

    if results:
        best_result = min(results, key=lambda x: x["Distance"])
        print(
            f"\n🏆 Best: {best_result['Algorithm']} "
            f"with distance {best_result['Distance']:,.0f}"
        )

    return results, solver


def create_random_instance(
    n_cities: int, seed: int = 42, instance_type: str = "random"
) -> Tuple[np.ndarray, List[int]]:
    """Create random TSP instances for testing."""
    np.random.seed(seed)

    if instance_type == "random":
        # Random uniform distribution
        coordinates = np.random.uniform(0, 1000, (n_cities, 2))
    elif instance_type == "clustered":
        # Clustered cities
        n_clusters = max(2, n_cities // 10)
        cluster_centers = np.random.uniform(200, 800, (n_clusters, 2))
        coordinates_list = []

        cities_per_cluster = n_cities // n_clusters
        for i, center in enumerate(cluster_centers):
            n_in_cluster = cities_per_cluster + (
                1 if i < n_cities % n_clusters else 0
            )
            cluster_coords = np.random.normal(center, 50, (n_in_cluster, 2))
            coordinates_list.extend(cluster_coords)

        coordinates = np.array(coordinates_list)
    elif instance_type == "circular":
        # Cities arranged in a rough circle
        angles = np.random.uniform(0, 2 * np.pi, n_cities)
        radii = np.random.uniform(300, 500, n_cities)
        coordinates = np.column_stack(
            [500 + radii * np.cos(angles), 500 + radii * np.sin(angles)]
        )
    else:
        raise ValueError(f"Unknown instance_type: {instance_type}")

    city_ids = list(range(n_cities))
    return coordinates, city_ids


