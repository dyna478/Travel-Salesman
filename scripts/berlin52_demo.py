from advanced_tsp.solver import TSPSolver, load_berlin52_data, create_random_instance, benchmark_algorithms


def main() -> None:
    print("🌟 Advanced TSP Solver")
    print("=" * 50)

    # Test with Berlin52
    print("\n1️⃣ Testing with Berlin52 benchmark:")
    coords_berlin, ids_berlin = load_berlin52_data()
    solver_berlin = TSPSolver(coords_berlin, ids_berlin)

    # Quick test
    best_tour, best_distance, _ = solver_berlin.solve_comprehensive(time_limit=30)
    print(f"\nBest solution found: {best_distance}")
    print("Known optimal for Berlin52: 7542")
    print(f"Gap: {(best_distance - 7542) / 7542 * 100:.2f}%")

    # Visualize best solution
    solver_berlin.visualize_tour(best_tour, "Best TSP Solution - Berlin52")

    # Test with smaller random instance
    print("\n2️⃣ Testing with random 20-city instance:")
    coords_random, ids_random = create_random_instance(20, instance_type="clustered")
    results_random, solver_random = benchmark_algorithms(coords_random, ids_random)

    # Visualize random instance (best algorithm)
    best_random = min(results_random, key=lambda x: x["Distance"])
    solver_random.visualize_tour(
        best_random["Tour"], "Random 20-City Instance"
    )

    print("\n3️⃣ Algorithm comparison on different instance sizes:")
    sizes = [10, 20, 30, 50]
    comparison_results = []

    for size in sizes:
        print(f"\nTesting {size} cities...")
        coords, ids = create_random_instance(size, instance_type="random")
        solver = TSPSolver(coords, ids)

        # Test key algorithms
        nn_tour, nn_dist = solver.nearest_neighbor_multistart()
        chris_tour, chris_dist = solver.christofides_approximation()
        sa_tour, sa_dist = solver.simulated_annealing(
            initial_tour=nn_tour, max_iterations=1000
        )

        comparison_results.append(
            {
                "Size": size,
                "Nearest Neighbor": nn_dist,
                "Christofides": chris_dist,
                "Simulated Annealing": sa_dist,
            }
        )

    # Print comparison table
    print("\n📈 PERFORMANCE COMPARISON")
    print("=" * 70)
    print(f"{'Size':<6} {'NN Multi':<12} {'Christofides':<15} {'Sim. Annealing':<15}")
    print("-" * 70)
    for result in comparison_results:
        print(
            f"{result['Size']:<6} {result['Nearest Neighbor']:<12.0f} "
            f"{result['Christofides']:<15.0f} {result['Simulated Annealing']:<15.0f}"
        )

    print("\n✨ Testing complete! This solver implements:")
    print("   • Multiple construction heuristics (NN, Christofides)")
    print("   • Advanced metaheuristics (GA, SA)")
    print("   • Local search methods (2-opt, 3-opt)")
    print("   • Clustering-based decomposition")
    print("   • Optimal solver for small instances (Held-Karp DP)")
    print("   • Comprehensive benchmarking and visualization")


if __name__ == "__main__":
    main()


