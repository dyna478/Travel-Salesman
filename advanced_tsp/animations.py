import os
import time
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from .solver import TSPSolver, load_berlin52_data


class TSPAnimator:
    """Create animations and videos of TSP solving algorithms."""

    def __init__(self, solver: TSPSolver, figsize: Tuple[int, int] = (14, 10)) -> None:
        self.solver = solver
        self.figsize = figsize

    def animate_algorithm_progression(
        self, algorithm_name: str, save_path: Optional[str] = None, fps: int = 2
    ) -> animation.FuncAnimation:
        """Animate the progression of different algorithms."""
        print(f"🎬 Creating animation for {algorithm_name}...")

        if algorithm_name == "simulated_annealing":
            return self._animate_simulated_annealing(save_path, fps)
        elif algorithm_name == "genetic_algorithm":
            return self._animate_genetic_algorithm(save_path, fps)
        elif algorithm_name == "local_search":
            return self._animate_local_search(save_path, fps)
        else:
            raise ValueError(f"Unknown algorithm_name: {algorithm_name}")

    # ------------------------------------------------------------------
    # Simulated annealing animation
    # ------------------------------------------------------------------
    def _animate_simulated_annealing(
        self, save_path: Optional[str] = None, fps: int = 2
    ) -> animation.FuncAnimation:
        """Animate simulated annealing progression."""
        frames: List[Dict[str, Any]] = []

        # Get initial tour
        current_tour = self.solver.nearest_neighbor()
        current_length = self.solver.calculate_tour_length(current_tour)
        best_tour = current_tour[:]
        best_length = current_length

        temperature = 1000.0
        cooling_rate = 0.98
        min_temp = 1.0
        max_iterations = 200

        frames.append(
            {
                "tour": current_tour[:],
                "length": current_length,
                "temperature": temperature,
                "iteration": 0,
                "title": (
                    "Simulated Annealing - Initial Solution\n"
                    f"Distance: {current_length:.0f}, Temp: {temperature:.1f}"
                ),
            }
        )

        for iteration in range(max_iterations):
            if temperature < min_temp:
                break

            # Generate neighbor
            new_tour = self._random_2opt_move(current_tour)
            new_length = self.solver.calculate_tour_length(new_tour)

            # Accept or reject
            delta = new_length - current_length
            if delta < 0 or np.random.random() < np.exp(-delta / temperature):
                current_tour = new_tour
                current_length = new_length

                if current_length < best_length:
                    best_tour = current_tour[:]
                    best_length = current_length

            temperature *= cooling_rate

            # Store frame every few iterations
            if iteration % 5 == 0:
                frames.append(
                    {
                        "tour": current_tour[:],
                        "length": current_length,
                        "temperature": temperature,
                        "iteration": iteration,
                        "title": (
                            f"Simulated Annealing - Iteration {iteration}\n"
                            f"Distance: {current_length:.0f}, Temp: {temperature:.1f}"
                        ),
                    }
                )

        # Final frame
        frames.append(
            {
                "tour": best_tour,
                "length": best_length,
                "temperature": temperature,
                "iteration": max_iterations,
                "title": (
                    "Simulated Annealing - Final Best Solution\n"
                    f"Distance: {best_length:.0f}"
                ),
            }
        )

        return self._create_animation(frames, save_path, fps)

    # ------------------------------------------------------------------
    # Genetic algorithm animation
    # ------------------------------------------------------------------
    def _animate_genetic_algorithm(
        self, save_path: Optional[str] = None, fps: int = 1
    ) -> animation.FuncAnimation:
        """Animate genetic algorithm evolution."""
        frames: List[Dict[str, Any]] = []
        population_size = 20
        generations = 50

        # Initialize population
        population: List[List[int]] = []
        for _ in range(population_size):
            individual = list(range(self.solver.n_cities))
            np.random.shuffle(individual)
            population.append(individual)

        best_tour: Optional[List[int]] = None
        best_length = float("inf")

        for generation in range(generations):
            # Evaluate fitness
            fitness_scores: List[Tuple[List[int], int]] = [
                (tour, self.solver.calculate_tour_length(tour)) for tour in population
            ]
            fitness_scores.sort(key=lambda x: x[1])

            # Update best
            if fitness_scores[0][1] < best_length:
                best_tour = fitness_scores[0][0][:]
                best_length = fitness_scores[0][1]

            # Store frame
            if generation % 2 == 0 and best_tour is not None:
                frames.append(
                    {
                        "tour": best_tour,
                        "length": best_length,
                        "population": [tour for tour, _ in fitness_scores[:5]],  # Top 5
                        "generation": generation,
                        "title": (
                            "Genetic Algorithm - Generation "
                            f"{generation}\nBest Distance: {best_length:.0f}"
                        ),
                    }
                )

            # Create new population (simplified)
            new_population: List[List[int]] = [
                tour for tour, _ in fitness_scores[: population_size // 4]
            ]  # Elite

            while len(new_population) < population_size:
                parent1 = self._tournament_selection(fitness_scores)
                parent2 = self._tournament_selection(fitness_scores)
                child = self._crossover(parent1, parent2)

                if np.random.random() < 0.02:
                    child = self._mutate(child)

                new_population.append(child)

            population = new_population

        if best_tour is None:
            raise RuntimeError("Genetic algorithm did not produce any tours")

        return self._create_animation(frames, save_path, fps, animation_type="genetic")

    # ------------------------------------------------------------------
    # Local search animation
    # ------------------------------------------------------------------
    def _animate_local_search(
        self, save_path: Optional[str] = None, fps: int = 3
    ) -> animation.FuncAnimation:
        """Animate 2-opt local search improvements."""
        frames: List[Dict[str, Any]] = []

        # Start with nearest neighbor
        current_tour = self.solver.nearest_neighbor()
        current_length = self.solver.calculate_tour_length(current_tour)

        frames.append(
            {
                "tour": current_tour[:],
                "length": current_length,
                "iteration": 0,
                "title": (
                    "2-opt Local Search - Initial (Nearest Neighbor)\n"
                    f"Distance: {current_length:.0f}"
                ),
            }
        )

        improved = True
        iteration = 0
        max_iterations = 100

        while improved and iteration < max_iterations:
            improved = False
            iteration += 1

            for i in range(1, len(current_tour) - 2):
                for j in range(i + 1, len(current_tour)):
                    if j - i == 1:
                        continue

                    # Try 2-opt move
                    new_tour = (
                        current_tour[:i]
                        + current_tour[i:j][::-1]
                        + current_tour[j:]
                    )
                    new_length = self.solver.calculate_tour_length(new_tour)

                    if new_length < current_length:
                        current_tour = new_tour
                        current_length = new_length
                        improved = True

                        # Store improvement frame
                        frames.append(
                            {
                                "tour": current_tour[:],
                                "length": current_length,
                                "iteration": iteration,
                                "title": (
                                    "2-opt Local Search - Iteration "
                                    f"{iteration}\nDistance: {current_length:.0f} "
                                    "(Improved!)"
                                ),
                            }
                        )
                        break

                if improved:
                    break

        # Final frame
        frames.append(
            {
                "tour": current_tour,
                "length": current_length,
                "iteration": iteration,
                "title": (
                    "2-opt Local Search - Final Solution\n"
                    f"Distance: {current_length:.0f}"
                ),
            }
        )

        return self._create_animation(frames, save_path, fps)

    # ------------------------------------------------------------------
    # Core animation helper
    # ------------------------------------------------------------------
    def _create_animation(
        self,
        frames: List[Dict[str, Any]],
        save_path: Optional[str],
        fps: int,
        animation_type: str = "standard",
    ) -> animation.FuncAnimation:
        """Create matplotlib animation from frames."""
        fig, ax = plt.subplots(figsize=self.figsize)

        def animate_frame(frame_idx: int) -> None:
            ax.clear()
            frame = frames[frame_idx]

            # Plot cities
            coords = self.solver.coordinates
            ax.scatter(
                coords[:, 0],
                coords[:, 1],
                c="red",
                s=100,
                zorder=5,
                alpha=0.7,
            )

            if animation_type == "genetic" and "population" in frame:
                # Show top solutions with different alphas
                colors = ["blue", "green", "orange", "purple", "brown"]
                for i, tour in enumerate(frame["population"]):
                    tour_coords = coords[tour + [tour[0]]]
                    alpha = 1.0 - (i * 0.15)  # Fade out lower ranked solutions
                    ax.plot(
                        tour_coords[:, 0],
                        tour_coords[:, 1],
                        color=colors[i % len(colors)],
                        alpha=alpha,
                        linewidth=max(0.5, 2 - i * 0.2),
                    )
            else:
                # Plot main tour
                tour = frame["tour"]
                tour_coords = coords[tour + [tour[0]]]
                ax.plot(
                    tour_coords[:, 0],
                    tour_coords[:, 1],
                    "b-",
                    linewidth=3,
                    alpha=0.8,
                )
                ax.plot(
                    tour_coords[:, 0],
                    tour_coords[:, 1],
                    "bo",
                    markersize=8,
                    alpha=0.6,
                )

                # Highlight start
                start_coord = coords[tour[0]]
                ax.scatter(
                    start_coord[0],
                    start_coord[1],
                    c="green",
                    s=200,
                    marker="*",
                    zorder=10,
                )

            ax.set_title(frame["title"], fontsize=14, pad=20)
            ax.set_xlabel("X Coordinate")
            ax.set_ylabel("Y Coordinate")
            ax.grid(True, alpha=0.3)

            # Add progress info
            info_text = f"Frame {frame_idx + 1}/{len(frames)}"
            if animation_type == "genetic":
                info_text += f"\nGeneration: {frame.get('generation', 0)}"
            elif "temperature" in frame:
                info_text += f"\nTemperature: {frame['temperature']:.1f}"

            ax.text(
                0.02,
                0.98,
                info_text,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
            )

        ani = animation.FuncAnimation(
            fig,
            animate_frame,
            frames=len(frames),
            interval=1000 // max(fps, 1),
            repeat=True,
            blit=False,
        )

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            print(f"💾 Saving animation to {save_path}...")
            ani.save(save_path, writer="pillow", fps=fps, dpi=100)
            print("✅ Animation saved!")

        plt.tight_layout()
        return ani

    # ------------------------------------------------------------------
    # Small GA helpers (for animation only)
    # ------------------------------------------------------------------
    def _random_2opt_move(self, tour: List[int]) -> List[int]:
        """Generate random 2-opt move."""
        new_tour = tour[:]
        i, j = sorted(np.random.choice(len(tour), 2, replace=False))
        new_tour[i : j + 1] = reversed(new_tour[i : j + 1])
        return new_tour

    def _tournament_selection(
        self, fitness_scores: List[Tuple[List[int], int]], tournament_size: int = 3
    ) -> List[int]:
        """Tournament selection."""
        indices = np.random.choice(len(fitness_scores), tournament_size, replace=False)
        best_idx = min(indices, key=lambda x: fitness_scores[x][1])
        return fitness_scores[best_idx][0]

    def _crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        """Order crossover."""
        size = len(parent1)
        start, end = sorted(np.random.choice(size, 2, replace=False))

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
        """Swap mutation."""
        new_tour = tour[:]
        i, j = np.random.choice(len(tour), 2, replace=False)
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        return new_tour


# ----------------------------------------------------------------------
# Comparison and demo helpers
# ----------------------------------------------------------------------
def create_comparison_visualization(
    results_dict: Dict[str, Dict[str, Any]], save_path: Optional[str] = None
) -> plt.Figure:
    """Create comprehensive comparison visualization."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    algorithms = list(results_dict.keys())
    distances = [results_dict[alg]["distance"] for alg in algorithms]
    times = [results_dict[alg]["time"] for alg in algorithms]

    # Distance comparison
    bars1 = ax1.bar(algorithms, distances, color="skyblue", alpha=0.7)
    ax1.set_title("Algorithm Performance - Distance", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Tour Distance")
    ax1.tick_params(axis="x", rotation=45)

    # Add value labels on bars
    for bar, dist in zip(bars1, distances):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{dist:.0f}",
            ha="center",
            va="bottom",
        )

    # Time comparison
    bars2 = ax2.bar(algorithms, times, color="lightcoral", alpha=0.7)
    ax2.set_title("Algorithm Performance - Time", fontsize=14, fontweight="bold")
    ax2.set_ylabel("Time (seconds)")
    ax2.tick_params(axis="x", rotation=45)

    for bar, time_val in zip(bars2, times):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{time_val:.1f}s",
            ha="center",
            va="bottom",
        )

    # Quality vs Time scatter
    ax3.scatter(times, distances, s=100, alpha=0.7, c="purple")
    for i, alg in enumerate(algorithms):
        ax3.annotate(
            alg,
            (times[i], distances[i]),
            xytext=(5, 5),
            textcoords="offset points",
        )
    ax3.set_xlabel("Time (seconds)")
    ax3.set_ylabel("Tour Distance")
    ax3.set_title("Quality vs Speed Trade-off", fontsize=14, fontweight="bold")
    ax3.grid(True, alpha=0.3)

    # Algorithm ranking
    ranking_data = sorted(zip(algorithms, distances), key=lambda x: x[1])
    ranked_algs, ranked_dists = zip(*ranking_data)

    bars4 = ax4.barh(ranked_algs, ranked_dists, color="lightgreen", alpha=0.7)
    ax4.set_title("Algorithm Ranking (by Distance)", fontsize=14, fontweight="bold")
    ax4.set_xlabel("Tour Distance")

    for bar, dist in zip(bars4, ranked_dists):
        width = bar.get_width()
        ax4.text(
            width,
            bar.get_y() + bar.get_height() / 2.0,
            f"{dist:.0f}",
            ha="left",
            va="center",
            fontweight="bold",
        )

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"📊 Comparison visualization saved to {save_path}")

    return fig


def create_demo_videos() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Generate all demo videos and visualizations."""
    print("🎬 Creating TSP Solver Demo Materials...")

    # Create output directories
    os.makedirs("results/videos", exist_ok=True)
    os.makedirs("results/visualizations", exist_ok=True)

    # Load Berlin52 data
    coords, ids = load_berlin52_data()
    solver = TSPSolver(coords, ids)
    animator = TSPAnimator(solver)

    # 1. Create algorithm progression animations
    print("\n1️⃣ Creating algorithm animations...")

    # Simulated Annealing animation
    animator.animate_algorithm_progression(
        "simulated_annealing",
        "results/videos/simulated_annealing_demo.gif",
        fps=3,
    )

    # Local search animation
    animator.animate_algorithm_progression(
        "local_search",
        "results/videos/local_search_demo.gif",
        fps=4,
    )

    # 2. Create performance comparison
    print("\n2️⃣ Running algorithms for comparison...")

    results: Dict[str, Dict[str, Any]] = {}

    # Test algorithms
    algorithms_to_test = [
        ("Nearest Neighbor", lambda: solver.nearest_neighbor_multistart()),
        ("Christofides", lambda: solver.christofides_approximation()),
        ("Simulated Annealing", lambda: solver.simulated_annealing(max_iterations=1000)),
        ("2-opt Local Search", lambda: solver.two_opt(solver.nearest_neighbor())),
    ]

    for name, algorithm in algorithms_to_test:
        print(f"   Testing {name}...")
        start_time = time.time()
        tour, distance = algorithm()
        end_time = time.time()

        results[name] = {
            "distance": distance,
            "time": end_time - start_time,
            "tour": tour,
        }

    # 3. Create comparison visualization
    print("\n3️⃣ Creating comparison charts...")
    create_comparison_visualization(
        results, "results/visualizations/algorithm_comparison.png"
    )

    # 4. Create solution visualization
    print("\n4️⃣ Creating solution visualizations...")

    # Best solution
    best_alg = min(results.items(), key=lambda x: x[1]["distance"])
    best_name, best_data = best_alg

    plt.figure(figsize=(14, 10))

    # Plot cities
    plt.scatter(
        coords[:, 0],
        coords[:, 1],
        c="red",
        s=100,
        zorder=5,
        alpha=0.7,
    )

    # Plot best tour
    tour = best_data["tour"]
    tour_coords = coords[tour + [tour[0]]]
    plt.plot(tour_coords[:, 0], tour_coords[:, 1], "b-", linewidth=3, alpha=0.8)
    plt.plot(tour_coords[:, 0], tour_coords[:, 1], "bo", markersize=8, alpha=0.6)

    # Highlight start
    start_coord = coords[tour[0]]
    plt.scatter(start_coord[0], start_coord[1], c="green", s=300, marker="*", zorder=10)

    # Add city numbers
    for i, coord in enumerate(coords):
        plt.annotate(
            str(i),
            coord,
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=8,
            alpha=0.7,
        )

    plt.title(
        f"Best TSP Solution - {best_name}\n"
        f"Distance: {best_data['distance']:.0f} | "
        f"Time: {best_data['time']:.2f}s | "
        f"Gap from Optimal (7542): "
        f"{(best_data['distance']-7542)/7542*100:.1f}%",
        fontsize=16,
        pad=20,
    )
    plt.xlabel("X Coordinate", fontsize=12)
    plt.ylabel("Y Coordinate", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "results/visualizations/best_solution.png", dpi=300, bbox_inches="tight"
    )
    plt.savefig("results/visualizations/best_solution.svg", bbox_inches="tight")

    # 5. Create algorithm evolution plot
    print("\n5️⃣ Creating evolution plot...")

    plt.figure(figsize=(12, 8))

    # Simulate evolution data (in real implementation, you'd capture this during solving)
    iterations = list(range(0, 101, 5))

    # Simulated data for different algorithms
    nn_evolution = [results["Nearest Neighbor"]["distance"]] * len(iterations)
    chris_evolution = [results["Christofides"]["distance"]] * len(iterations)

    # Simulated SA improvement
    sa_start = results["Nearest Neighbor"]["distance"]
    sa_end = results["Simulated Annealing"]["distance"]
    sa_evolution = [
        sa_start - (sa_start - sa_end) * (1 - np.exp(-i / 20)) for i in iterations
    ]

    # Simulated 2-opt improvement
    ls_start = results["Nearest Neighbor"]["distance"]
    ls_end = results["2-opt Local Search"]["distance"]
    ls_evolution = [ls_start if i < 10 else ls_end for i in iterations]

    plt.plot(iterations, nn_evolution, "r--", label="Nearest Neighbor", linewidth=2)
    plt.plot(iterations, chris_evolution, "g-", label="Christofides", linewidth=2)
    plt.plot(iterations, sa_evolution, "b-", label="Simulated Annealing", linewidth=2)
    plt.plot(iterations, ls_evolution, "orange", label="2-opt Local Search", linewidth=2)

    plt.axhline(
        y=7542, color="black", linestyle=":", linewidth=2, label="Known Optimal"
    )

    plt.xlabel("Iteration / Time Step")
    plt.ylabel("Tour Distance")
    plt.title("Algorithm Convergence Comparison", fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "results/visualizations/algorithm_evolution.png",
        dpi=300,
        bbox_inches="tight",
    )

    print("\n✅ All demo materials created successfully!")
    print("\n📁 Generated files:")
    print("   🎥 results/videos/simulated_annealing_demo.gif")
    print("   🎥 results/videos/local_search_demo.gif")
    print("   📊 results/visualizations/algorithm_comparison.png")
    print("   🎯 results/visualizations/best_solution.png")
    print("   📈 results/visualizations/algorithm_evolution.png")

    return results, best_data


