## Advanced TSP Solver

An advanced Traveling Salesman Problem (TSP) playground that implements multiple algorithms (heuristics, metaheuristics, exact DP) plus rich visualizations and demo videos.

### Project Structure

- **`advanced_tsp/solver.py`**: core `TSPSolver` class and helpers:
  - Nearest Neighbor (single + multi-start)
  - Christofides approximation
  - 2‑opt and 3‑opt local search
  - Simulated Annealing
  - Genetic Algorithm
  - K‑means clustering + merging
  - Held‑Karp dynamic programming for small instances
  - `load_berlin52_data`, `benchmark_algorithms`, `create_random_instance`
- **`advanced_tsp/animations.py`**:
  - `TSPAnimator` to create GIF animations for Simulated Annealing, Genetic Algorithm, and local search
  - `create_comparison_visualization` for charts
  - `create_demo_videos` to generate GIFs and PNGs into `results/`
- **`scripts/berlin52_demo.py`**:
  - Runs the comprehensive solver on Berlin52 and random instances, prints stats, and shows plots
- **`scripts/create_demo_videos.py`**:
  - Generates GIFs and visualizations for the algorithms (saved under `results/`)

### Install

```bash
pip install -r requirements.txt
```

### Usage

- **Run the Berlin52 + random-instance demo:**

```bash
python -m scripts.berlin52_demo
```

- **Generate animations and comparison plots:**

```bash
python -m scripts.create_demo_videos
```

Generated artifacts will be saved under:

- `results/videos/*.gif`
- `results/visualizations/*.png` / `*.svg`

### Using the solver in your own code

```python
from advanced_tsp import TSPSolver, load_berlin52_data

coords, ids = load_berlin52_data()
solver = TSPSolver(coords, ids)

tour, length, _ = solver.solve_comprehensive(time_limit=30)
solver.visualize_tour(tour, "My TSP Tour")
```


