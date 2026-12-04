
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

# Step 1: Initialize parameters
NUM_CELLS = 4
POPULATION_PER_CELL = 8
ITERATIONS = 20
DIMENSIONS = 2
MUTATION_RATE = 0.1

LOWER_BOUND = -10
UPPER_BOUND = 10


# Step 2: Define objective function
def fitness(solution):
    return np.sum(solution ** 2)


# Step 3: Initialize cells
def initialize_cells():

    cells = []

    for i in range(NUM_CELLS):

        population = np.random.uniform(
            LOWER_BOUND,
            UPPER_BOUND,
            (POPULATION_PER_CELL, DIMENSIONS)
        )

        cells.append(population)

    return cells


# Step 4: Find neighboring cells
def get_neighbors(cell_index):

    left = (cell_index - 1) % NUM_CELLS
    right = (cell_index + 1) % NUM_CELLS

    return [left, cell_index, right]


# Step 5: Process one cell
def process_cell(cell_index, cells_snapshot):

    # Collect individuals from neighboring cells
    neighbor_indices = get_neighbors(cell_index)

    candidates = np.vstack([
        cells_snapshot[i] for i in neighbor_indices
    ])

    # Evaluate fitness
    scores = np.array([
        fitness(individual) for individual in candidates
    ])

    # Preserve the best individual
    best_index = np.argmin(scores)
    best_individual = candidates[best_index].copy()

    new_population = [best_individual]

    # Generate new individuals
    while len(new_population) < POPULATION_PER_CELL:

        # Select two parents
        parents = candidates[
            np.random.choice(len(candidates), 2, replace=False)
        ]

        parent1 = parents[0]
        parent2 = parents[1]

        # Perform crossover
        alpha = np.random.random()

        child = alpha * parent1 + (1 - alpha) * parent2

        # Perform mutation
        for j in range(DIMENSIONS):

            if np.random.random() < MUTATION_RATE:
                child[j] += np.random.normal(0, 1)

        # Apply boundaries
        child = np.clip(
            child, LOWER_BOUND, UPPER_BOUND
        )

        new_population.append(child)

    return np.array(new_population)


# Step 6: Initialize population
cells = initialize_cells()

convergence = []


# Step 7: Main Parallel Cellular Algorithm
for iteration in range(ITERATIONS):

    # Take a snapshot so all cells use the same generation
    cells_snapshot = [cell.copy() for cell in cells]

    # Process all cells concurrently
    with ThreadPoolExecutor(max_workers=NUM_CELLS) as executor:

        new_cells = list(
            executor.map(
                lambda i: process_cell(i, cells_snapshot),
                range(NUM_CELLS)
            )
        )

    # Synchronize and replace old cells
    cells = new_cells

    # Find global best solution
    all_individuals = np.vstack(cells)

    scores = np.array([
        fitness(individual) for individual in all_individuals
    ])

    best_index = np.argmin(scores)
    best_solution = all_individuals[best_index].copy()
    best_fitness = scores[best_index]

    convergence.append(best_fitness)

    print(
        f"Iteration {iteration + 1}: "
        f"Best Fitness = {best_fitness:.6f}"
    )


# Step 8: Display final result
print("\nBest Solution:", best_solution)
print("Best Fitness:", best_fitness)


# Step 9: Plot convergence graph
plt.plot(convergence, marker="o")
plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.title("Parallel Cellular Algorithm")
plt.grid(True)
plt.show()
