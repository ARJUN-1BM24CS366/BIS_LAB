
import numpy as np
import random
import matplotlib.pyplot as plt

# Step 1: Initialize parameters
NUM_ANTS = 10
ITERATIONS = 20
ALPHA = 1.0
BETA = 2.0
EVAPORATION = 0.5
Q = 100

# Step 2: Define distance matrix
distance = np.array([
    [0,  2,  5,  7,  9],
    [2,  0,  3,  6,  8],
    [5,  3,  0,  2,  5],
    [7,  6,  2,  0,  3],
    [9,  8,  5,  3,  0]
])

NUM_CITIES = len(distance)

# Step 3: Initialize pheromone levels
pheromone = np.ones((NUM_CITIES, NUM_CITIES))

# Heuristic information
visibility = np.zeros_like(distance, dtype=float)

for i in range(NUM_CITIES):
    for j in range(NUM_CITIES):
        if distance[i][j] > 0:
            visibility[i][j] = 1 / distance[i][j]


# Step 4: Construct a path for each ant
def create_path():

    path = [0]  # Start from city A
    visited = {0}

    while path[-1] != NUM_CITIES - 1:

        current = path[-1]
        probabilities = []

        # Calculate transition probabilities
        for city in range(NUM_CITIES):

            if city not in visited:

                value = (
                    pheromone[current][city] ** ALPHA
                    * visibility[current][city] ** BETA
                )

                probabilities.append((city, value))

        total = sum(value for city, value in probabilities)

        probabilities = [
            (city, value / total)
            for city, value in probabilities
        ]

        # Select next city
        cities = [city for city, value in probabilities]
        chances = [value for city, value in probabilities]

        next_city = random.choices(cities, weights=chances)[0]

        path.append(next_city)
        visited.add(next_city)

    return path


# Step 5: Calculate total path distance
def calculate_distance(path):

    total = 0

    for i in range(len(path) - 1):
        total += distance[path[i]][path[i + 1]]

    return total


# Step 6: Main ACO algorithm
best_path = None
best_distance = float("inf")
convergence = []

for iteration in range(ITERATIONS):

    all_paths = []

    # Each ant constructs a path
    for ant in range(NUM_ANTS):

        path = create_path()
        path_distance = calculate_distance(path)

        all_paths.append((path, path_distance))

        # Update global best
        if path_distance < best_distance:
            best_distance = path_distance
            best_path = path.copy()

    # Step 7: Evaporate pheromones
    pheromone *= (1 - EVAPORATION)

    # Step 8: Deposit new pheromones
    for path, path_distance in all_paths:

        deposit = Q / path_distance

        for i in range(len(path) - 1):

            city1 = path[i]
            city2 = path[i + 1]

            pheromone[city1][city2] += deposit
            pheromone[city2][city1] += deposit

    convergence.append(best_distance)

    print(
        f"Iteration {iteration + 1}: "
        f"Best Distance = {best_distance}"
    )


# Step 9: Display final result
city_names = ["A", "B", "C", "D", "E"]

best_route = [city_names[city] for city in best_path]

print("\nBest Route:", " -> ".join(best_route))
print("Shortest Distance:", best_distance)


# Step 10: Plot convergence graph
plt.plot(convergence, marker="o")
plt.xlabel("Iterations")
plt.ylabel("Best Distance")
plt.title("Ant Colony Optimization")
plt.grid(True)
plt.show()
