
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Initialize parameters
NUM_NESTS = 15
ITERATIONS = 20
PA = 0.25

DIMENSIONS = 2
LOWER_BOUND = -10
UPPER_BOUND = 10


# Step 2: Define objective function
def fitness(solution):
    return np.sum(solution ** 2)


# Step 3: Initialize nests
def initialize_nests():
    return np.random.uniform(
        LOWER_BOUND,
        UPPER_BOUND,
        (NUM_NESTS, DIMENSIONS)
    )


# Step 4: Generate new solution using Levy Flight
def levy_flight():
    step = np.random.standard_cauchy(DIMENSIONS)
    return step


# Step 5: Initialize population
nests = initialize_nests()

fitness_values = np.array([
    fitness(nest) for nest in nests
])

best_index = np.argmin(fitness_values)
best_nest = nests[best_index].copy()
best_fitness = fitness_values[best_index]

convergence = []


# Step 6: Main Cuckoo Search loop
for iteration in range(ITERATIONS):

    # Generate new solutions
    for i in range(NUM_NESTS):

        new_nest = nests[i] + levy_flight()

        new_nest = np.clip(
            new_nest, LOWER_BOUND, UPPER_BOUND
        )

        new_fitness = fitness(new_nest)

        # Select a random nest
        j = np.random.randint(NUM_NESTS)

        # Replace nest if new solution is better
        if new_fitness < fitness_values[j]:

            nests[j] = new_nest.copy()
            fitness_values[j] = new_fitness

    # Abandon some nests
    for i in range(NUM_NESTS):

        if np.random.random() < PA:

            nests[i] = np.random.uniform(
                LOWER_BOUND,
                UPPER_BOUND,
                DIMENSIONS
            )

            fitness_values[i] = fitness(nests[i])

    # Update best solution
    best_index = np.argmin(fitness_values)

    if fitness_values[best_index] < best_fitness:

        best_fitness = fitness_values[best_index]
        best_nest = nests[best_index].copy()

    convergence.append(best_fitness)

    print(
        f"Iteration {iteration + 1}: "
        f"Best Fitness = {best_fitness:.6f}"
    )


# Step 7: Display final result
print("\nBest Solution:", best_nest)
print("Best Fitness:", best_fitness)


# Step 8: Plot convergence graph
plt.plot(convergence, marker="o")
plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.title("Cuckoo Search Algorithm")
plt.grid(True)
plt.show()
