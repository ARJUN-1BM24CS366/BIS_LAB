
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Initialize parameters
NUM_PARTICLES = 30
DIMENSIONS = 2
ITERATIONS = 100

W = 0.7       # Inertia weight
C1 = 1.5      # Personal learning factor
C2 = 1.5      # Global learning factor

LOWER_BOUND = -10
UPPER_BOUND = 10


# Step 2: Define objective function
def fitness(position):
    return np.sum(position ** 2)


# Step 3: Initialize particles
positions = np.random.uniform(
    LOWER_BOUND, UPPER_BOUND,
    (NUM_PARTICLES, DIMENSIONS)
)

velocities = np.random.uniform(
    -1, 1, (NUM_PARTICLES, DIMENSIONS)
)


# Step 4: Initialize personal best
pbest_positions = positions.copy()

pbest_scores = np.array([
    fitness(p) for p in positions
])


# Step 5: Initialize global best
best_index = np.argmin(pbest_scores)

gbest_position = pbest_positions[best_index].copy()
gbest_score = pbest_scores[best_index]

convergence = []


# Step 6: Main PSO loop
for iteration in range(ITERATIONS):

    for i in range(NUM_PARTICLES):

        # Evaluate current particle
        current_score = fitness(positions[i])

        # Update personal best
        if current_score < pbest_scores[i]:

            pbest_scores[i] = current_score
            pbest_positions[i] = positions[i].copy()

        # Update global best
        if current_score < gbest_score:

            gbest_score = current_score
            gbest_position = positions[i].copy()

        # Generate random values
        r1 = np.random.random(DIMENSIONS)
        r2 = np.random.random(DIMENSIONS)

        # Update velocity
        velocities[i] = (
            W * velocities[i]
            + C1 * r1 * (pbest_positions[i] - positions[i])
            + C2 * r2 * (gbest_position - positions[i])
        )

        # Update position
        positions[i] = positions[i] + velocities[i]

        # Keep particle within search boundaries
        positions[i] = np.clip(
            positions[i], LOWER_BOUND, UPPER_BOUND
        )

    convergence.append(gbest_score)

    print(
        f"Iteration {iteration + 1}: "
        f"Best Fitness = {gbest_score:.6f}"
    )


# Step 7: Display final result
print("\nBest Position:", gbest_position)
print("Best Fitness:", gbest_score)


# Step 8: Plot convergence graph
plt.plot(convergence)
plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.title("Particle Swarm Optimization")
plt.grid(True)
plt.show()
