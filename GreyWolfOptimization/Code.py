
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Initialize parameters
NUM_WOLVES = 15
ITERATIONS = 20
DIMENSIONS = 2

LOWER_BOUND = -10
UPPER_BOUND = 10


# Step 2: Define objective function
def fitness(position):
    return np.sum(position ** 2)


# Step 3: Initialize wolf population
wolves = np.random.uniform(
    LOWER_BOUND,
    UPPER_BOUND,
    (NUM_WOLVES, DIMENSIONS)
)


# Step 4: Initialize Alpha, Beta and Delta
alpha_position = np.zeros(DIMENSIONS)
beta_position = np.zeros(DIMENSIONS)
delta_position = np.zeros(DIMENSIONS)

alpha_score = float("inf")
beta_score = float("inf")
delta_score = float("inf")

convergence = []


# Step 5: Main GWO loop
for iteration in range(ITERATIONS):

    # Evaluate each wolf
    for i in range(NUM_WOLVES):

        wolves[i] = np.clip(
            wolves[i], LOWER_BOUND, UPPER_BOUND
        )

        score = fitness(wolves[i])

        # Update Alpha
        if score < alpha_score:

            delta_score = beta_score
            delta_position = beta_position.copy()

            beta_score = alpha_score
            beta_position = alpha_position.copy()

            alpha_score = score
            alpha_position = wolves[i].copy()

        # Update Beta
        elif score < beta_score:

            delta_score = beta_score
            delta_position = beta_position.copy()

            beta_score = score
            beta_position = wolves[i].copy()

        # Update Delta
        elif score < delta_score:

            delta_score = score
            delta_position = wolves[i].copy()


    # Step 6: Calculate control parameter
    a = 2 - (2 * iteration / ITERATIONS)

    # Step 7: Update wolf positions
    for i in range(NUM_WOLVES):

        for j in range(DIMENSIONS):

            r1, r2 = np.random.random(2)
            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D_alpha = abs(C1 * alpha_position[j] - wolves[i][j])
            X1 = alpha_position[j] - A1 * D_alpha

            r1, r2 = np.random.random(2)
            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            D_beta = abs(C2 * beta_position[j] - wolves[i][j])
            X2 = beta_position[j] - A2 * D_beta

            r1, r2 = np.random.random(2)
            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            D_delta = abs(C3 * delta_position[j] - wolves[i][j])
            X3 = delta_position[j] - A3 * D_delta

            # Final position update
            wolves[i][j] = (X1 + X2 + X3) / 3


    # Step 8: Store best fitness
    convergence.append(alpha_score)

    print(
        f"Iteration {iteration + 1}: "
        f"Best Fitness = {alpha_score:.6f}"
    )


# Step 9: Display final result
print("\nBest Position:", alpha_position)
print("Best Fitness:", alpha_score)


# Step 10: Plot convergence graph
plt.plot(convergence, marker="o")
plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.title("Grey Wolf Optimization")
plt.grid(True)
plt.show()
