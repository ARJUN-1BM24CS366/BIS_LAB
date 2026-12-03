import random

# Step 1: Initialize parameters
POPULATION_SIZE = 10
CHROMOSOME_LENGTH = 8
GENERATIONS = 50
MUTATION_RATE = 0.01


# Step 2: Generate a random chromosome
def create_chromosome():
    return [random.randint(0, 1) for _ in range(CHROMOSOME_LENGTH)]


# Step 3: Initialize population
def initialize_population():
    return [create_chromosome() for _ in range(POPULATION_SIZE)]


# Step 4: Calculate fitness
def fitness(chromosome):
    return sum(chromosome)


# Step 5: Select parent using tournament selection
def selection(population):
    candidates = random.sample(population, 3)
    return max(candidates, key=fitness)


# Step 6: Perform crossover
def crossover(parent1, parent2):
    point = random.randint(1, CHROMOSOME_LENGTH - 1)

    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]

    return child1, child2


# Step 7: Perform mutation
def mutation(chromosome):
    for i in range(CHROMOSOME_LENGTH):
        if random.random() < MUTATION_RATE:
            chromosome[i] = 1 - chromosome[i]

    return chromosome


# Step 8: Genetic Algorithm
def genetic_algorithm():

    population = initialize_population()

    for generation in range(GENERATIONS):

        new_population = []

        # Preserve the best chromosome
        best = max(population, key=fitness)
        new_population.append(best.copy())

        while len(new_population) < POPULATION_SIZE:

            # Select parents
            parent1 = selection(population)
            parent2 = selection(population)

            # Crossover
            child1, child2 = crossover(parent1, parent2)

            # Mutation
            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)

            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        population = new_population

        best = max(population, key=fitness)

        print(
            f"Generation {generation + 1}: "
            f"Best Fitness = {fitness(best)}, "
            f"Chromosome = {best}"
        )

    return max(population, key=fitness)


# Step 9: Execute algorithm
best_solution = genetic_algorithm()

print("\nFinal Best Solution:", best_solution)
print("Final Fitness:", fitness(best_solution))