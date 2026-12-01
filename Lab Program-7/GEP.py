import random

random.seed(42)

# Synonymous codons for alanine and sample scores
codons = {
    "GCT": 0.5,
    "GCC": 0.9,
    "GCA": 0.6,
    "GCG": 0.7
}

population_size = 10
generations = 20
length = 5

# Fitness function
def fitness(sequence):
    return sum(codons[c] for c in sequence) / length

# Initialize population
population = [
    random.choices(list(codons), k=length)
    for i in range(population_size)
]

initial = max(population, key=fitness)

print("Initial Sequence:", " ".join(initial))
print("Initial Fitness:", round(fitness(initial), 3))

# Evolutionary optimization
for g in range(generations):

    # Selection
    population.sort(key=fitness, reverse=True)
    new_population = population[:2]

    while len(new_population) < population_size:

        p1, p2 = random.sample(population[:5], 2)

        # Crossover
        point = random.randint(1, length-1)
        child = p1[:point] + p2[point:]

        # Mutation
        if random.random() < 0.3:
            pos = random.randrange(length)
            child[pos] = random.choice(list(codons))

        new_population.append(child)

    population = new_population
    best = max(population, key=fitness)

    if (g+1) % 5 == 0:
        print("Generation:", g+1,
              "Fitness:", round(fitness(best), 3))

print("Optimized Sequence:", " ".join(best))
print("Final Fitness:", round(fitness(best), 3))