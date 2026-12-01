import numpy as np

np.random.seed(42)

distance = np.array([
    [0, 10, 15, 20, 25],
    [10, 0, 35, 25, 17],
    [15, 35, 0, 30, 28],
    [20, 25, 30, 0, 12],
    [25, 17, 28, 12, 0]
])

n = len(distance)
pheromone = np.ones((n, n))

ants = 10
iterations = 50
evaporation = 0.5

best_route = None
best_distance = float('inf')

for t in range(iterations):
    for ant in range(ants):
        route = [0]
        unvisited = list(range(1, n))

        while unvisited:
            current = route[-1]

            probability = [
                pheromone[current, j] / distance[current, j]
                for j in unvisited
            ]

            probability = np.array(probability)
            probability /= probability.sum()

            next_city = np.random.choice(
                unvisited, p=probability
            )

            route.append(next_city)
            unvisited.remove(next_city)

        route.append(0)

        total = sum(
            distance[route[i], route[i+1]]
            for i in range(len(route)-1)
        )

        if total < best_distance:
            best_distance = total
            best_route = route.copy()

        for i in range(len(route)-1):
            a, b = route[i], route[i+1]
            pheromone[a, b] += 1 / total

    pheromone *= (1 - evaporation)

print("Best Route:", best_route)
print("Minimum Distance:", best_distance)