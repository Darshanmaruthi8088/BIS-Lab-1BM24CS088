import numpy as np

np.random.seed(42)

start = np.array([0, 0])
goal = np.array([10, 10])
obstacle = np.array([5, 5])
radius = 2

nests = np.random.uniform(0, 10, (20, 2))
iterations = 100
pa = 0.25

def fitness(point):
    path = [start, point, goal]
    cost = 0

    for i in range(2):
        a, b = path[i], path[i+1]
        cost += np.linalg.norm(b - a)

        for t in np.linspace(0, 1, 100):
            p = a + t * (b - a)

            if np.linalg.norm(p - obstacle) <= radius:
                cost += 100
                break

    return cost

for t in range(iterations):
    for i in range(len(nests)):
        step = np.random.standard_cauchy(2)
        new = np.clip(nests[i] + 0.5 * step, 0, 10)

        j = np.random.randint(len(nests))

        if fitness(new) < fitness(nests[j]):
            nests[j] = new

    nests = sorted(nests, key=fitness)
    nests = np.array(nests)

    k = int(pa * len(nests))
    nests[-k:] = np.random.uniform(0, 10, (k, 2))

best = min(nests, key=fitness)

print("Starting Point:", start)
print("Obstacle:", obstacle)
print("Intermediate Point:", np.round(best, 2))
print("Destination:", goal)
print("Path Cost:", round(fitness(best), 2))