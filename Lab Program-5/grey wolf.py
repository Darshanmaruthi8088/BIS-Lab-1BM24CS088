import numpy as np
from scipy.linalg import solve_discrete_are

np.random.seed(42)

dt = 0.01
A = np.array([[1, dt], [0, 1]])
B = np.array([[0.5 * dt**2], [dt]])
target = np.array([1.0, 0.0])

def fitness(wolf):
    q1, q2, r = 10 ** wolf
    Q = np.diag([q1, q2])
    R = np.array([[r]])

    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.inv(R + B.T @ P @ B) @ B.T @ P @ A

    state = np.zeros(2)
    cost = 0

    for i in range(500):
        error = target - state
        u = (K @ error).item()
        state = A @ state + B[:, 0] * u

        cost += (target[0] - state[0])**2 + 0.001*u**2

    return cost

wolves = np.random.uniform(-2, 2, (10, 3))
iterations = 10

best = min(wolves, key=fitness).copy()
best_fitness = fitness(best)

for t in range(iterations):
    wolves = np.array(sorted(wolves, key=fitness))
    alpha, beta, delta = wolves[:3].copy()

    a = 2 * (1 - t / iterations)

    for i in range(len(wolves)):
        positions = []

        for leader in [alpha, beta, delta]:
            r1 = np.random.rand(3)
            r2 = np.random.rand(3)

            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D = abs(C1 * leader - wolves[i])
            positions.append(leader - A1 * D)

        wolves[i] = np.clip(
            np.mean(positions, axis=0), -2, 2
        )

    current = min(wolves, key=fitness)

    if fitness(current) < best_fitness:
        best = current.copy()
        best_fitness = fitness(best)

    print("Iteration:", t+1,
          "Best Fitness:", round(best_fitness, 4))

q1, q2, r = 10 ** best

print("\nOptimal LQR Parameters:")
print("Q1:", round(q1, 4))
print("Q2:", round(q2, 4))
print("R:", round(r, 4))
print("Best Fitness:", round(best_fitness, 4))