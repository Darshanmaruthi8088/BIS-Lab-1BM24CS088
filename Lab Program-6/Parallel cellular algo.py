import numpy as np

size = 3
iterations = 50
target = 0.9
lr = 0.2

np.random.seed(42)
grid = np.random.rand(size, size)

print("Initial Chromatin Accessibility:")
print(np.round(grid, 3))

# Parallel Cellular Algorithm
for t in range(iterations):
    new_grid = grid.copy()

    for i in range(size):
        for j in range(size):
            neighbours = [
                grid[(i-1) % size, j],
                grid[(i+1) % size, j],
                grid[i, (j-1) % size],
                grid[i, (j+1) % size]
            ]

            avg = np.mean(neighbours)

            new_grid[i, j] = grid[i, j] + lr * (
                0.5 * (avg - grid[i, j]) +
                0.5 * (target - grid[i, j])
            )

    grid = np.clip(new_grid, 0, 1)

    fitness = 1 - np.mean((target - grid)**2)

    if (t+1) % 10 == 0:
        print("Iteration:", t+1,
              "Fitness:", round(fitness, 6))

print("\nOptimized Chromatin Accessibility:")
print(np.round(grid, 3))

print("Optimized Gene Expression:",
      round(np.mean(grid), 3))

print("Final Fitness:", round(fitness, 6))