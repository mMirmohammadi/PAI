import numpy as np

# random samples from a normal distribution
arr = np.random.normal(13, 70, 100000).astype(np.float128)

# find the point that minimizes f


# f(x) = sum((arr[arr < x] - x) ** 2) + 50 * sum((arr[arr >= x] - x) ** 2)
def l(x):
    less_than = arr[arr < x]
    greater_than = arr[arr >= x]
    return np.sum((less_than - x) ** 2) + 50 * np.sum((greater_than - x) ** 2)


# find the minimum of f
best_x = None
best_l = 1000000000

for t in range(10):
    x = np.random.normal(0, 1)
    for i in range(10000):
        learning_rate = 0.0000001
        diff = 0.00000000001
        x = x - learning_rate * (l(x + diff) - l(x - diff)) / (2 * diff)

    if l(x) < best_l:
        best_l = l(x)
        best_x = x

    print(x, l(x))

print(best_x, best_l)
