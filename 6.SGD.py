import numpy as np
from sklearn.preprocessing import add_dummy_feature
import matplotlib.pyplot as plt

np.random.seed(42)
m = 100
X = np.random.rand(m, 1)
y = 4 + 3 * X + np.random.rand(m, 1)

X_b = add_dummy_feature(X)
n_epoches = 50
theta = np.random.rand(2, 1)

t0, t1 = 5, 50

def learning_schedule(t):
    return t0 /(t + t1)

for epoch in range(n_epoches):
    for iteration in range(m):
        random_index = np.random.randint(m)
        xi = X_b[random_index:random_index + 1]
        yi = y[random_index:random_index + 1]
        gradients = 2 * xi.T @ (xi @ theta - yi)
        eta = learning_schedule(epoch * m + iteration)
        theta = theta - eta * gradients
    X_new = np.array([[0], [2]])
    X_new_b = add_dummy_feature(X_new)
    y_new = X_new_b @ theta
    plt.plot(X_new, y_new, '-r', label="Predictions")
plt.plot(X, y, 'b.')
plt.grid()
plt.show()
print(theta)