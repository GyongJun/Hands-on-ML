import numpy as np
from sklearn.preprocessing import add_dummy_feature


np.random.seed(42)
m = 100
X = np.random.rand(m, 1)
y = 4 + 3 * X + np.random.rand(m, 1)

X_b = add_dummy_feature(X)
eta = 0.1
n_epochs = 1000
theta = np.random.rand(2, 1)

for epoch in range(n_epochs):
    gradient = 2 / m * X_b.T @ (X_b @ theta - y)
    theta = theta - eta * gradient
print(theta)