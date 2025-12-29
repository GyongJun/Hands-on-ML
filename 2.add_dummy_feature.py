from sklearn.preprocessing import add_dummy_feature
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
m = 100
X = 2 * np.random.rand(m, 1)
y = 3 * X + 4 + np.random.rand(m, 1)

X_b = add_dummy_feature(X)
theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
print(theta_best)
# X_new = np.array([[0], [2]])
# X_new_b = add_dummy_feature(X_new)
# # print(X_new_b)
# y_predict = X_new_b @ theta_best
# # print(y_predict)
# plt.plot(X_new, y_predict, "r-", label="Predictions")
# plt.plot(X, y, 'b.')
# plt.xlabel("X1")
# plt.ylabel("y")
# plt.grid()
# plt.show()