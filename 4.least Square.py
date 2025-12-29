from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import add_dummy_feature
import numpy as np

m = 100
np.random.seed(42)
X = np.random.rand(m, 1)
y = 4 + 3 * X + np.random.rand(m, 1)
X_b = add_dummy_feature(X)
theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

theta_best_svd, residuals, rank, s = np.linalg.lstsq(X_b, y, rcond=1e-6)
print(theta_best)