from sklearn.linear_model import SGDRegressor
import numpy as np

np.random.seed(42)
m = 100
X = np.random.rand(m, 1)
y = 4 + 3 * X + np.random.rand(m, 1)
sgd_reg = SGDRegressor(max_iter=1000, tol=1e-5, penalty=None, eta0=0.01, n_iter_no_change=100, random_state=42)
sgd_reg.fit(X, y.ravel())
print(X.shape)
print(y.shape)
print(sgd_reg.coef_, sgd_reg.intercept_)