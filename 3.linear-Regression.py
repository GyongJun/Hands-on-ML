from sklearn.linear_model import LinearRegression
import numpy as np

np.random.seed(42)
m = 100
X = np.random.rand(m, 1)
y = 4 + 3 * X + np.random.rand(m, 1)
lin_reg = LinearRegression()
lin_reg.fit(X, y)
print(lin_reg.intercept_, lin_reg.coef_)