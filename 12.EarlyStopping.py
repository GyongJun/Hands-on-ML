from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.metrics import root_mean_squared_error
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np

m = 100
np.random.seed(42)
X = 6 * np.random.rand(m, 1) - 3
y = 0.5 * X ** 2 + X + 2 + np.random.randn(m, 1)
X_train, y_train = X[:m // 2], y[:m // 2, 0]
X_valid, y_valid = X[m // 2:], y[m // 2:, 0]

preprocessing = make_pipeline(PolynomialFeatures(degree=90, include_bias=False),
                              StandardScaler())
X_train_prep = preprocessing.fit_transform(X_train)
X_valid_prep = preprocessing.transform(X_valid)
sgd_reg = SGDRegressor(penalty=None, eta0=0.002, random_state=42)
n_epochs = 500
best_valid_rmse = float('inf')
train_errors, valid_errors = [], []

for epoch in range(n_epochs):
    sgd_reg.partial_fit(X_train_prep, y_train)
    y_valid_predict = sgd_reg.predict(X_valid_prep)
    valid_error = root_mean_squared_error(y_valid_predict, y_valid)
    if valid_error < best_valid_rmse:
        best_valid_rmse = valid_error
        best_model = deepcopy(sgd_reg)
    
    y_train_predict = sgd_reg.predict(X_train_prep)
    train_error = root_mean_squared_error(y_train_predict, y_train)
    valid_errors.append(valid_error)
    train_errors.append(train_error)

best_epoch = np.argmin(valid_errors)
plt.figure(figsize=(6, 4))
plt.annotate('Best model',
             xy=(best_epoch, best_valid_rmse),
             xytext=(best_epoch, best_valid_rmse + 0.5),
             ha="center",
             arrowprops=dict(facecolor='black', shrink=0.5))
plt.plot(best_epoch, best_valid_rmse, 'bo')
plt.plot([0, n_epochs], [best_valid_rmse, best_valid_rmse], "k:",linewidth = 2)
plt.plot(train_errors, "r--", linewidth=2, label="Train set")
plt.plot(valid_errors, "b-", linewidth=3, label="Validation set")
plt.axis([0, n_epochs, 0, 3.5])
plt.ylabel("RMSE")
plt.xlabel("Epoch")
plt.legend()
plt.grid()
plt.show()