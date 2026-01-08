import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

np.random.seed(42)
iris = load_iris(as_frame=True)

X, y = iris.data[['petal width (cm)', 'petal length (cm)']].values, iris.target_names[iris.target] == 'virginica'
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
log_reg = LogisticRegression(C=2, random_state=42)
log_reg.fit(X_train, y_train)

x0, x1 = np.meshgrid(np.linspace(2.9, 7, 500).reshape(-1, 1), np.linspace(0.8, 2.7, 200).reshape(-1, 1))
X_new = np.c_[x0.ravel(), x1.ravel()]
y_proba = log_reg.predict_proba(X_new)


plt.figure(figsize=(10, 3))
plt.plot(X_train[y_train == 1, 1], X_train[y_train == 1, 0], "g^", label="Iris Viriginica")
plt.plot(X_train[y_train == 0, 1],  X_train[y_train == 0, 0], "bs", label= "Not Iris Viriginica" )
plt.axis([2.9, 7.0, 0.8, 2.7])
plt.legend()
plt.grid()
plt.show()