from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
y = iris['target']
print(y)