import numpy as np

def normal_equation(X, y, lambda_):
    n = X.shape[1]
    I = np.eye(n)
    return np.linalg.inv(X.T @ X + lambda_ * I) @ X.T @ y

def predict(w, X):
    return (X @ w >= 0.5).astype(np.float32)

def calculate_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)