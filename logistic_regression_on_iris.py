import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logistic_gradient_descent(X, y, learning_rate=0.1, epochs=1000):
    m, n = X.shape
    W = np.zeros(n + 1)  # thetas
    X_b = np.c_[np.ones((m, 1)), X]  # x0 is set to 1 and concatinated

    for epoch in range(epochs):
        z = X_b.dot(W)
        y_pred = sigmoid(z)
        error = y_pred - y
        gradient = (1/m) * X_b.T.dot(error)
        W -= learning_rate * gradient

        if epoch % 100 == 0:
            loss = -(1/m) * np.sum(y*np.log(y_pred) + (1-y)*np.log(1 - y_pred))
            print(f"Epoch {epoch}, Loss: {loss}, Gradient: {gradient}")

    return W

def predict(X, W):
    X_b = np.c_[np.ones((X.shape[0], 1)), X]
    probs = sigmoid(X_b.dot(W))
    return (probs >= 0.5).astype(int)


if __name__ == "__main__":

    iris = load_iris()
    # print(iris)
    X = iris.data[:, :2]  # Use only first two features for 2-d visualization (sepal length & width)
    y = iris.target
    # print( X)
    # print(y)
    # Use only two classes (Setosa and Versicolor)
    X = X[y != 2]
    y = y[y != 2]


    # Train logistic regression
    weights = logistic_gradient_descent(X, y, learning_rate=0.1, epochs=1000)

    print("Intercept (w0):", weights[0])
    print("Coefficient (w1):", weights[1])

    # Visualization (decision boundary)
    plt.figure(figsize=(8, 6))
    plt.scatter(X[y == 0][:, 0], X[y == 0][:, 1], color='blue', label='Class 0 (Setosa)')
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], color='red', label='Class 1 (Versicolor)')

    # Decision boundary
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                           np.linspace(x2_min, x2_max, 200))
    grid = np.c_[xx1.ravel(), xx2.ravel()]
    probs = predict(grid, weights).reshape(xx1.shape)

    x_values = np.linspace(x1_min, x1_max, 100)
    y_values = -(weights[0] + weights[1]*x_values) / weights[2]
    plt.plot(x_values, y_values, color='black', linewidth=2, label='Decision Boundary (z=0)')


    plt.contourf(xx1, xx2, probs, alpha=0.2, cmap='bwr')
    # plt.contourf(xx1, xx2, probs, alpha=0.2, cmap='bwr')
    plt.xlabel('Feature 1 (Sepal Length)')
    plt.ylabel('Feature 2 (Sepal Width)')
    plt.title('Logistic Regression on Iris (Binary Classification)')
    plt.legend()
    plt.show()
