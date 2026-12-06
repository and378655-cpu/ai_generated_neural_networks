import numpy as np

rng = np.random.default_rng(42)
inp, hid, lr, epochs = 50, 128, 0.01, 10000

def make_data(n):
    x = rng.random((n, 2))
    x1, x2 = x[:, :1], x[:, 1:]
    y = np.hstack((x1 + x2, x1 - x2, x1 * x2, x1 / x2))
    return x, y

x, y = make_data(inp)
w1 = rng.standard_normal((2, hid)) * np.sqrt(2.0 / 2)
b1 = np.zeros((1, hid))
w2 = rng.standard_normal((hid, 4)) * np.sqrt(2.0 / hid)
b2 = np.zeros((1, 4))

lrelu = lambda z, a=0.01: np.where(z > 0, z, a * z)
dlrelu = lambda z, a=0.01: np.where(z > 0, 1.0, a)
forward = lambda X: (X @ w1 + b1, lrelu(X @ w1 + b1) @ w2 + b2)

for _ in range(epochs):
    z1, a2 = forward(x)
    a1 = lrelu(z1)
    da2 = 2 * (a2 - y) / y.size
    dz1 = (da2 @ w2.T) * dlrelu(z1)
    w2 -= lr * (a1.T @ da2)
    b2 -= lr * da2.sum(axis=0, keepdims=True)
    w1 -= lr * (x.T @ dz1)
    b1 -= lr * dz1.sum(axis=0, keepdims=True)

x_test, y_test = make_data(1)
_, pred = forward(x_test)
print("target:", y_test, "\npred:  ", pred, "\nmse:   ", np.mean((pred - y_test) ** 2))
