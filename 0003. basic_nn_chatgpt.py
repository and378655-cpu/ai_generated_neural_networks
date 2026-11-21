
import numpy as np

np.random.seed(42)


# ==========================================
# 1. DATASET
# ==========================================

X = np.random.randn(100, 2)

y = (
    (X[:, 0] + X[:, 1] > 0)
    .astype(float)
    .reshape(-1, 1)
)

INPUT_SIZE = 2
HIDDEN_SIZE = 4
OUTPUT_SIZE = 1

LEARNING_RATE = 0.1
EPOCHS = 500


# ==========================================
# 2. INITIALIZE PARAMETERS
# ==========================================

W1 = np.random.randn(INPUT_SIZE, HIDDEN_SIZE) * 0.5
b1 = np.zeros((1, HIDDEN_SIZE))

W2 = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * 0.5
b2 = np.zeros((1, OUTPUT_SIZE))


# ==========================================
# 3. ACTIVATION FUNCTIONS
# ==========================================

def tanh(z):
    return np.tanh(z)


def tanh_derivative(a):
    return 1 - a**2


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)


# ==========================================
# 4. FORWARD PROPAGATION
# ==========================================

def forward(X):
    # Hidden layer
    z1 = X @ W1 + b1
    a1 = tanh(z1)

    # Output layer
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    return z1, a1, z2, a2


# ==========================================
# 5. BACKPROPAGATION
# ==========================================

def backward(X, y, a1, a2):

    # Output layer gradients
    dA2 = 2 * (a2 - y) / len(X)

    dZ2 = dA2 * sigmoid_derivative(a2)

    dW2 = a1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Hidden layer gradients
    dA1 = dZ2 @ W2.T

    dZ1 = dA1 * tanh_derivative(a1)

    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2


# ==========================================
# 6. TRAINING
# ==========================================

for epoch in range(EPOCHS):

    # Forward pass
    z1, a1, z2, predictions = forward(X)

    # Loss
    loss = np.mean((predictions - y) ** 2)

    # Backward pass
    gradients = backward(X, y, a1, predictions)

    dW1, db1, dW2, db2 = gradients

    # Gradient descent
    W1 -= LEARNING_RATE * dW1
    b1 -= LEARNING_RATE * db1

    W2 -= LEARNING_RATE * dW2
    b2 -= LEARNING_RATE * db2

    # Progress
    if epoch % 100 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss:.5f}")


# ==========================================
# 7. EVALUATION
# ==========================================

_, _, _, predictions = forward(X)

predicted_classes = (predictions > 0.5).astype(int)

accuracy = np.mean(predicted_classes == y)

print("\nFinal accuracy:", accuracy * 100, "%")
