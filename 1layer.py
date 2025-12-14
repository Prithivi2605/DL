# Perceptron Regression using Gradient Descent

import torch
import matplotlib.pyplot as plt

# 1. Data
torch.manual_seed(0)
x = torch.linspace(0, 10, 100).unsqueeze(1)
y = 2 * x + 1 + torch.randn(x.size()) * 0.5

# 2. Parameters
w = torch.randn(1, requires_grad=True)
b = torch.randn(1, requires_grad=True)

lr = 0.01
epochs = 100
losses = []

# 3. Training
for _ in range(epochs):
    y_pred = w * x + b
    loss = ((y_pred - y) ** 2).mean()
    losses.append(loss.item())

    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

# 4. Prediction
y_final = w * x + b

# 5. Loss Curve
plt.plot(losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss Convergence")
plt.show()

# 6. Actual vs Predicted
plt.scatter(x.detach(), y.detach(), label="Actual")
plt.plot(x.detach(), y_final.detach(), color="red", label="Predicted")
plt.legend()
plt.title("Perceptron Regression")
plt.show()

print("Final Weight:", w.item())
print("Final Bias:", b.item())
