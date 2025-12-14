import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# 1. Dataset (Binary Classification)
torch.manual_seed(0)
X = torch.randn(200, 2)
y = (X[:, 0] + X[:, 1] > 0).float().unsqueeze(1)

# 2. Neural Network (MLP)
model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
)

# 3. Loss Function and Optimizer
loss_fn = nn.BCEWithLogitsLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 4. Training using Backpropagation
losses = []
for epoch in range(100):
    optimizer.zero_grad()          # Clear old gradients
    output = model(X)              # Forward pass
    loss = loss_fn(output, y)      # Compute loss
    losses.append(loss.item())
    loss.backward()                # Backpropagation
    optimizer.step()               # Update weights

# 5. Model Evaluation
with torch.no_grad():
    pred = (torch.sigmoid(model(X)) > 0.5).float()
    acc = (pred == y).float().mean()

print("Accuracy:", acc.item() * 100)

# 6. Loss Curve
plt.plot(losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Backpropagation Training Loss")
plt.show()
