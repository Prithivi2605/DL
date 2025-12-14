import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# 1. Dataset (Binary Classification)
torch.manual_seed(0)
X = torch.randn(200, 2)
y = (X[:, 0] + X[:, 1] > 0).float().unsqueeze(1)

# 2. MLP Model
model = nn.Sequential(
    nn.Linear(2, 8),   # Hidden layer
    nn.ReLU(),
    nn.Linear(8, 1)    # Output layer
)

# 3. Loss and Optimizer
loss_fn = nn.BCEWithLogitsLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 4. Training
losses = []
for _ in range(100):
    optimizer.zero_grad()
    out = model(X)
    loss = loss_fn(out, y)
    losses.append(loss.item())
    loss.backward()
    optimizer.step()

# 5. Accuracy
with torch.no_grad():
    pred = (torch.sigmoid(model(X)) > 0.5).float()
    acc = (pred == y).float().mean()

print("MLP Accuracy:", acc.item() * 100)

# 6. Loss Curve
plt.plot(losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("MLP Training Loss")
plt.show()
