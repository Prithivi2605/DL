import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# 1. Dataset
torch.manual_seed(0)
X = torch.randn(200, 2)
y = (X[:, 0] + X[:, 1] > 0).float().unsqueeze(1)

# 2. Model
model = nn.Linear(2, 1)

# 3. Loss & Optimizer
loss_fn = nn.BCEWithLogitsLoss()
opt = optim.SGD(model.parameters(), lr=0.1)

# 4. Training
for i in range(100):
    opt.zero_grad()
    out = model(X)
    loss = loss_fn(out, y)
    loss.backward()
    opt.step()

# 5. Accuracy
with torch.no_grad():
    pred = (torch.sigmoid(model(X)) > 0.5).float()
    acc = (pred == y).float().mean()
print("Accuracy:", acc.item() * 100)

# 6. Decision Boundary
x1, x2 = np.meshgrid(
    np.linspace(X[:,0].min()-1, X[:,0].max()+1, 100),
    np.linspace(X[:,1].min()-1, X[:,1].max()+1, 100)
)
grid = torch.tensor(np.c_[x1.ravel(), x2.ravel()], dtype=torch.float32)

with torch.no_grad():
    z = torch.sigmoid(model(grid)).reshape(x1.shape)

plt.contourf(x1, x2, z, cmap="bwr", alpha=0.6)
plt.scatter(X[:,0], X[:,1], c=y.squeeze(), cmap="bwr")
plt.title("Perceptron Binary Classification")
plt.show()
