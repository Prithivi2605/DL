import torch
import torch.nn as nn
import torch.optim as optim

# 1. Create dummy image data (like MNIST)
torch.manual_seed(0)
X = torch.randn(100, 1, 28, 28)   # 100 images, 1 channel, 28x28
y = torch.randint(0, 2, (100,))  # Binary labels (0 or 1)

# 2. CNN Model
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3)      # Convolution layer
        self.pool = nn.MaxPool2d(2, 2)      # Max pooling
        self.fc = nn.Linear(8*13*13, 2)     # Fully connected

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)

model = CNN()

# 3. Loss and Optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 4. Training using Backpropagation
for epoch in range(50):
    optimizer.zero_grad()
    output = model(X)
    loss = loss_fn(output, y)
    loss.backward()
    optimizer.step()

# 5. Accuracy
with torch.no_grad():
    pred = torch.argmax(model(X), dim=1)
    acc = (pred == y).float().mean()

print("CNN Accuracy:", acc.item() * 100)
