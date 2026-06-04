import torch
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from torch import nn, optim
from model import MnistModel

train_dataset = MNIST(
    root="./data",
    train = True,
    download=True,
    transform=ToTensor()
)

test_dataset = MNIST(
    root="./data",
    train = False,
    download=True,
    transform=ToTensor()
)

train_loader = DataLoader (
    train_dataset,
    batch_size= 64,
    shuffle=True
)

test_loader = DataLoader (
    test_dataset,
    batch_size= 64
)

model = MnistModel ()

criterion = nn. CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr = 0.001
)

epochs = 5

for epoch in range(epochs):
    model.train()
    running_loss = 0
    
    for images, labels in train_loader:
        outputs = model(images)
        loss = criterion (outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        
    print(
        f"Epoch [{epoch + 1}/{epochs}]"
        f"Loss: {running_loss / len(train_loader): 4f}"
    )
    
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            
            outputs = model(images)
            
            predicted = outputs.argmax(dim = 1)
            
            total += labels.size(0)
            
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    
    print(f"Test Accuracy: {accuracy: 2f}%")
    
    torch.save(
        model.state_dict(),
        "mnist_model.pth"
    )
    
    print("Model saved as mnist_model.pth")