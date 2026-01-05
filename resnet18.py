# %% import libraries
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# %% Load Dataset

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


train_dataset = datasets.CIFAR10(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.CIFAR10(root='./data', train=False, transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

data_iter = iter(train_loader)
images, labels = next(data_iter)

fig, ax = plt.subplots(1, 4, figsize=(10, 5))

for i in range(4):
    img = images[i] / 2 + 0.5
    img = img.numpy()
    ax[i].imshow(np.transpose(img, (1, 2, 0)))
    ax[i].axis('off')
plt.show()

# %% Generate Residual Block

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.skip_connection = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip_connection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
                
            )
    def forward(self, x):
        out = x
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.skip_connection(x)
        out = self.relu(out)
        return out
    

# %% Generate Resnet Model
class Resnet18(nn.Module):
    def __init__(self, num_class=10):
        super(Resnet18, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(ResidualBlock, 64, 2)
        self.layer2 = self._make_layer(ResidualBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(ResidualBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(ResidualBlock, 512, 2, stride=2)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, num_class)
  
    def _make_layer(self, block, out_channels, num_block, stride=1):

        strides = [stride] + [1] * (num_block - 1)
        
        layers = []

        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride=stride))
            self.in_channels = out_channels

        return nn.Sequential(*layers)
        
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.max_pool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.global_pool(out)
        out = torch.flatten(out, 1)
        out = self.fc1(out)
        return out

model = Resnet18().to(device)

print(model)




# %% Train Model

class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-3):    
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0


    def __call__(self, loss):
        if loss < (self.best_loss - self.min_delta):
            self.best_loss = loss
        
        else:
            self.counter += 1

        if self.counter >= self.patience:
            return True
        
        return False
       
        

early_stopping = EarlyStopping()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

model.train()

num_epochs = 20


for epoch in range(num_epochs):

    total_loss = 0.0
    total_size = 0
    corrects = 0
    loop = tqdm(train_loader, desc=f'epoch: {epoch + 1}')
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()  
        total_loss += loss.item() * images.size(0)
        total_size += images.size(0)
        probs = torch.argmax(output, 1)
        corrects += (probs == labels).sum().item()
    
    avg_loss = total_loss / total_size
    accuracy = corrects / total_size

    print(f'epoch:{epoch + 1}, loss:{avg_loss}, accuracy: {accuracy}')

    if early_stopping(loss):
        break

# %% Train Model

model.eval()

with torch.no_grad():
    corrects = 0
   
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        loss = criterion(output, labels)
        total_loss += loss.item()
        probs = torch.argmax(output, 1)
        corrects = (probs == labels).sum().item()
        accuracy = corrects / images.size(0)
    print(f'test loss: {loss}, test accuracy: {accuracy}')
# %%
