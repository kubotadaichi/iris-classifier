import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleIrisNet(nn.Module):
    def __init__(self):
        super(SimpleIrisNet, self).__init__()
        # 4 input features: sepal length, sepal width, petal length, petal width
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 16)
        # 3 output classes: setosa, versicolor, virginica
        self.fc3 = nn.Linear(16, 3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
