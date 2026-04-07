#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 torch-test.py
# dir  := .
# kid  :=

import torch
import torch.nn as nn

# set seed for reproducibility

B, C, H, W = 1, 8, 8, 8

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=C, out_channels=C, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(num_features=C)
        self.linear = nn.Linear(in_features=C*H*W, out_features=10)
        self.act1 = torch.nn.SiLU()

    def forward(self, x: torch.Tensor):
        skip = x
        x = self.bn1(self.conv1(x))
        x = x + skip
        x = x.flatten()
        x = self.linear(x)
        x = self.act1(x)
        return x

torch.manual_seed(0)
x = torch.randn(B, C, H, W)

model = SimpleNet().eval()
y = model(x)
print(y.flatten())

# for name, param in model.named_parameters():
#     print(name, param.shape)
