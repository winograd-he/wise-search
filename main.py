#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 main.py
# dir  := /home/jyh/project/wise-iccad
# kid  :=

from pathlib import Path
import sys

import torch
import torch.nn as nn

from wise import Backend, compile_model
from wise import FHEAdd, FHEConv2d, FHELinear, FHEModel, FHEBatchNorm2d, FHENonlinear, FHEAvgPool2d, FHEPoly
import numpy as np

B, C, H, W = 4, 4, 14, 14
R, S = 3, 3
stride = 1

def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

class TinyNet(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv = FHEConv2d(in_channels=C, out_channels=C, stride=stride, kernel_size=3, padding=1)
        self.avgpool = FHEAvgPool2d(kernel_size=2, stride=2)
        # self.act = FHEPoly(coeffs=[0.0, 1.0, 2.0])
        self.act = FHENonlinear(silu, depth=8, fit_grid_size=16385)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.avgpool(x)
        x = self.act(x)
        return x


class SmallNet(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv1 = FHEConv2d(in_channels=C, out_channels=C, stride=stride, kernel_size=3, padding=1)
        self.bn1 = FHEBatchNorm2d(num_features=C)
        self.linear = FHELinear(in_features=C*H*W, out_features=10, bias=True)
        self.add = FHEAdd()
        self.act1 = FHEPoly(coeffs=[0.0, 1.0, 2.0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = x
        x = self.bn1(self.conv1(x))
        x = self.add(x, skip)
        x = self.linear(x)
        x = self.act1(x)
        return x

class LargeNet(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv = FHEConv2d(in_channels=C, out_channels=C, stride=stride, kernel_size=3, padding=1)
        self.bn = FHEBatchNorm2d(num_features=C)
        self.act = FHENonlinear(silu, depth=8, fit_grid_size=16385)
        self.linear = FHELinear(in_features=C*H*W, out_features=10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn(self.conv(x))
        x = self.act(x)
        x = self.bn(self.conv(x))
        x = self.act(x)
        x = self.bn(self.conv(x))
        x = self.act(x)
        x = self.bn(self.conv(x))
        x = self.act(x)
        return x

def square(x: torch.Tensor) -> torch.Tensor:
    return x * x

class MNIST(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv1 = FHEConv2d(in_channels=1, out_channels=32, stride=1, kernel_size=3, padding=1)
        self.act1 = FHEPoly(coeffs=[0.0, 1.0, 1.0])
        self.pool1 = FHEAvgPool2d(kernel_size=2, stride=2)

        self.conv2 = FHEConv2d(in_channels=32, out_channels=64, stride=1, kernel_size=3, padding=1)
        self.act2 = FHEPoly(coeffs=[0.0, 1.0, 1.0])
        self.pool2 = FHEAvgPool2d(kernel_size=2, stride=2)

        self.fc1 = FHELinear(in_features=64*7*7, out_features=196, bias=True)
        self.act3 = FHEPoly(coeffs=[0.0, 1.0, 1.0])
        self.fc2 = FHELinear(in_features=196, out_features=10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.act1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.act2(x)
        x = self.pool2(x)

        x = self.fc1(x)
        x = self.act3(x)
        x = self.fc2(x)
        return x

def main() -> None:
    torch.manual_seed(0)

    def mnist():
        x = torch.randn(128, 1, 28, 28)
        model = MNIST().eval()
        return model, x, "./config/mnist.yml"

    def tiny():
        x = torch.randn(B, C, H, W)
        model = TinyNet().eval()
        return model, x, "./config/small.yml"

    def large():
        x = torch.randn(B, C, H, W)
        model = LargeNet().eval()
        return model, x, "./config/bootstrap-9.yml"

    model, x, config_path = large()
    # x = (torch.arange(B*C*H*W) + 1).reshape(B, C, H, W).float()
    # t = torch.nn.functional.pad(x, (0, 2, 0, 2), mode="constant", value=0)
    # model = SmallNet().eval()
    # with torch.no_grad():
    #     weight = (torch.arange(C*C*R*S) + 1).reshape(C, C, R, S).float()
    #     model.conv.weight.copy_(weight)
    # model = LargeNet().eval()
    y_ref = model(x)

    cfg = model.compile(x, batch_size=1, backend=Backend.DEBUG, config_path=config_path, artifact_dir="./data/")
    with open("graph.dot", "w") as f:
        f.write(cfg.dump_graphviz())

    y = model.run(x, backend=Backend.LATTIGO, config_path=config_path, artifact_dir="./data/")
    print(f"same = {np.allclose(y_ref.flatten().detach().numpy(), y.flatten().detach().numpy(), atol=1e-4)}")
    diff = np.abs(y_ref.flatten().detach().numpy() - y.flatten().detach().numpy())
    # print(y.reshape(14, 14))
    max_diff = np.max(diff)
    print(f"max_diff = {max_diff}")


if __name__ == "__main__":
    main()
