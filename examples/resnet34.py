#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 resnet34.py
# dir  := /home/jyh/project/wise-iccad/examples/
# kid  :=

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from wise import Backend, FHEAdd, FHEAvgPool2d, FHEBatchNorm2d, FHEConv2d, FHELinear, FHEModel, FHENonlinear


def silu_fn(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, *, silu_depth: int = 7) -> None:
        super().__init__()
        self.conv1 = FHEConv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = FHEBatchNorm2d(out_channels)
        self.act1 = FHENonlinear(silu_fn, depth=silu_depth, name="silu", fit_grid_size=16385)

        self.conv2 = FHEConv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = FHEBatchNorm2d(out_channels)
        self.act2 = FHENonlinear(silu_fn, depth=silu_depth, name="silu", fit_grid_size=16385)

        self.add = FHEAdd()
        self.shortcut_conv: FHEConv2d | None = None
        self.shortcut_bn: FHEBatchNorm2d | None = None
        if stride != 1 or in_channels != self.expansion * out_channels:
            self.shortcut_conv = FHEConv2d(
                in_channels,
                self.expansion * out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
                bias=False,
            )
            self.shortcut_bn = FHEBatchNorm2d(self.expansion * out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        shortcut = x
        if self.shortcut_conv is not None:
            assert self.shortcut_bn is not None
            shortcut = self.shortcut_bn(self.shortcut_conv(x))

        out = self.add(out, shortcut)
        return self.act2(out)


class ResNet34(FHEModel):
    def __init__(self, *, num_classes: int = 1000, silu_depth: int = 7) -> None:
        super().__init__()
        self.in_channels = 64

        self.conv1 = FHEConv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = FHEBatchNorm2d(64)
        self.act = FHENonlinear(silu_fn, depth=silu_depth, name="silu", fit_grid_size=16385)
        self.pool = FHEAvgPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, blocks=3, stride=1, silu_depth=silu_depth)
        self.layer2 = self._make_layer(128, blocks=4, stride=2, silu_depth=silu_depth)
        self.layer3 = self._make_layer(256, blocks=6, stride=2, silu_depth=silu_depth)
        self.layer4 = self._make_layer(512, blocks=3, stride=2, silu_depth=silu_depth)

        self.avgpool = FHEAvgPool2d(kernel_size=7, stride=7)
        self.linear = FHELinear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, out_channels: int, *, blocks: int, stride: int, silu_depth: int) -> nn.Sequential:
        strides = [stride] + [1] * (blocks - 1)
        layers: list[nn.Module] = []
        for block_stride in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, block_stride, silu_depth=silu_depth))
            self.in_channels = out_channels * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.pool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        return self.linear(out)


def main() -> None:
    torch.manual_seed(0)
    backend = Backend.LATTIGO
    batch_size = 1
    image_size = 224
    config_path = "../config/bootstrap-9.yml"
    artifact_dir = Path("../compilation-artifacts/resnet34-orion/")
    silu_depth = 7

    model = ResNet34(silu_depth=silu_depth).eval().double()
    x = torch.randn(
        batch_size,
        3,
        image_size,
        image_size,
        dtype=torch.float64,
    )

    cfg = model.compile(
        x,
        batch_size=batch_size,
        backend=backend,
        config_path=config_path,
        artifact_dir=artifact_dir,
    )
    with open("resnet34-orion.dot", "w") as f:
        f.write(cfg.dump_graphviz())

    # y_ref = model(x)
    # print(y_ref.flatten())
    # y = model.run(x, backend=Backend.LATTIGO, config_path=config_path, artifact_dir=artifact_dir)
    # print(y)


if __name__ == "__main__":
    main()
