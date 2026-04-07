from __future__ import annotations

import torch

from wise import FHEAdd, FHEAvgPool2d, FHEBatchNorm2d, FHEConv2d, FHELinear, FHEModel, FHENonlinear


def cubic_gate(x: torch.Tensor) -> torch.Tensor:
    return x * x * x + 0.25 * x


class TinyMLPResidual(FHEModel):
    def __init__(self):
        super().__init__()
        self.fc1 = FHELinear(8, 8)
        self.fc2 = FHELinear(8, 8)
        self.skip = FHELinear(8, 8)
        self.add = FHEAdd()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.fc2(self.fc1(x))
        skip = self.skip(x)
        return self.add(main, skip)


class TinyConvResidual(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv1 = FHEConv2d(1, 2, kernel_size=3, padding=1)
        self.conv2 = FHEConv2d(2, 2, kernel_size=3, padding=1)
        self.skip = FHEConv2d(1, 2, kernel_size=1)
        self.add = FHEAdd()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.conv2(self.conv1(x))
        skip = self.skip(x)
        return self.add(main, skip)


class TinyConvBatchNorm(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv = FHEConv2d(2, 2, kernel_size=3, padding=1)
        self.bn = FHEBatchNorm2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class TinySharedConvBatchNorm(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv = FHEConv2d(2, 2, kernel_size=3, padding=1)
        self.bn = FHEBatchNorm2d(2)
        self.add = FHEAdd()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return self.add(self.bn(y), y)


class TinyConvLinear(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv = FHEConv2d(1, 2, kernel_size=3, padding=1)
        self.fc = FHELinear(2 * 4 * 4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class TinyConvNonlinear(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv = FHEConv2d(1, 2, kernel_size=3, padding=1)
        self.act = FHENonlinear(
            cubic_gate,
            depth=3,
            name="cubic_gate",
            implementation={"kind": "polynomial", "degree": 3},
            evaluator="horner",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class TinyLinearNonlinear(FHEModel):
    def __init__(self):
        super().__init__()
        self.fc = FHELinear(4, 4)
        self.act = FHENonlinear(
            cubic_gate,
            depth=3,
            name="cubic_gate",
            implementation={"kind": "polynomial", "degree": 3},
            evaluator="horner",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.fc(x))


class TinyConvFlattenLinear(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv = FHEConv2d(1, 2, kernel_size=3, padding=1)
        self.fc = FHELinear(2 * 4 * 4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc(x)


class TinyNonlinear(FHEModel):
    def __init__(self):
        super().__init__()
        self.act = FHENonlinear(
            cubic_gate,
            depth=3,
            name="cubic_gate",
            implementation={"kind": "polynomial", "degree": 3},
            evaluator="horner",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x)


class TinyAvgPool(FHEModel):
    def __init__(self):
        super().__init__()
        self.pool = FHEAvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


class TinyDoubleNonlinear(FHEModel):
    def __init__(self):
        super().__init__()
        self.act1 = FHENonlinear(
            cubic_gate,
            depth=3,
            name="cubic_gate",
            implementation={"kind": "polynomial", "degree": 3},
            evaluator="horner",
        )
        self.act2 = FHENonlinear(
            cubic_gate,
            depth=3,
            name="cubic_gate",
            implementation={"kind": "polynomial", "degree": 3},
            evaluator="horner",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act2(self.act1(x))


class TinyResidualBootstrap(FHEModel):
    def __init__(self):
        super().__init__()
        self.main = FHENonlinear(
            cubic_gate,
            depth=3,
            name="cubic_gate",
            implementation={"kind": "polynomial", "degree": 3},
            evaluator="horner",
        )
        self.tail = FHENonlinear(
            cubic_gate,
            depth=3,
            name="cubic_gate",
            implementation={"kind": "polynomial", "degree": 3},
            evaluator="horner",
        )
        self.add = FHEAdd()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.main(x)
        y = self.add(y, x)
        return self.tail(y)


class SimpleNet(FHEModel):
    def __init__(self):
        super().__init__()
        self.fc = FHELinear(2, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)
