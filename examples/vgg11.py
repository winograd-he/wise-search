#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 vgg11.py
# dir  := /home/jyh/project/wise-iccad/examples/
# kid  :=

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from wise import Backend, FHEAvgPool2d, FHEConv2d, FHELinear, FHEModel, FHENonlinear


def silu_fn(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class VGG11(FHEModel):
    """
    Standard ImageNet VGG-11 topology with SiLU in place of ReLU.

    Layout:
    - block1: conv64 -> pool
    - block2: conv128 -> pool
    - block3: conv256 -> conv256 -> pool
    - block4: conv512 -> conv512 -> pool
    - block5: conv512 -> conv512 -> pool
    - classifier: 25088 -> 4096 -> 4096 -> 1000
    """

    def __init__(self, *, num_classes: int = 1000, silu_depth: int = 7) -> None:
        super().__init__()

        self.features = nn.Sequential(
            FHEConv2d(3, 64, kernel_size=3, stride=1, padding=1),
            FHENonlinear(silu_fn, depth=silu_depth, name="silu1_1", fit_grid_size=16385),
            FHEAvgPool2d(kernel_size=2, stride=2),

            FHEConv2d(64, 128, kernel_size=3, stride=1, padding=1),
            FHENonlinear(silu_fn, depth=silu_depth, name="silu2_1", fit_grid_size=16385),
            FHEAvgPool2d(kernel_size=2, stride=2),

            FHEConv2d(128, 256, kernel_size=3, stride=1, padding=1),
            FHENonlinear(silu_fn, depth=silu_depth, name="silu3_1", fit_grid_size=16385),
            FHEConv2d(256, 256, kernel_size=3, stride=1, padding=1),
            FHENonlinear(silu_fn, depth=silu_depth, name="silu3_2", fit_grid_size=16385),
            FHEAvgPool2d(kernel_size=2, stride=2),

            FHEConv2d(256, 512, kernel_size=3, stride=1, padding=1),
            FHENonlinear(silu_fn, depth=silu_depth, name="silu4_1", fit_grid_size=16385),
            FHEConv2d(512, 512, kernel_size=3, stride=1, padding=1),
            FHENonlinear(silu_fn, depth=silu_depth, name="silu4_2", fit_grid_size=16385),
            FHEAvgPool2d(kernel_size=2, stride=2),

            FHEConv2d(512, 512, kernel_size=3, stride=1, padding=1),
            FHENonlinear(silu_fn, depth=silu_depth, name="silu5_1", fit_grid_size=16385),
            FHEConv2d(512, 512, kernel_size=3, stride=1, padding=1),
            FHENonlinear(silu_fn, depth=silu_depth, name="silu5_2", fit_grid_size=16385),
            FHEAvgPool2d(kernel_size=2, stride=2),
        )

        self.fc1 = FHELinear(512 * 7 * 7, 4096)
        self.act_fc1 = FHENonlinear(silu_fn, depth=silu_depth, name="silu_fc1", fit_grid_size=16385)
        self.fc2 = FHELinear(4096, 4096)
        self.act_fc2 = FHENonlinear(silu_fn, depth=silu_depth, name="silu_fc2", fit_grid_size=16385)
        self.fc3 = FHELinear(4096, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        x = self.fc1(x)
        x = self.act_fc1(x)
        x = self.fc2(x)
        x = self.act_fc2(x)
        x = self.fc3(x)
        return x


def main() -> None:
    backend = Backend.LATTIGO
    batch_size = 1
    image_size = 224
    config_path = "../config/bootstrap-9.yml"
    artifact_dir = Path("../compilation-artifacts/vgg11/")
    silu_depth = 7

    model = VGG11(silu_depth=silu_depth).eval().double()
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
    with open("vgg11.dot", "w") as f:
        f.write(cfg.dump_graphviz())


if __name__ == "__main__":
    main()
