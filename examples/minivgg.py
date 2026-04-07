#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := time python3 cifar-10.py
# dir  := /home/jyh/project/wise-iccad/examples/
# kid  :=

import torch

from wise import Backend
from wise import FHEAdd, FHEConv2d, FHELinear, FHEModel, FHEBatchNorm2d, FHENonlinear, FHEAvgPool2d, FHEPoly
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class MiniVGG(FHEModel):
    def __init__(self):
        super().__init__()
        self.conv1 = FHEConv2d(in_channels=3, out_channels=32, stride=1, kernel_size=3, padding=1)
        self.act1 = FHEPoly(coeffs=[0.0, 0.0, 1.0]) # y = x * x
        self.pool1 = FHEAvgPool2d(kernel_size=2, stride=2)

        self.conv2 = FHEConv2d(in_channels=32, out_channels=64, stride=1, kernel_size=3, padding=1)
        self.act2 = FHEPoly(coeffs=[0.0, 0.0, 1.0]) # y = x * x
        self.pool2 = FHEAvgPool2d(kernel_size=2, stride=2)

        self.conv3 = FHEConv2d(in_channels=64, out_channels=128, stride=1, kernel_size=3, padding=1)
        self.act3 = FHEPoly(coeffs=[0.0, 0.0, 1.0]) # y = x * x
        self.pool3 = FHEAvgPool2d(kernel_size=7, stride=7)

        self.fc = FHELinear(in_features=128, out_features=10)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.act1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.act2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.act3(x)
        x = self.pool3(x)

        x = self.fc(x)
        return x

def fhe_error_metrics(y_clear, y_he):
    y_clear = y_clear.detach().double()
    y_he = y_he.detach().double()

    abs_err = (y_he - y_clear).abs()

    rms = torch.sqrt(torch.mean(y_clear ** 2))
    tau = max(rms.item() * 1e-6, 1e-12)

    denom = torch.maximum(y_clear.abs(), torch.tensor(tau, dtype=y_clear.dtype, device=y_clear.device))
    rel_err = abs_err / denom

    bit_precision = -torch.log2(rel_err.clamp_min(1e-300))

    return {
        "mae": abs_err.mean().item(),
        "max_abs_err": abs_err.max().item(),
        "mean_rel_err": rel_err.mean().item(),
        "median_rel_err": rel_err.median().item(),
        "median_bits": bit_precision.median().item(),
        "mean_bits": bit_precision.mean().item(),
        "p5_bits": torch.quantile(bit_precision.flatten(), 0.05).item(),
        "min_bits": bit_precision.min().item(),
    }

def main() -> None:
    config_path = "../config/cifar-10.yml"
    artifact_dir = "../compilation-artifacts/minivgg"
    batch_size = 16

    model = MiniVGG().eval().double()
    x = torch.randn(batch_size, 3, 28, 28).double()
    # state_dict = torch.load("../workloads/mnist/mnist.pth")
    # model.load_state_dict(state_dict, strict=True)

    # batch_size = 64

    # transform = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Lambda(lambda x: x.to(torch.float64)),
    #     transforms.Normalize((0.1307,), (0.3081,))
    # ])

    # # Download and load the test data
    # test_dataset = datasets.MNIST(root='../data',
    #                             train=False,
    #                             transform=transform,
    #                             download=True
    # )

    # test_loader = DataLoader(dataset=test_dataset,
    #                         batch_size=batch_size,
    #                         shuffle=False,
    #                         drop_last=True
    # )

    # all_testdata = torch.stack([test_dataset[i][0] for i in range(len(test_dataset))])[:100, :, :, :]
    cfg = model.compile(x, batch_size=batch_size, backend=Backend.LATTIGO, config_path=config_path, artifact_dir=artifact_dir)
    with open("mnist.dot", "w") as f:
        f.write(cfg.dump_graphviz())
    exit(0)

    label_truth = torch.tensor([])
    y_clear = torch.tensor([])
    y_he = torch.tensor([])

    for i, (images, labels) in enumerate(test_loader):
        print(f"Processing batch {i+1}/{len(test_loader)}")
        y_pred = model.run(images, backend=Backend.LATTIGO, config_path=config_path, artifact_dir=artifact_dir)
        y_pred = y_pred.reshape(batch_size, 10)

        y_pred_clear = model(images)

        label_truth = torch.cat((label_truth, labels.cpu()), dim=0)
        y_clear = torch.cat((y_clear, y_pred_clear.cpu().detach()), dim=0)
        y_he = torch.cat((y_he, y_pred.cpu().detach()), dim=0)
        # only process one batch for demonstration
        break

    label_clear = y_clear.argmax(dim=1)
    label_he = y_he.argmax(dim=1)

    acc_clear = (label_clear == label_truth).float().mean()
    acc_he = (label_he == label_truth).float().mean()
    print(f"Clear Accuracy: {acc_clear:.4f}")
    print(f"HE Accuracy: {acc_he:.4f}")
    print(fhe_error_metrics(y_clear, y_he))

if __name__ == "__main__":
    main()
