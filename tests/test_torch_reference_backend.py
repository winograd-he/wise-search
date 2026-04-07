import unittest
from pathlib import Path
import sys

import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tests.models import (
    TinyAvgPool,
    TinyConvBatchNorm,
    TinyConvFlattenLinear,
    TinyConvLinear,
    TinyNonlinear,
    TinyConvResidual,
    TinySharedConvBatchNorm,
    TinyMLPResidual,
)
from wise import Backend, compile_model


class TorchReferenceBackendTests(unittest.TestCase):
    def _compiled_reference(self, model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model.double()(x.double())

    def test_linear_add_pipeline_matches_torch(self):
        torch.manual_seed(0)
        model = TinyMLPResidual().eval()
        x = torch.randn(2, 8)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ref = self._compiled_reference(model, x)
        got = compiled(x)

        self.assertTrue(torch.allclose(ref, got))

    def test_conv_linear_pipeline_matches_torch_without_explicit_flatten(self):
        torch.manual_seed(0)
        model = TinyConvLinear().eval()
        x = torch.randn(2, 1, 4, 4)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ref = self._compiled_reference(model, x)
        got = compiled(x)

        self.assertTrue(torch.allclose(ref, got))

    def test_batch_preserving_flatten_before_linear_matches_torch(self):
        torch.manual_seed(0)
        model = TinyConvFlattenLinear().eval()
        x = torch.randn(2, 1, 4, 4)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ref = self._compiled_reference(model, x)
        got = compiled(x)

        self.assertTrue(torch.allclose(ref, got))

    def test_nonlinear_pipeline_matches_torch(self):
        torch.manual_seed(0)
        model = TinyNonlinear().eval()
        x = torch.randn(2, 1, 4, 4)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ref = self._compiled_reference(model, x)
        got = compiled(x)

        self.assertTrue(torch.allclose(ref, got))

    def test_avgpool_pipeline_matches_torch(self):
        torch.manual_seed(0)
        model = TinyAvgPool().eval()
        x = torch.randn(2, 1, 4, 4)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ref = self._compiled_reference(model, x)
        got = compiled(x)

        self.assertTrue(torch.allclose(ref, got))

    def test_conv_pipeline_matches_torch(self):
        torch.manual_seed(0)
        model = TinyConvResidual().eval()
        x = torch.randn(1, 1, 4, 4)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ref = self._compiled_reference(model, x)
        got = compiled(x)

        self.assertTrue(torch.allclose(ref, got))

    def test_conv_batchnorm_pipeline_matches_torch(self):
        torch.manual_seed(0)
        model = TinyConvBatchNorm().eval()
        x = torch.randn(1, 2, 4, 4)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ref = self._compiled_reference(model, x)
        got = compiled(x)

        self.assertTrue(torch.allclose(ref, got))

    def test_shared_conv_batchnorm_pipeline_matches_torch(self):
        torch.manual_seed(0)
        model = TinySharedConvBatchNorm().eval()
        x = torch.randn(1, 2, 4, 4)

        with torch.no_grad():
            model.bn.weight.copy_(torch.tensor([1.5, -0.75]))
            model.bn.bias.copy_(torch.tensor([0.25, -1.0]))
            model.bn.running_mean.copy_(torch.tensor([0.5, -0.25]))
            model.bn.running_var.copy_(torch.tensor([0.75, 2.5]))

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ref = self._compiled_reference(model, x)
        got = compiled(x)

        self.assertTrue(torch.allclose(ref, got))
