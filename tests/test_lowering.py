import unittest
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tests.models import (
    SimpleNet,
    TinyAvgPool,
    TinyConvBatchNorm,
    TinyConvFlattenLinear,
    TinyNonlinear,
    TinySharedConvBatchNorm,
)
from wise import FHELinear, FHEModel, FHEPoly, FHENonlinear
from wise.errors import UnsupportedOpError
from wise.frontend import analyze_graph, trace_model
from wise.ir import IRGraph, IRNode, lower_to_ir
from wise.ir.lowering import _canonicalize_bias_nodes


class BadFlattenNet(FHEModel):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2 * 4 * 4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten())


class LoweringTests(unittest.TestCase):
    def test_simple_net_lowers_to_expected_ir(self):
        model = SimpleNet().eval()
        x = torch.tensor([[1.0, 2.0]])

        gm = trace_model(model)
        analyze_graph(gm, x)
        ir = lower_to_ir(gm)

        self.assertEqual([node.kind for node in ir.nodes], ["input", "linear"])
        self.assertEqual(ir.outputs, ["fc"])
        self.assertEqual(ir.nodes[1].meta["shape"], (1, 1))

    def test_batch_preserving_flatten_before_linear_is_erased(self):
        model = TinyConvFlattenLinear().eval()
        x = torch.randn(1, 1, 4, 4)

        gm = trace_model(model)
        analyze_graph(gm, x)
        ir = lower_to_ir(gm)

        self.assertEqual(
            [node.kind for node in ir.nodes],
            ["input", "conv2d", "bias_add", "linear", "bias_add"],
        )
        self.assertEqual(ir.nodes[3].inputs, ["conv"])
        self.assertEqual(ir.nodes[4].inputs, ["fc__core"])
        self.assertEqual(ir.outputs, ["fc"])

    def test_flatten_over_batch_dimension_is_rejected(self):
        model = BadFlattenNet().eval()
        x = torch.randn(1, 2, 4, 4)

        gm = trace_model(model)
        analyze_graph(gm, x)

        with self.assertRaises(UnsupportedOpError):
            lower_to_ir(gm)

    def test_nonlinear_lowers_with_metadata(self):
        model = TinyNonlinear().eval()
        x = torch.randn(1, 1, 4, 4)

        gm = trace_model(model)
        analyze_graph(gm, x)
        ir = lower_to_ir(gm)

        self.assertEqual([node.kind for node in ir.nodes], ["input", "nonlinear"])
        nonlinear = ir.nodes[1]
        self.assertEqual(nonlinear.attrs["function_name"], "cubic_gate")
        self.assertEqual(nonlinear.attrs["depth"], 3)
        self.assertEqual(nonlinear.attrs["implementation"], {"kind": "polynomial", "degree": 3})
        self.assertEqual(nonlinear.attrs["fit_options"], {})
        self.assertEqual(nonlinear.attrs["options"], {"evaluator": "horner"})
        self.assertTrue(callable(nonlinear.attrs["function"]))

    def test_nonlinear_lowers_with_explicit_fit_options(self):
        class TunedNonlinearNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.act = FHENonlinear(
                    torch.tanh,
                    depth=3,
                    name="tanh",
                    fit_backend="highprec",
                    fit_grid_size=65,
                    fit_trim_tol="1e-20",
                    fit_dps=90,
                    evaluator="horner",
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.act(x)

        model = TunedNonlinearNet().eval()
        x = torch.randn(1, 1, 4, 4)

        gm = trace_model(model)
        analyze_graph(gm, x)
        ir = lower_to_ir(gm)

        nonlinear = ir.nodes[1]
        self.assertEqual(
            nonlinear.attrs["fit_options"],
            {
                "fit_backend": "highprec",
                "fit_grid_size": 65,
                "fit_trim_tol": "1e-20",
                "fit_dps": 90,
            },
        )
        self.assertEqual(nonlinear.attrs["options"], {"evaluator": "horner"})

    def test_poly_lowers_with_expected_degree_and_depth(self):
        class PolyNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.poly = FHEPoly([2.0, 0.0, 1.0, 0.0, 0.0], name="poly")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.poly(x)

        model = PolyNet().eval()
        x = torch.randn(1, 1, 4, 4)

        gm = trace_model(model)
        analyze_graph(gm, x)
        ir = lower_to_ir(gm)

        self.assertEqual([node.kind for node in ir.nodes], ["input", "poly"])
        poly = ir.nodes[1]
        self.assertEqual(poly.attrs["function_name"], "poly")
        self.assertEqual(poly.attrs["coeffs"], [2.0, 0.0, 1.0])
        self.assertEqual(poly.attrs["degree"], 2)
        self.assertEqual(poly.attrs["depth"], 1)

    def test_poly_depth_rule_distinguishes_monic_and_non_monic_leading_coeffs(self):
        monic = FHEPoly([0.0, 0.0, 1.0 + 5e-13], name="monicish")
        non_monic = FHEPoly([0.0, 0.0, 1.1], name="non_monic")

        self.assertEqual(monic.degree, 2)
        self.assertEqual(monic.depth, 1)
        self.assertEqual(non_monic.degree, 2)
        self.assertEqual(non_monic.depth, 2)

    def test_poly_depth_rule_clamps_constant_monic_to_zero(self):
        constant_one = FHEPoly([1.0, 0.0, 0.0], name="constant_one")

        self.assertEqual(constant_one.coeffs, [1.0])
        self.assertEqual(constant_one.degree, 0)
        self.assertEqual(constant_one.depth, 0)

    def test_avgpool_lowers_to_expected_ir(self):
        model = TinyAvgPool().eval()
        x = torch.randn(1, 1, 4, 4)

        gm = trace_model(model)
        analyze_graph(gm, x)
        ir = lower_to_ir(gm)

        self.assertEqual([node.kind for node in ir.nodes], ["input", "avgpool2d"])
        self.assertEqual(ir.outputs, ["pool"])
        self.assertEqual(ir.nodes[1].attrs["kernel_size"], (2, 2))
        self.assertEqual(ir.nodes[1].attrs["stride"], (2, 2))

    def test_batchnorm_after_conv_lowers_to_scaled_conv_plus_bias_add(self):
        model = TinyConvBatchNorm().eval()
        x = torch.randn(1, 2, 4, 4)

        with torch.no_grad():
            model.conv.weight.copy_(
                torch.tensor(
                    [
                        [
                            [[1.0, -0.5, 0.25], [0.0, 0.5, 1.5], [-1.0, 0.75, 0.5]],
                            [[0.5, 0.25, -0.25], [1.0, -1.0, 0.0], [0.5, 0.5, -0.5]],
                        ],
                        [
                            [[-0.5, 0.5, 1.0], [0.25, -0.75, 0.5], [1.25, 0.0, -1.0]],
                            [[0.0, -0.5, 0.5], [1.0, 0.25, -0.25], [-0.75, 0.5, 0.75]],
                        ],
                    ]
                )
            )
            model.conv.bias.copy_(torch.tensor([0.75, -1.25]))
            model.bn.weight.copy_(torch.tensor([2.0, -3.0]))
            model.bn.bias.copy_(torch.tensor([0.25, 1.5]))
            model.bn.running_mean.copy_(torch.tensor([1.0, -0.5]))
            model.bn.running_var.copy_(torch.tensor([4.0, 9.0]))

        conv_weight = model.conv.weight.detach().clone()
        conv_bias = model.conv.bias.detach().clone()
        bn_weight = model.bn.weight.detach().clone()
        bn_bias = model.bn.bias.detach().clone()
        running_mean = model.bn.running_mean.detach().clone()
        running_var = model.bn.running_var.detach().clone()
        eps = model.bn.eps

        gm = trace_model(model)
        analyze_graph(gm, x)
        ir = lower_to_ir(gm)

        self.assertEqual([node.kind for node in ir.nodes], ["input", "conv2d", "bias_add"])
        conv = ir.nodes[1]
        bias_add = ir.nodes[2]
        self.assertEqual(conv.attrs["bias"], None)
        self.assertEqual(bias_add.inputs, ["conv"])
        self.assertEqual(ir.outputs, ["bn"])

        scale = bn_weight / torch.sqrt(running_var + eps)
        shift = bn_bias - running_mean * scale
        expected_weight = conv_weight * scale.reshape(-1, 1, 1, 1)
        expected_bias = conv_bias * scale + shift

        self.assertTrue(torch.allclose(conv.attrs["weight"], expected_weight))
        self.assertTrue(torch.allclose(bias_add.attrs["bias"], expected_bias))

        with torch.no_grad():
            expected_conv = F.conv2d(
                x,
                expected_weight,
                None,
                stride=model.conv.stride,
                padding=model.conv.padding,
                dilation=model.conv.dilation,
                groups=model.conv.groups,
            )
            expected_bn = model(x)

        self.assertAlmostEqual(conv.meta["min"], float(expected_conv.min().item()), delta=1e-6)
        self.assertAlmostEqual(conv.meta["max"], float(expected_conv.max().item()), delta=1e-6)
        self.assertAlmostEqual(bias_add.meta["min"], float(expected_bn.min().item()), delta=1e-6)
        self.assertAlmostEqual(bias_add.meta["max"], float(expected_bn.max().item()), delta=1e-6)

    def test_batchnorm_is_not_folded_when_predecessor_output_is_shared(self):
        model = TinySharedConvBatchNorm().eval()
        x = torch.randn(1, 2, 4, 4)

        gm = trace_model(model)
        analyze_graph(gm, x)
        ir = lower_to_ir(gm)

        self.assertEqual(
            [node.kind for node in ir.nodes],
            ["input", "conv2d", "bias_add", "batchnorm2d", "add"],
        )

    def test_consecutive_bias_add_nodes_are_merged(self):
        graph = IRGraph(
            nodes=[
                IRNode(name="x", kind="input"),
                IRNode(
                    name="fc",
                    kind="linear",
                    inputs=["x"],
                    attrs={
                        "weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                        "bias": None,
                        "in_features": 2,
                        "out_features": 2,
                    },
                ),
                IRNode(
                    name="fc_bias",
                    kind="bias_add",
                    inputs=["fc"],
                    attrs={"bias": torch.tensor([1.0, -2.0])},
                ),
                IRNode(
                    name="fc_bias_2",
                    kind="bias_add",
                    inputs=["fc_bias"],
                    attrs={"bias": torch.tensor([0.5, 0.25])},
                ),
            ],
            outputs=["fc_bias_2"],
        )

        canonical = _canonicalize_bias_nodes(graph)

        self.assertEqual([node.kind for node in canonical.nodes], ["input", "linear", "bias_add"])
        self.assertEqual(canonical.outputs, ["fc_bias"])
        self.assertTrue(
            torch.allclose(
                canonical.nodes[-1].attrs["bias"],
                torch.tensor([1.5, -1.75]),
            )
        )
