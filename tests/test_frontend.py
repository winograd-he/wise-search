import unittest
import math
import pickle
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tests.models import (
    cubic_gate,
    SimpleNet,
    TinyAvgPool,
    TinyConvNonlinear,
    TinyConvFlattenLinear,
    TinyConvLinear,
    TinyDoubleNonlinear,
    TinyLinearNonlinear,
    TinyNonlinear,
    TinyResidualBootstrap,
)
from wise import (
    Backend,
    FHEAdd,
    FHEAvgPool2d,
    FHEBatchNorm2d,
    FHEConv2d,
    FHELinear,
    FHEModel,
    FHEPoly,
    FHENonlinear,
    RangeNormalizationConfig,
    compile_model,
    get_range_normalization_config,
    reset_range_normalization_config,
    set_range_normalization_config,
)
from wise.backends.torch_ref import TorchReferenceBackend
from wise.errors import BackendNotImplementedError
from wise.he_config import load_he_config
from wise.frontend.nn import (
    _is_zero_cost_avgpool_pair,
    _layout_search_effective_cost,
    _layout_search_prefers,
    _node_layouts,
    _node_layouts_orion,
    _normalize_he_value_ranges,
    applicable_conv2d_methods,
)
from wise.frontend.utils import convert_from_bchw, convert_to_bchw
from wise.ir import DiagMethod, Layout, rust_bindings_available


class FrontendTests(unittest.TestCase):
    def tearDown(self):
        reset_range_normalization_config()

    def _write_level_planning_config(
        self,
        directory: str,
        *,
        filename: str,
        logq_len: int,
        with_bootstrap: bool,
        ring_type: str = "standard",
    ) -> Path:
        if logq_len < 2:
            raise ValueError("logq_len must be at least 2")

        max_level = logq_len - 1
        lines = [
            f'name: "{filename}"',
            "ckks_params:",
            "  LogN: 5",
            f"  LogQ: [{', '.join(['40'] * logq_len)}]",
            f"  RingType: {ring_type}",
        ]
        if with_bootstrap:
            lines.extend(
                [
                    "boot_params:",
                    "  LogSlots: 4",
                ]
            )
        lines.append("benchmark:")
        if with_bootstrap:
            lines.append("  bootstrap: 1000")
        lines.append("  cmult:")
        for level in range(1, max_level + 1):
            lines.append(f"    {level}: {8 + 2 * level}")
        lines.append("  pmult:")
        for level in range(1, max_level + 1):
            lines.append(f"    {level}: {4 + level}")
        lines.append("  rot:")
        for level in range(1, max_level + 1):
            lines.append(f"    {level}: 1")
        lines.append("  cadd:")
        for level in range(max_level + 1):
            lines.append(f"    {level}: 1")
        lines.append("  padd:")
        for level in range(max_level + 1):
            lines.append(f"    {level}: 1")

        path = Path(directory) / filename
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def _write_small_bootstrap_config(self, directory: str) -> Path:
        return self._write_level_planning_config(
            directory,
            filename="bootstrap-small.yml",
            logq_len=5,
            with_bootstrap=True,
        )

    def _write_small_no_bootstrap_config(self, directory: str, *, logq_len: int) -> Path:
        return self._write_level_planning_config(
            directory,
            filename=f"no-bootstrap-{logq_len}.yml",
            logq_len=logq_len,
            with_bootstrap=False,
        )

    def test_fhe_model_run_uses_torch_eager_path(self):
        model = SimpleNet().eval()
        with torch.no_grad():
            model.fc.weight.copy_(torch.tensor([[3.0, 4.0]]))

        got = model.run(torch.tensor([[1.0, 2.0]]), backend=Backend.TORCH)
        self.assertTrue(torch.equal(got, torch.tensor([[11.0]])))

    def test_non_torch_backend_is_stubbed_for_now(self):
        model = SimpleNet().eval()
        compiled = model.compile(
            torch.tensor([[1.0, 2.0]]),
            backend=Backend.OPENFHE,
            n_slots=128,
        )

        with self.assertRaises(BackendNotImplementedError):
            compiled(torch.tensor([[1.0, 2.0]]))

    def test_nonlinear_model_compiles_for_non_torch_backend(self):
        model = TinyNonlinear().eval()
        compiled = model.compile(
            torch.randn(1, 1, 4, 4),
            backend=Backend.OPENFHE,
            n_slots=128,
        )

        self.assertEqual([node.kind for node in compiled.ir.nodes], ["input", "nonlinear"])
        self.assertEqual(compiled.ir.nodes[1].attrs["depth"], 3)
        self.assertIn(compiled.search_variant, {"original", "pow2_pad_non_fc"})
        self.assertIsNotNone(compiled.layout_search_cost)

    def test_debug_compile_rebinds_runner_to_selected_ir(self):
        model = TinyNonlinear().eval()
        compiled = model.compile(
            torch.randn(1, 1, 4, 4),
            backend=Backend.DEBUG,
            n_slots=128,
        )

        self.assertIs(compiled.runner.ir, compiled.ir)

    def test_debug_compile_preserves_semantics_when_first_nonlinear_input_is_scaled(self):
        model = TinyNonlinear().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])

        with tempfile.TemporaryDirectory() as artifact_dir:
            compiled = model.compile(
                x,
                backend=Backend.DEBUG,
                n_slots=128,
                artifact_dir=artifact_dir,
            )

            with torch.no_grad():
                ref = model.double()(x.double())
                got = compiled(x)

            self.assertTrue(torch.allclose(ref, got))
            self.assertEqual(float(compiled.ir.nodes[0].attrs["fhe_scale"]), 1.0)
            approx = compiled.ir.nodes[1].attrs["approximation"]
            self.assertEqual(approx["change_of_basis_depth"], 1)
            self.assertAlmostEqual(approx["interval"][0], float(x.min().item()))
            self.assertAlmostEqual(approx["interval"][1], float(x.max().item()))

    def test_he_range_normalization_absorbs_affine_into_linear_nonlinear_graph(self):
        torch.manual_seed(0)
        model = TinyLinearNonlinear().eval()
        with torch.no_grad():
            model.fc.weight.zero_()
            model.fc.weight.copy_(torch.eye(4, dtype=torch.float64))
            model.fc.bias.fill_(3.0)
        x = torch.tensor(
            [
                [2.0, 3.0, 4.0, 5.0],
                [2.5, 3.5, 4.5, 5.5],
            ],
            dtype=torch.float32,
        )
        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        ir = _normalize_he_value_ranges(deepcopy(compiled.ir))
        runner = TorchReferenceBackend(ir)

        with torch.no_grad():
            ref = model.double()(x.double())
            got = runner(x)

        self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))
        self.assertEqual(float(ir.nodes[0].attrs["fhe_scale"]), 1.0)
        self.assertEqual(float(ir.nodes[0].meta["fhe_value_scale"]), 1.0)
        self.assertFalse(bool(ir.nodes[0].meta["fhe_range_normalized"]))
        original_linear = next(node for node in compiled.ir.nodes if node.kind == "linear")
        normalized_linear = next(node for node in ir.nodes if node.kind == "linear")
        self.assertFalse(torch.allclose(normalized_linear.attrs["weight"], original_linear.attrs["weight"]))
        original_pre_nonlinear = next(node for node in compiled.ir.nodes if node.kind == "bias_add")
        pre_nonlinear = next(node for node in ir.nodes if node.kind == "bias_add")
        self.assertGreaterEqual(float(pre_nonlinear.meta["min"]), -1.0 - 1e-9)
        self.assertLessEqual(float(pre_nonlinear.meta["max"]), 1.0 + 1e-9)
        self.assertFalse(torch.allclose(pre_nonlinear.attrs["bias"], original_pre_nonlinear.attrs["bias"]))
        nonlinear = next(node for node in ir.nodes if node.kind == "nonlinear")
        self.assertNotEqual(float(nonlinear.attrs["fhe_input_scale"]), 1.0)
        self.assertNotEqual(float(nonlinear.attrs["fhe_input_shift"]), 0.0)
        self.assertEqual(float(nonlinear.attrs["fhe_output_scale"]), 1.0)
        self.assertEqual([float(v) for v in nonlinear.attrs["fhe_fit_interval"]], [-1.0, 1.0])

    def test_he_range_normalization_handles_conv_path_and_residual_fallback(self):
        torch.manual_seed(0)
        conv_model = TinyConvNonlinear().eval()
        with torch.no_grad():
            conv_model.conv.weight.fill_(0.25)
            conv_model.conv.bias.fill_(2.0)
        x = torch.ones(1, 1, 4, 4) * 3.0
        conv_compiled = compile_model(conv_model, example_inputs=(x,), backend=Backend.TORCH)
        conv_ir = _normalize_he_value_ranges(deepcopy(conv_compiled.ir))

        with torch.no_grad():
            conv_ref = conv_model.double()(x.double())
            conv_got = TorchReferenceBackend(conv_ir)(x)

        self.assertTrue(torch.allclose(conv_ref, conv_got, atol=1e-5, rtol=1e-5))
        self.assertEqual(float(conv_ir.nodes[0].attrs["fhe_scale"]), 1.0)
        original_conv = next(node for node in conv_compiled.ir.nodes if node.kind == "conv2d")
        normalized_conv = next(node for node in conv_ir.nodes if node.kind == "conv2d")
        self.assertFalse(torch.allclose(normalized_conv.attrs["weight"], original_conv.attrs["weight"]))
        original_conv_pre_nonlinear = next(node for node in conv_compiled.ir.nodes if node.kind == "bias_add")
        conv_pre_nonlinear = next(node for node in conv_ir.nodes if node.kind == "bias_add")
        self.assertGreaterEqual(float(conv_pre_nonlinear.meta["min"]), -1.0 - 1e-9)
        self.assertLessEqual(float(conv_pre_nonlinear.meta["max"]), 1.0 + 1e-9)
        self.assertFalse(torch.allclose(conv_pre_nonlinear.attrs["bias"], original_conv_pre_nonlinear.attrs["bias"]))
        conv_nonlinear = next(node for node in conv_ir.nodes if node.kind == "nonlinear")
        self.assertEqual([float(v) for v in conv_nonlinear.attrs["fhe_fit_interval"]], [-1.0, 1.0])

        residual_model = TinyResidualBootstrap().eval()
        residual_compiled = compile_model(residual_model, example_inputs=(x,), backend=Backend.TORCH)
        residual_ir = _normalize_he_value_ranges(deepcopy(residual_compiled.ir))

        with torch.no_grad():
            residual_ref = residual_model.double()(x.double())
            residual_got = TorchReferenceBackend(residual_ir)(x)

        self.assertTrue(torch.allclose(residual_ref, residual_got, atol=1e-5, rtol=1e-5))
        self.assertEqual(float(residual_ir.nodes[0].attrs["fhe_scale"]), 1.0)
        residual_nonlinear = next(node for node in residual_ir.nodes if node.kind == "nonlinear")
        self.assertEqual(float(residual_nonlinear.attrs["fhe_input_scale"]), 1.0)
        self.assertEqual(float(residual_nonlinear.attrs["fhe_input_shift"]), 0.0)
        original_residual_input = residual_compiled.ir.nodes[0]
        self.assertEqual(
            [float(v) for v in residual_nonlinear.attrs["fhe_fit_interval"]],
            [float(original_residual_input.meta["min"]), float(original_residual_input.meta["max"])],
        )
        add_node = next(node for node in residual_ir.nodes if node.kind == "add")
        original_add_node = next(node for node in residual_compiled.ir.nodes if node.kind == "add")
        self.assertAlmostEqual(add_node.meta["max"], original_add_node.meta["max"])

    def test_he_range_normalization_makes_poly_monic_when_downstream_affine_exists(self):
        class PolyScaleNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.fc1 = FHELinear(in_features=4, out_features=4, bias=False)
                self.poly = FHEPoly([0.0, 2.0, 4.0], name="poly")
                self.fc2 = FHELinear(in_features=4, out_features=1, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc2(self.poly(self.fc1(x)))

        model = PolyScaleNet().eval()
        with torch.no_grad():
            model.fc1.weight.copy_(torch.eye(4, dtype=torch.float64))
            model.fc2.weight.copy_(torch.ones((1, 4), dtype=torch.float64))

        x = torch.tensor(
            [
                [4.0, -3.0, 2.0, -1.0],
                [3.5, -2.5, 1.5, -0.5],
            ],
            dtype=torch.float32,
        )
        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)
        ir = _normalize_he_value_ranges(deepcopy(compiled.ir))
        runner = TorchReferenceBackend(ir)

        poly = next(node for node in ir.nodes if node.kind == "poly")
        self.assertEqual(poly.attrs["depth"], 1)
        self.assertEqual(poly.attrs["coeffs"], [0.0, 0.5, 1.0])
        self.assertEqual(float(poly.meta["fhe_value_scale"]), 0.25)
        original_fc2 = next(node for node in compiled.ir.nodes if node.name == "fc2")
        normalized_fc2 = next(node for node in ir.nodes if node.name == "fc2")
        self.assertTrue(torch.allclose(normalized_fc2.attrs["weight"], original_fc2.attrs["weight"] * 4.0))

        with torch.no_grad():
            ref = model.double()(x.double())
            got = runner(x)

        self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))

    def test_range_normalization_config_is_globally_adjustable(self):
        default_cfg = get_range_normalization_config()
        self.assertEqual(default_cfg.lower_quantile, 0.0)
        self.assertEqual(default_cfg.upper_quantile, 1.0)
        self.assertEqual(default_cfg.target_abs_bound, 1.0)

        updated = set_range_normalization_config(
            RangeNormalizationConfig(
                lower_quantile=0.25,
                upper_quantile=0.75,
                target_abs_bound=0.5,
                min_observed_abs_bound=1e-6,
            )
        )
        self.assertEqual(updated.lower_quantile, 0.25)
        self.assertEqual(updated.upper_quantile, 0.75)
        self.assertEqual(updated.target_abs_bound, 0.5)

        current = get_range_normalization_config()
        self.assertEqual(current, updated)

    def test_range_normalization_config_changes_target_interval(self):
        set_range_normalization_config(
            lower_quantile=0.25,
            upper_quantile=0.75,
            target_abs_bound=0.5,
        )

        model = TinyLinearNonlinear().eval()
        with torch.no_grad():
            model.fc.weight.zero_()
            model.fc.weight.copy_(torch.eye(4))
            model.fc.bias.zero_()
        x = torch.tensor(
            [
                [10.0, 10.0, 10.0, 10.0],
                [-10.0, -10.0, -10.0, -10.0],
                [0.25, 0.25, 0.25, 0.25],
                [-0.25, -0.25, -0.25, -0.25],
            ],
            dtype=torch.float32,
        )
        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)
        ir = _normalize_he_value_ranges(deepcopy(compiled.ir))

        pre_nonlinear = next(node for node in ir.nodes if node.kind == "bias_add")
        nonlinear = next(node for node in ir.nodes if node.kind == "nonlinear")
        self.assertLessEqual(float(pre_nonlinear.meta["max"]), 0.5 + 1e-9)
        self.assertGreaterEqual(float(pre_nonlinear.meta["min"]), -0.5 - 1e-9)
        self.assertEqual([float(v) for v in nonlinear.attrs["fhe_fit_interval"]], [-0.5, 0.5])

    def test_compile_promotes_fhe_pipeline_to_float64(self):
        model = TinyLinearNonlinear().eval()
        x = torch.randn(2, 4, dtype=torch.float32)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)

        self.assertEqual(compiled.ir.nodes[0].meta["dtype"], "torch.float64")
        linear = next(node for node in compiled.ir.nodes if node.kind == "linear")
        self.assertEqual(linear.attrs["weight"].dtype, torch.float64)

        with torch.no_grad():
            ref = model.double()(x.double())
            got = compiled(x)

        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))

    def test_debug_compile_respects_explicit_fast_fit_options(self):
        class TunedNonlinearNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.act = FHENonlinear(
                    torch.tanh,
                    depth=3,
                    name="tanh",
                    fit_backend="fast",
                    fit_grid_size=129,
                    fit_trim_tol="1e-12",
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.act(x)

        model = TunedNonlinearNet().eval()
        x = torch.randn(1, 1, 4, 4)

        compiled = model.compile(
            x,
            backend=Backend.DEBUG,
            n_slots=128,
        )
        approx = compiled.ir.nodes[1].attrs["approximation"]

        self.assertEqual(approx["fit_backend"], "fast")
        self.assertEqual(approx["grid_size"], 129)
        self.assertAlmostEqual(approx["trim_tol"], 1e-12, delta=1e-20)
        self.assertEqual(
            approx["fit_options"],
            {
                "fit_backend": "fast",
                "fit_grid_size": 129,
                "fit_trim_tol": "1e-12",
            },
        )

    def test_debug_compile_supports_highprec_fit_backend(self):
        class TunedNonlinearNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.act = FHENonlinear(
                    torch.tanh,
                    depth=3,
                    name="tanh",
                    fit_backend="highprec",
                    fit_grid_size=65,
                    fit_dps=90,
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.act(x)

        model = TunedNonlinearNet().eval()
        x = torch.randn(1, 1, 4, 4)

        compiled = model.compile(
            x,
            backend=Backend.DEBUG,
            n_slots=128,
        )
        approx = compiled.ir.nodes[1].attrs["approximation"]

        self.assertEqual(approx["fit_backend"], "highprec")
        self.assertEqual(approx["grid_size"], 65)
        self.assertEqual(approx["working_dps"], 90)
        self.assertEqual(
            approx["fit_options"],
            {
                "fit_backend": "highprec",
                "fit_grid_size": 65,
                "fit_dps": 90,
            },
        )

        with torch.no_grad():
            ref = model.double()(x.double())
            got = compiled(x)

        self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))

    def test_debug_run_supports_smallnet_residual_winograd_path(self):
        class SmallNetLike(FHEModel):
            def __init__(self):
                super().__init__()
                self.conv1 = FHEConv2d(in_channels=4, out_channels=4, stride=1, kernel_size=3, padding=1)
                self.bn1 = FHEBatchNorm2d(num_features=4)
                self.linear = FHELinear(in_features=4 * 6 * 6, out_features=10, bias=True)
                self.add = FHEAdd()
                self.act1 = FHENonlinear(cubic_gate, depth=7)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                skip = x
                x = self.bn1(self.conv1(x))
                x = self.add(x, skip)
                x = self.linear(x)
                x = self.act1(x)
                return x

        model = SmallNetLike().eval()
        x = torch.randn(1, 4, 6, 6)

        with tempfile.TemporaryDirectory() as artifact_dir:
            compiled = model.compile(
                x,
                backend=Backend.DEBUG,
                n_slots=64,
                artifact_dir=artifact_dir,
            )
            conv = next(node for node in compiled.ir.nodes if node.kind == "conv2d")
            self.assertEqual(conv.best_algorithm[1], DiagMethod.WINOGRAD2233)

            with torch.no_grad():
                ref = model.double()(x.double()).flatten()
                got = compiled(x)

        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))

    def test_debug_run_matches_torch_for_mnist_like_poly_network_with_winograd(self):
        class MnistLike(FHEModel):
            def __init__(self):
                super().__init__()
                self.conv1 = FHEConv2d(in_channels=1, out_channels=32, stride=1, kernel_size=3, padding=1)
                self.act1 = FHEPoly(coeffs=[0.0, 1.0, 1.0], name="act1")
                self.pool1 = FHEAvgPool2d(kernel_size=2, stride=2)
                self.conv2 = FHEConv2d(in_channels=32, out_channels=64, stride=1, kernel_size=3, padding=1)
                self.act2 = FHEPoly(coeffs=[0.0, 1.0, 1.0], name="act2")
                self.pool2 = FHEAvgPool2d(kernel_size=2, stride=2)
                self.fc1 = FHELinear(in_features=64 * 7 * 7, out_features=196, bias=True)
                self.act3 = FHEPoly(coeffs=[0.0, 1.0, 1.0], name="act3")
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

        model = MnistLike().eval()
        x = torch.randn(8, 1, 28, 28)
        config_path = Path(__file__).resolve().parents[1] / "config" / "small.yml"

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                x,
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            winograd_convs = [
                node for node in compiled.ir.nodes
                if node.kind == "conv2d" and node.best_algorithm is not None and node.best_algorithm[1] == DiagMethod.WINOGRAD2233
            ]
            self.assertTrue(winograd_convs)

            with torch.no_grad():
                ref = model.double()(x.double()).flatten()
                debug_got = model.run(
                    x,
                    backend=Backend.DEBUG,
                    config_path=config_path,
                    artifact_dir=artifact_dir,
                )

        self.assertTrue(torch.allclose(ref, debug_got, atol=2e-8, rtol=2e-8))

    def test_debug_run_preserves_float64_precision_for_exact_toeplitz_conv(self):
        class ExactConvNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.conv = FHEConv2d(in_channels=1, out_channels=2, stride=1, kernel_size=3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(x)

        model = ExactConvNet().eval()
        x = torch.randn(1, 1, 4, 4, dtype=torch.float64)

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=4)
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                x,
                backend=Backend.DEBUG,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

            with torch.no_grad():
                ref = model.double()(x).flatten()
                got = model.run(
                    x,
                    backend=Backend.DEBUG,
                    config_path=config_path,
                    artifact_dir=artifact_dir,
                )

        self.assertTrue(torch.allclose(ref, got, atol=1e-12, rtol=1e-12))

    def test_debug_run_chunks_runtime_batch_to_match_compiled_batch_size(self):
        model = TinyConvLinear().eval()
        x = torch.randn(5, 1, 4, 4, dtype=torch.float64)

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=4)
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                x,
                backend=Backend.DEBUG,
                batch_size=2,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

            self.assertEqual(compiled.ir.nodes[0].meta["shape"], (2, 1, 4, 4))

            with torch.no_grad():
                ref = model.double()(x).flatten()
                got = model.run(
                    x,
                    backend=Backend.DEBUG,
                    config_path=config_path,
                    artifact_dir=artifact_dir,
                )

        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))

    def test_poly_pipeline_matches_torch_backend_and_depth_rule(self):
        class PolyNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.poly = FHEPoly([2.3, 4.5, 6.4], name="poly")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.poly(x)

        model = PolyNet().eval()
        x = torch.randn(2, 1, 4, 4)

        compiled = compile_model(model, example_inputs=(x,), backend=Backend.TORCH)
        poly = compiled.ir.nodes[1]
        self.assertEqual(poly.kind, "poly")
        self.assertEqual(poly.attrs["degree"], 2)
        self.assertEqual(poly.attrs["depth"], 2)

        with torch.no_grad():
            ref = model.double()(x.double())
            got = compiled(x)

        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))

    def test_compile_uses_explicit_batch_size_but_preserves_stats_from_example_inputs(self):
        torch.manual_seed(0)
        model = TinyConvFlattenLinear().eval()
        x = torch.linspace(-3.0, 5.0, steps=5 * 1 * 4 * 4, dtype=torch.float64).reshape(5, 1, 4, 4)

        with torch.no_grad():
            ref = model.double()(x)

        compiled = model.compile(
            x,
            backend=Backend.TORCH,
            batch_size=2,
        )

        input_node = compiled.ir.nodes[0]
        conv_node = next(node for node in compiled.ir.nodes if node.kind == "conv2d")
        linear_node = next(node for node in compiled.ir.nodes if node.kind == "linear")
        output_node = compiled.ir.nodes[-1]

        self.assertEqual(input_node.meta["shape"], (2, 1, 4, 4))
        self.assertEqual(conv_node.meta["shape"], (2, 2, 4, 4))
        self.assertEqual(linear_node.meta["shape"], (2, 3))
        self.assertAlmostEqual(float(input_node.meta["min"]), float(x.min().item()))
        self.assertAlmostEqual(float(input_node.meta["max"]), float(x.max().item()))
        self.assertAlmostEqual(float(output_node.meta["min"]), float(ref.min().item()))
        self.assertAlmostEqual(float(output_node.meta["max"]), float(ref.max().item()))

    def test_debug_compile_supports_exact_poly(self):
        class PolyNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.poly = FHEPoly([1.0, -2.0, 0.0, 3.0], name="poly")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.poly(x)

        model = PolyNet().eval()
        x = torch.randn(1, 1, 4, 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            config_dir = tmpdir_path / "config"
            artifact_dir = tmpdir_path / "artifacts"
            config_dir.mkdir()
            artifact_dir.mkdir()
            config_path = config_dir / "debug-poly.yml"
            config_path.write_text(
                "\n".join(
                    [
                        'name: "Debug Poly Test"',
                        "ckks_params:",
                        "  LogN: 8",
                        "  LogQ: [40, 40, 40, 40, 40]",
                        "  RingType: standard",
                    ]
                ),
                encoding="utf-8",
            )

            compiled = model.compile(
                x,
                backend=Backend.DEBUG,
                n_slots=128,
                artifact_dir=artifact_dir,
            )
            poly = compiled.ir.nodes[1]
            self.assertEqual(poly.kind, "poly")
            self.assertEqual(poly.attrs["degree"], 3)
            self.assertEqual(poly.attrs["depth"], 3)

            with torch.no_grad():
                ref = model.double()(x.double())
                got = compiled(x)
                debug_got = model.run(
                    x,
                    backend=Backend.DEBUG,
                    config_path=config_path,
                    artifact_dir=artifact_dir,
                )

        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))
        self.assertTrue(torch.allclose(ref.flatten(), debug_got, atol=1e-10, rtol=1e-10))

    def test_compile_runs_dual_candidate_search_for_non_power_of_two_shapes(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        def square(x: torch.Tensor) -> torch.Tensor:
            return x * x

        class Pow2PaddingNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.conv = FHEConv2d(3, 3, kernel_size=3, padding=1, bias=False)
                self.act = FHENonlinear(square, depth=1, name="square")
                self.fc = FHELinear(3 * 7 * 7, 10, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.conv(x)
                x = self.act(x)
                x = self.fc(x)
                return x

        compiled = Pow2PaddingNet().eval().compile(
            torch.randn(1, 3, 7, 7),
            backend=Backend.OPENFHE,
            n_slots=512,
        )

        self.assertIn(compiled.search_variant, {"original", "pow2_pad_non_fc"})
        self.assertIsNotNone(compiled.layout_search_cost)
        self.assertEqual(compiled.ir.nodes[0].meta["shape"], (1, 3, 7, 7))

    def test_avgpool_compile_picks_zero_cost_layout_pair(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        model = TinyAvgPool().eval()
        compiled = model.compile(
            torch.randn(1, 1, 4, 4),
            backend=Backend.OPENFHE,
            n_slots=128,
        )

        input_layout, input_method = compiled.ir.nodes[0].best_algorithm
        pool_layout, pool_method = compiled.ir.nodes[1].best_algorithm

        self.assertEqual(input_method, DiagMethod.TOEPLITZ)
        self.assertEqual(pool_method, DiagMethod.AVGPOOL)
        self.assertEqual(input_layout.tilesize, (2, 2))
        self.assertEqual(pool_layout.tilesize, (1, 1))

    def test_non_torch_compile_can_infer_n_slots_from_config_path(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        model = TinyAvgPool().eval()
        config_path = Path(__file__).resolve().parents[1] / "config" / "bootstrap-10.yml"
        compiled = model.compile(
            torch.randn(1, 1, 4, 4),
            backend=Backend.OPENFHE,
            config_path=config_path,
        )

        self.assertEqual(compiled.n_slots, 1 << 15)
        self.assertEqual(compiled.he_config_path, str(config_path.resolve()))
        query = compiled.ir.nodes[1].meta["query"]
        self.assertTrue(callable(query))
        self.assertGreater(query(10), 0.0)

    def test_he_config_infers_full_slots_for_conjugate_invariant_ring(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_level_planning_config(
                tmpdir,
                filename="conjugate-invariant.yml",
                logq_len=4,
                with_bootstrap=False,
                ring_type="ConjugateInvariant",
            )
            cfg = load_he_config(config_path)

        self.assertEqual(cfg.ring_type, "ConjugateInvariant")
        self.assertEqual(cfg.infer_n_slots(), 1 << cfg.log_n)

    def test_non_torch_compile_can_infer_n_slots_from_conjugate_invariant_config_path(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        model = TinyAvgPool().eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_level_planning_config(
                tmpdir,
                filename="conjugate-invariant.yml",
                logq_len=4,
                with_bootstrap=False,
                ring_type="ConjugateInvariant",
            )
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                torch.randn(1, 1, 4, 4),
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        self.assertEqual(compiled.n_slots, 1 << 5)
        self.assertEqual(compiled.he_config_path, str(config_path.resolve()))

    def test_query_returns_inf_when_linear_transform_starts_too_low(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        model = TinyAvgPool().eval()
        config_path = Path(__file__).resolve().parents[1] / "config" / "bootstrap-10.yml"
        compiled = model.compile(
            torch.randn(1, 1, 4, 4),
            backend=Backend.OPENFHE,
            config_path=config_path,
        )

        query = compiled.ir.nodes[1].meta["query"]
        self.assertTrue(math.isinf(query(0)))
        self.assertGreater(query(1), 0.0)
        self.assertEqual(query(10), query(1))

    def test_query_returns_inf_when_nonlinear_depth_exceeds_available_levels(self):
        model = TinyNonlinear().eval()
        config_path = Path(__file__).resolve().parents[1] / "config" / "bootstrap-10.yml"
        compiled = model.compile(
            torch.randn(1, 1, 4, 4),
            backend=Backend.OPENFHE,
            config_path=config_path,
        )

        query = compiled.ir.nodes[1].meta["query"]
        self.assertTrue(math.isinf(query(2)))
        self.assertGreater(query(3), 0.0)

    def test_compile_selects_avgpooladd_and_absorbs_scale_into_following_linear(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        class TinyPoolLinear(FHEModel):
            def __init__(self):
                super().__init__()
                self.pool = FHEAvgPool2d(kernel_size=2, stride=2)
                self.fc = FHELinear(4, 1, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(self.pool(x))

        model = TinyPoolLinear().eval()
        with torch.no_grad():
            model.fc.weight.copy_(torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64))

        x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=4)
            compiled = model.compile(
                x,
                backend=Backend.DEBUG,
                config_path=config_path,
            )

        avgpool = next(node for node in compiled.ir.nodes if node.kind == "avgpool2d")
        linear = next(node for node in compiled.ir.nodes if node.kind == "linear")
        self.assertEqual(compiled.source_level, 1)
        self.assertEqual(avgpool.best_algorithm[1], DiagMethod.AVGPOOLADD)
        self.assertEqual(avgpool.meta["levels_consumed"], 0)
        self.assertAlmostEqual(avgpool.meta["query"](0), 1.0)
        self.assertTrue(
            torch.allclose(
                linear.attrs["weight"],
                (model.fc.weight.detach().clone() / 4.0).to(linear.attrs["weight"].dtype),
            )
        )

        with torch.no_grad():
            ref = model.double()(x.double())
            got = compiled(x)

        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))

    def test_debug_run_supports_avgpooladd_with_absorbed_scale(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        class TinyPoolLinear(FHEModel):
            def __init__(self):
                super().__init__()
                self.pool = FHEAvgPool2d(kernel_size=2, stride=2)
                self.fc = FHELinear(4, 1, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(self.pool(x))

        model = TinyPoolLinear().eval()
        with torch.no_grad():
            model.fc.weight.copy_(torch.tensor([[0.5, -1.0, 1.5, 2.0]], dtype=torch.float64))

        x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=4)
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                x,
                backend=Backend.DEBUG,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            got = model.run(
                x,
                backend=Backend.DEBUG,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        with torch.no_grad():
            ref = model.double()(x.double()).flatten()

        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))

    def test_compile_selects_avgpooladd_and_absorbs_scale_into_preceding_conv(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        class TinyConvPool(FHEModel):
            def __init__(self):
                super().__init__()
                self.conv = FHEConv2d(1, 1, kernel_size=1, bias=True)
                self.pool = FHEAvgPool2d(kernel_size=2, stride=2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.pool(self.conv(x))

        model = TinyConvPool().eval()
        with torch.no_grad():
            model.conv.weight.fill_(2.0)
            model.conv.bias.fill_(4.0)

        x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=4)
            compiled = model.compile(
                x,
                backend=Backend.DEBUG,
                config_path=config_path,
            )

        conv = next(node for node in compiled.ir.nodes if node.kind == "conv2d")
        bias_add = next(node for node in compiled.ir.nodes if node.kind == "bias_add")
        avgpool = next(node for node in compiled.ir.nodes if node.kind == "avgpool2d")
        self.assertEqual(avgpool.best_algorithm[1], DiagMethod.AVGPOOLADD)
        self.assertEqual(avgpool.meta["levels_consumed"], 0)
        self.assertTrue(torch.allclose(conv.attrs["weight"], torch.full_like(conv.attrs["weight"], 0.5)))
        self.assertTrue(torch.allclose(bias_add.attrs["bias"], torch.full_like(bias_add.attrs["bias"], 1.0)))

        with torch.no_grad():
            ref = model.double()(x.double())
            got = compiled(x)

        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))

    def test_linear_node_query_is_nonzero_when_benchmark_is_available(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        model = TinyConvLinear().eval()
        config_path = Path(__file__).resolve().parents[1] / "config" / "bootstrap-10.yml"
        compiled = model.compile(
            torch.randn(1, 1, 4, 4),
            backend=Backend.OPENFHE,
            config_path=config_path,
        )

        linear = next(node for node in compiled.ir.nodes if node.kind == "linear")
        query = linear.meta["query"]
        self.assertGreater(query(10), 0.0)

    def test_compile_inserts_bootstrap_for_sequential_nonlinear_chain(self):
        model = TinyDoubleNonlinear().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_bootstrap_config(tmpdir)
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                x,
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        bootstrap_nodes = [node for node in compiled.ir.nodes if node.kind == "bootstrap"]
        source = next(node for node in compiled.ir.nodes if node.kind == "input")
        self.assertEqual(compiled.source_level, 4)
        self.assertEqual(source.meta["execution_level"], 4)
        self.assertEqual(source.meta["output_level"], 4)
        self.assertEqual(source.meta["available_level"], 4)
        self.assertEqual(len(bootstrap_nodes), 1)
        bootstrap = bootstrap_nodes[0]
        self.assertEqual(bootstrap.attrs["source_level"], 4)
        self.assertTrue(math.isinf(bootstrap.meta["query"](0)))
        self.assertGreater(bootstrap.meta["query"](1), 0.0)
        self.assertEqual(bootstrap.meta["query"](10), bootstrap.meta["query"](1))
        self.assertEqual(bootstrap.meta["execution_level"], 1)
        self.assertEqual(bootstrap.meta["output_level"], 4)

        bootstrap_drop = next(
            node for node in compiled.ir.nodes if node.kind == "drop_levels" and node.inputs == [bootstrap.name]
        )
        self.assertEqual(bootstrap_drop.attrs["levels"], 1)
        self.assertEqual(bootstrap_drop.meta["execution_level"], 4)
        self.assertEqual(bootstrap_drop.meta["output_level"], 3)

        second_nonlinear = [node for node in compiled.ir.nodes if node.kind == "nonlinear"][1]
        self.assertEqual(second_nonlinear.inputs, [bootstrap_drop.name])
        self.assertIn("execution_level", second_nonlinear.meta)
        self.assertIn("output_level", second_nonlinear.meta)

        first_nonlinear = [node for node in compiled.ir.nodes if node.kind == "nonlinear"][0]
        approximation = first_nonlinear.attrs.get("approximation")
        self.assertIsNotNone(approximation)
        self.assertEqual(first_nonlinear.meta["levels_consumed"], approximation["total_depth"])
        self.assertLessEqual(approximation["total_depth"], first_nonlinear.attrs["depth"])
        self.assertEqual(approximation["interval"], [-1.0, 1.0])

    def test_compile_requires_exit_level_zero_without_bootstrap_config(self):
        model = TinyDoubleNonlinear().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=7)
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                x,
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        bootstrap_nodes = [node for node in compiled.ir.nodes if node.kind == "bootstrap"]
        source = next(node for node in compiled.ir.nodes if node.kind == "input")
        nonlinear_nodes = [node for node in compiled.ir.nodes if node.kind == "nonlinear"]
        self.assertEqual(compiled.source_level, 6)
        self.assertEqual(source.meta["execution_level"], 6)
        self.assertEqual(source.meta["output_level"], 6)
        self.assertEqual(source.meta["available_level"], 6)
        self.assertEqual(len(bootstrap_nodes), 0)
        self.assertEqual(nonlinear_nodes[0].meta["execution_level"], 6)
        self.assertEqual(nonlinear_nodes[0].meta["output_level"], 3)
        self.assertEqual(nonlinear_nodes[1].meta["execution_level"], 3)
        self.assertEqual(nonlinear_nodes[1].meta["output_level"], 0)

    def test_compile_raises_when_bootstrap_free_depth_is_insufficient(self):
        model = TinyDoubleNonlinear().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=6)
            with self.assertRaisesRegex(RuntimeError, "bootstrap-free"):
                model.compile(
                    x,
                    backend=Backend.OPENFHE,
                    config_path=config_path,
                )

    def test_compile_inserts_bootstrap_after_residual_merge(self):
        model = TinyResidualBootstrap().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_bootstrap_config(tmpdir)
            compiled = model.compile(
                x,
                backend=Backend.OPENFHE,
                config_path=config_path,
            )

        bootstrap_nodes = [node for node in compiled.ir.nodes if node.kind == "bootstrap"]
        add_nodes = [node for node in compiled.ir.nodes if node.kind == "add"]
        nonlinear_nodes = [node for node in compiled.ir.nodes if node.kind == "nonlinear"]

        self.assertEqual(len(bootstrap_nodes), 1)
        self.assertEqual(len(add_nodes), 1)
        self.assertEqual(bootstrap_nodes[0].inputs, [add_nodes[0].name])
        self.assertEqual(nonlinear_nodes[-1].inputs, [bootstrap_nodes[0].name])

    def test_bootstrap_restores_to_config_max_level_even_when_planner_starts_lower(self):
        class TinyLowerSourceBootstrap(FHEModel):
            def __init__(self):
                super().__init__()
                self.poly1 = FHEPoly([0.0, 0.0, 0.0, 0.0, 2.0], name="poly1")
                self.poly2 = FHEPoly([0.0, 0.0, 0.0, 0.0, 2.0], name="poly2")
                self.poly3 = FHEPoly([0.0, 0.0, 0.0, 0.0, 2.0], name="poly3")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.poly3(self.poly2(self.poly1(x)))

        model = TinyLowerSourceBootstrap().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_level_planning_config(
                tmpdir,
                filename="bootstrap-restore-max.yml",
                logq_len=11,
                with_bootstrap=True,
            )
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                x,
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        source = next(node for node in compiled.ir.nodes if node.kind == "input")
        bootstrap = next(node for node in compiled.ir.nodes if node.kind == "bootstrap")
        drop = next(node for node in compiled.ir.nodes if node.kind == "drop_levels" and node.inputs == [bootstrap.name])
        poly1 = next(node for node in compiled.ir.nodes if node.name == "poly1")
        poly2 = next(node for node in compiled.ir.nodes if node.name == "poly2")
        poly3 = next(node for node in compiled.ir.nodes if node.name == "poly3")

        self.assertEqual(compiled.source_level, 5)
        self.assertEqual(source.meta["output_level"], 5)
        self.assertEqual(poly1.meta["execution_level"], 5)
        self.assertEqual(poly1.meta["output_level"], 1)
        self.assertEqual(bootstrap.attrs["source_level"], 10)
        self.assertEqual(bootstrap.meta["execution_level"], 1)
        self.assertEqual(bootstrap.meta["output_level"], 10)
        self.assertEqual(drop.meta["execution_level"], 10)
        self.assertEqual(drop.meta["output_level"], poly2.meta["execution_level"])
        self.assertLess(poly2.meta["execution_level"], 10)
        self.assertLessEqual(poly2.meta["output_level"], poly2.meta["execution_level"])
        self.assertLessEqual(poly3.meta["output_level"], poly3.meta["execution_level"])

    def test_compile_inserts_explicit_drop_levels_around_bootstrap(self):
        class TinyPolyBootstrapGap(FHEModel):
            def __init__(self):
                super().__init__()
                self.poly1 = FHEPoly([0.0, 0.0, 0.0, 0.0, 2.0], name="poly1")
                self.poly2 = FHEPoly([0.0, 1.0, 1.0], name="poly2")
                self.poly3 = FHEPoly([0.0, 0.0, 0.0, 0.0, 0.0, 2.0], name="poly3")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.poly3(self.poly2(self.poly1(x)))

        model = TinyPolyBootstrapGap().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_level_planning_config(
                tmpdir,
                filename="bootstrap-gap.yml",
                logq_len=6,
                with_bootstrap=True,
            )
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                x,
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            graphviz = compiled.dump_graphviz()

        source = next(node for node in compiled.ir.nodes if node.kind == "input")
        bootstrap_nodes = [node for node in compiled.ir.nodes if node.kind == "bootstrap"]
        drop_nodes = [node for node in compiled.ir.nodes if node.kind == "drop_levels"]
        poly1 = next(node for node in compiled.ir.nodes if node.name == "poly1")
        poly2 = next(node for node in compiled.ir.nodes if node.name == "poly2")
        poly3 = next(node for node in compiled.ir.nodes if node.name == "poly3")

        self.assertEqual(compiled.source_level, 5)
        self.assertEqual(len(bootstrap_nodes), 2)
        self.assertEqual(len(drop_nodes), 1)

        bootstrap_drop = drop_nodes[0]
        bootstrap_for_poly2 = next(bootstrap for bootstrap in bootstrap_nodes if bootstrap_drop.inputs == [bootstrap.name])
        bootstrap_for_poly3 = next(bootstrap for bootstrap in bootstrap_nodes if bootstrap is not bootstrap_for_poly2)

        self.assertEqual(poly1.inputs, [source.name])
        self.assertEqual(poly1.meta["execution_level"], 5)
        self.assertEqual(poly1.meta["output_level"], 1)

        self.assertEqual(bootstrap_for_poly2.meta["output_level"], 5)
        self.assertEqual(bootstrap_drop.meta["execution_level"], 5)
        self.assertEqual(bootstrap_drop.meta["output_level"], 2)
        self.assertEqual(poly2.inputs, [bootstrap_drop.name])
        self.assertEqual(poly2.meta["execution_level"], 2)
        self.assertEqual(poly2.meta["output_level"], 1)
        self.assertEqual(poly3.inputs, [bootstrap_for_poly3.name])
        self.assertEqual(poly3.meta["execution_level"], 5)
        self.assertEqual(poly3.meta["output_level"], 0)

        self.assertIn("drop_levels (levels=3)", graphviz)
        self.assertIn("drop=3", graphviz)
        self.assertIn("cost=", graphviz)
        self.assertIn("cost=1000", graphviz)

    def test_compile_does_not_insert_drop_levels_when_plan_is_tight(self):
        model = TinyDoubleNonlinear().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=7)
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                x,
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        self.assertEqual([node.kind for node in compiled.ir.nodes].count("drop_levels"), 0)

    def test_debug_compile_supports_inserted_drop_levels_nodes(self):
        class TinyPolyBootstrapGap(FHEModel):
            def __init__(self):
                super().__init__()
                self.poly1 = FHEPoly([0.0, 0.0, 0.0, 0.0, 2.0], name="poly1")
                self.poly2 = FHEPoly([0.0, 1.0, 1.0], name="poly2")
                self.poly3 = FHEPoly([0.0, 0.0, 0.0, 0.0, 0.0, 2.0], name="poly3")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.poly3(self.poly2(self.poly1(x)))

        model = TinyPolyBootstrapGap().eval()
        x = torch.tensor([[[[-2.0, -0.5], [0.75, 2.0]]]])
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_level_planning_config(
                tmpdir,
                filename="bootstrap-gap.yml",
                logq_len=6,
                with_bootstrap=True,
            )
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                x,
                backend=Backend.DEBUG,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        self.assertTrue(any(node.kind == "drop_levels" for node in compiled.ir.nodes))
        with torch.no_grad():
            ref = model.double()(x.double())
            got = compiled(x)
        self.assertTrue(torch.allclose(ref, got, atol=1e-10, rtol=1e-10))

    def test_non_torch_compile_only_writes_cfg_into_artifact_dir(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        model = TinyAvgPool().eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                torch.randn(1, 1, 4, 4),
                backend=Backend.OPENFHE,
                n_slots=128,
                artifact_dir=artifact_dir,
            )

            self.assertEqual(compiled.artifact_dir, artifact_dir.resolve())
            self.assertEqual(sorted(path.name for path in artifact_dir.iterdir()), ["cfg.pkl"])
            self.assertTrue(all("artifact_path" not in node.meta for node in compiled.ir.nodes))

    def test_non_torch_compile_writes_picklable_cfg_into_artifact_dir(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        model = TinyAvgPool().eval()
        config_path = Path(__file__).resolve().parents[1] / "config" / "bootstrap-10.yml"
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                torch.randn(1, 1, 4, 4),
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

            cfg_path = artifact_dir / "cfg.pkl"
            self.assertTrue(cfg_path.exists())

            with cfg_path.open("rb") as f:
                loaded = pickle.load(f)

            self.assertIsNone(loaded.fx_module)
            self.assertEqual(loaded.backend, compiled.backend)
            self.assertEqual(loaded.n_slots, compiled.n_slots)
            self.assertTrue(all("artifact_path" not in node.meta for node in loaded.ir.nodes))
            query = loaded.ir.nodes[1].meta["query"]
            self.assertTrue(callable(query))
            self.assertGreater(query(10), 0.0)

    def test_non_torch_compile_rejects_nonempty_artifact_dir_without_permission(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        model = TinyAvgPool().eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            artifact_dir.mkdir()
            (artifact_dir / "keep.txt").write_text("x", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                model.compile(
                    torch.randn(1, 1, 4, 4),
                    backend=Backend.OPENFHE,
                    n_slots=128,
                    artifact_dir=artifact_dir,
                    allow_nonempty_artifacts=False,
                )

    def test_node_layouts_keep_real_shape_for_original_candidate(self):
        node = SimpleNamespace(name="x", kind="input", inputs=[], meta={"shape": (1, 3, 7, 7)})

        layouts = _node_layouts(
            node,
            node_map={node.name: node},
            power_of_two_pad_non_fc=False,
        )

        self.assertTrue(layouts)
        self.assertTrue(all(layout.C == 3 and layout.H == 7 and layout.W == 7 for layout in layouts))
        self.assertTrue(all(layout.C_real == 3 and layout.H_real == 7 and layout.W_real == 7 for layout in layouts))

    def test_node_layouts_use_power_of_two_padding_for_non_fc_candidate(self):
        node = SimpleNamespace(name="x", kind="nonlinear", inputs=["conv"], meta={"shape": (1, 3, 7, 7)})
        parent = SimpleNamespace(name="conv", kind="conv2d", inputs=["input"], meta={"shape": (1, 3, 7, 7)})
        node_map = {parent.name: parent, node.name: node}

        layouts = _node_layouts(
            node,
            node_map=node_map,
            power_of_two_pad_non_fc=True,
        )

        self.assertTrue(layouts)
        self.assertTrue(all(layout.C == 4 and layout.H == 8 and layout.W == 8 for layout in layouts))
        self.assertTrue(all(layout.C_real == 3 and layout.H_real == 7 and layout.W_real == 7 for layout in layouts))

    def test_node_layouts_include_both_padded_and_unpadded_linear_family_in_pow2_candidate(self):
        linear = SimpleNamespace(name="fc", kind="linear", inputs=["x"], meta={"shape": (1, 10, 1, 1)})
        bias_add = SimpleNamespace(name="fc_bias", kind="bias_add", inputs=["fc"], meta={"shape": (1, 10, 1, 1)})
        nonlinear = SimpleNamespace(name="fc_act", kind="nonlinear", inputs=["fc_bias"], meta={"shape": (1, 10, 1, 1)})
        node_map = {linear.name: linear, bias_add.name: bias_add, nonlinear.name: nonlinear}

        linear_layouts = _node_layouts(
            linear,
            node_map=node_map,
            power_of_two_pad_non_fc=True,
        )
        bias_layouts = _node_layouts(
            bias_add,
            node_map=node_map,
            power_of_two_pad_non_fc=True,
        )
        nonlinear_layouts = _node_layouts(
            nonlinear,
            node_map=node_map,
            power_of_two_pad_non_fc=True,
        )

        linear_cs = {layout.C for layout in linear_layouts}
        bias_cs = {layout.C for layout in bias_layouts}
        nonlinear_cs = {layout.C for layout in nonlinear_layouts}

        self.assertEqual(linear_cs, {10, 16})
        self.assertEqual(bias_cs, {10, 16})
        self.assertEqual(nonlinear_cs, {10, 16})
        self.assertTrue(all(layout.H == 1 and layout.W == 1 for layout in linear_layouts))
        self.assertTrue(all(layout.H == 1 and layout.W == 1 for layout in bias_layouts))
        self.assertTrue(all(layout.H == 1 and layout.W == 1 for layout in nonlinear_layouts))
        self.assertTrue(all(layout.C_real == 10 and layout.H_real == 1 and layout.W_real == 1 for layout in linear_layouts))
        self.assertTrue(all(layout.C_real == 10 and layout.H_real == 1 and layout.W_real == 1 for layout in bias_layouts))
        self.assertTrue(all(layout.C_real == 10 and layout.H_real == 1 and layout.W_real == 1 for layout in nonlinear_layouts))

    def test_node_layouts_orion_fix_spatial_layout_and_only_search_batch_factorization(self):
        node = SimpleNamespace(name="fc", kind="linear", inputs=["x"], meta={"shape": (64, 10, 1, 1)})

        layouts = _node_layouts_orion(node, gap=(4, 4))

        self.assertTrue(layouts)
        self.assertEqual({layout.C for layout in layouts}, {16})
        self.assertEqual({layout.C_real for layout in layouts}, {10})
        self.assertEqual({layout.H for layout in layouts}, {1})
        self.assertEqual({layout.W for layout in layouts}, {1})
        self.assertEqual({layout.tilesize for layout in layouts}, {(1, 1)})
        self.assertEqual({layout.gap for layout in layouts}, {(4, 4)})
        self.assertEqual({layout.B for layout in layouts}, {64})
        self.assertGreater(len({layout.batchsize for layout in layouts}), 1)

    def test_layout_search_bias_prefers_winograd_when_costs_are_close(self):
        self.assertLess(
            _layout_search_effective_cost(105, DiagMethod.WINOGRAD2233),
            _layout_search_effective_cost(100, DiagMethod.TOEPLITZ),
        )
        self.assertTrue(
            _layout_search_prefers(
                new_cost=105,
                new_method=DiagMethod.WINOGRAD2233,
                prev_cost=100,
                prev_method=DiagMethod.TOEPLITZ,
            )
        )

    def test_applicable_conv2d_methods_allows_winograd_with_nontrivial_inner_batch(self):
        in_layout = Layout(
            C=16,
            H=8,
            W=8,
            C_real=16,
            H_real=6,
            W_real=6,
            batchsize=(1, 1, 4),
            tilesize=(2, 2),
            gap=(1, 1),
        )
        out_layout = Layout(
            C=16,
            H=8,
            W=8,
            C_real=16,
            H_real=6,
            W_real=6,
            batchsize=(1, 1, 4),
            tilesize=(2, 2),
            gap=(1, 1),
        )

        methods = applicable_conv2d_methods(
            in_layout,
            out_layout,
            kernel_size=3,
            stride=1,
            padding=1,
            n_slots=1024,
        )

        self.assertIn(DiagMethod.WINOGRAD2233, methods)

    def test_compile_orion_uses_heuristic_gap_and_channel_padding(self):
        class TinyOrionNet(FHEModel):
            def __init__(self):
                super().__init__()
                self.conv = FHEConv2d(1, 6, kernel_size=3, stride=2, padding=1)
                self.pool = FHEAvgPool2d(kernel_size=2, stride=2)
                self.fc = FHELinear(6 * 2 * 2, 10)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.conv(x)
                x = self.pool(x)
                x = x.flatten(1)
                return self.fc(x)

        model = TinyOrionNet().eval()
        with tempfile.TemporaryDirectory() as artifact_dir:
            compiled = model.compile_orion(
                torch.randn(64, 1, 8, 8),
                backend=Backend.OPENFHE,
                n_slots=256,
                artifact_dir=artifact_dir,
            )

            self.assertEqual(compiled.search_variant, "orion")

            source = next(node for node in compiled.ir.nodes if node.kind == "input")
            conv = next(node for node in compiled.ir.nodes if node.kind == "conv2d")
            pool = next(node for node in compiled.ir.nodes if node.kind == "avgpool2d")
            linear = next(node for node in compiled.ir.nodes if node.kind == "linear")

            source_layout, _ = source.best_algorithm
            conv_layout, _ = conv.best_algorithm
            pool_layout, _ = pool.best_algorithm
            linear_layout, _ = linear.best_algorithm

            self.assertEqual(source_layout.tilesize, (1, 1))
            self.assertEqual(source_layout.gap, (1, 1))
            self.assertEqual((source_layout.C, source_layout.H, source_layout.W), (1, 8, 8))

            self.assertEqual(conv_layout.tilesize, (1, 1))
            self.assertEqual(conv_layout.gap, (2, 2))
            self.assertEqual((conv_layout.C, conv_layout.C_real), (16, 6))
            self.assertEqual((conv_layout.H, conv_layout.W), (4, 4))
            self.assertEqual((conv_layout.H_real, conv_layout.W_real), (4, 4))

            self.assertEqual(pool_layout.tilesize, (1, 1))
            self.assertEqual(pool_layout.gap, (4, 4))
            self.assertEqual((pool_layout.C, pool_layout.C_real), (16, 6))
            self.assertEqual((pool_layout.H, pool_layout.W), (2, 2))
            self.assertEqual((pool_layout.H_real, pool_layout.W_real), (2, 2))

            self.assertEqual(linear_layout.tilesize, (1, 1))
            self.assertEqual(linear_layout.gap, (4, 4))
            self.assertEqual((linear_layout.C, linear_layout.C_real), (16, 10))
            self.assertEqual((linear_layout.H, linear_layout.W), (1, 1))
            self.assertEqual((linear_layout.H_real, linear_layout.W_real), (1, 1))

    def test_compile_orion_forces_toeplitz_even_when_winograd_is_applicable(self):
        class SmallNetLike(FHEModel):
            def __init__(self):
                super().__init__()
                self.conv1 = FHEConv2d(in_channels=4, out_channels=4, stride=1, kernel_size=3, padding=1)
                self.bn1 = FHEBatchNorm2d(num_features=4)
                self.linear = FHELinear(in_features=4 * 6 * 6, out_features=10, bias=True)
                self.add = FHEAdd()
                self.act1 = FHENonlinear(cubic_gate, depth=7)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                skip = x
                x = self.bn1(self.conv1(x))
                x = self.add(x, skip)
                x = self.linear(x)
                x = self.act1(x)
                return x

        model = SmallNetLike().eval()
        x = torch.randn(1, 4, 6, 6)

        with tempfile.TemporaryDirectory() as artifact_dir:
            compiled = model.compile_orion(
                x,
                backend=Backend.DEBUG,
                n_slots=64,
                artifact_dir=artifact_dir,
            )

            conv = next(node for node in compiled.ir.nodes if node.kind == "conv2d")
            self.assertEqual(conv.best_algorithm[1], DiagMethod.TOEPLITZ)

    def test_compile_with_config_supports_explicit_avgpool_padding_in_artifact_build(self):
        class PoolOnly(FHEModel):
            def __init__(self):
                super().__init__()
                self.pool = FHEAvgPool2d(kernel_size=7, stride=7, padding=0)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.pool(x)

        model = PoolOnly().eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._write_small_no_bootstrap_config(tmpdir, logq_len=4)
            artifact_dir = Path(tmpdir) / "artifacts"
            compiled = model.compile(
                torch.randn(1, 2, 7, 7),
                backend=Backend.OPENFHE,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

            pool = next(node for node in compiled.ir.nodes if node.kind == "avgpool2d")
            self.assertEqual(pool.best_algorithm[1], DiagMethod.AVGPOOL)

    def test_bchw_conversion_roundtrips_with_channel_padding(self):
        x = torch.arange(1, 1 + (1 * 3 * 3 * 2), dtype=torch.float32).reshape(1, 3, 3, 2)
        layout = Layout(
            C=4,
            H=4,
            W=4,
            C_real=3,
            H_real=3,
            W_real=2,
            batchsize=(1, 1, 1),
            tilesize=(2, 2),
            gap=(2, 2),
        )

        packed = convert_from_bchw(x, layout)
        restored = convert_to_bchw(packed, layout)

        self.assertEqual(packed.numel(), 4 * 4 * 4)
        self.assertTrue(torch.equal(restored.reshape_as(x), x))

    def test_bchw_conversion_roundtrips_with_split_batch_layout(self):
        x = torch.arange(1, 1 + (4 * 6 * 3 * 2), dtype=torch.float32).reshape(4, 6, 3, 2)
        layout = Layout(
            C=8,
            H=4,
            W=4,
            C_real=6,
            H_real=3,
            W_real=2,
            batchsize=(2, 1, 2),
            tilesize=(2, 2),
            gap=(2, 2),
        )

        packed = convert_from_bchw(x, layout)
        restored = convert_to_bchw(packed, layout)

        self.assertEqual(packed.numel(), layout.B * layout.C * layout.H * layout.W)
        self.assertTrue(torch.equal(restored.reshape_as(x), x))

    def test_zero_cost_avgpool_requires_matching_channel_padding(self):
        in_layout = Layout(C=8, H=4, W=4, C_real=6, H_real=4, W_real=4, tilesize=(2, 2))
        out_layout_same = Layout(C=8, H=2, W=2, C_real=6, H_real=2, W_real=2, tilesize=(1, 1))
        out_layout_diff = Layout(C=9, H=2, W=2, C_real=6, H_real=2, W_real=2, tilesize=(1, 1))

        self.assertTrue(_is_zero_cost_avgpool_pair(in_layout, out_layout_same, stride=2))
        self.assertFalse(_is_zero_cost_avgpool_pair(in_layout, out_layout_diff, stride=2))
