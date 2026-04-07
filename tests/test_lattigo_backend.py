import tempfile
import unittest
from pathlib import Path
import json
import pickle
import sys

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tests.models import SimpleNet, TinyConvNonlinear, TinyNonlinear
from wise import Backend, FHEModel, FHEPoly
from wise.backends.lattigo_bridge import init_context, wise_he_config_to_lattigo_init_config
from wise.frontend.nn import (
    _grouped_lattigo_ciphertext_resources,
    _winograd2233_lattigo_ciphertext_resources,
)
from wise.he_config import load_he_config


def _lattigo_library_present() -> bool:
    root = Path(__file__).resolve().parents[1]
    return any(
        (root / "build" / name).exists()
        for name in (
            "libwise_lattigo_bindings.so",
            "libwise_lattigo_bindings.dylib",
            "wise_lattigo_bindings.dll",
        )
    )


class LattigoProfileSummaryTests(unittest.TestCase):
    def test_grouped_lattigo_ciphertext_resources_tracks_peak(self):
        plan = {
            "v_bs": [[1, 5], [2], []],
            "rows": [],
        }
        resources = _grouped_lattigo_ciphertext_resources(
            plan,
            input_ciphertexts=3,
            output_ciphertexts=4,
            output_rotations=1,
        )

        self.assertEqual(int(resources["ciphertexts_in"]), 3)
        self.assertEqual(int(resources["ciphertexts_out"]), 4)
        self.assertEqual(int(resources["bsgs_pre_rotated_ciphertexts"]), 3)
        self.assertEqual(int(resources["temporary_ciphertexts"]), 7)

    def test_winograd_lattigo_ciphertext_resources_uses_stage_peak(self):
        resources = _winograd2233_lattigo_ciphertext_resources(
            input_ciphertexts=8,
            output_ciphertexts=32,
            explicit_rotated_ciphertexts=48,
            d_tilde_ciphertexts=64,
            e_tilde_ciphertexts=32,
            stage_output_ciphertexts=2,
            max_stage_temporary_ciphertexts=7,
            max_stage_bsgs_pre_rotated_ciphertexts=5,
            plaintexts=123,
            rotation_switchkeys=9,
        )

        # explicit=48+64=112, stage=64+(32-2)+7=101, tail=32+32=64
        self.assertEqual(int(resources["temporary_ciphertexts"]), 112)
        self.assertEqual(int(resources["bsgs_pre_rotated_ciphertexts"]), 5)
        self.assertEqual(int(resources["explicit_rotated_ciphertexts"]), 48)


@unittest.skipUnless(_lattigo_library_present(), "lattigo bridge library is not built")
class LattigoBackendTests(unittest.TestCase):
    def test_bridge_context_accepts_conjugate_invariant_ring_type(self):
        cfg = load_he_config(Path(__file__).resolve().parents[1] / "config" / "mnist.yml")
        init_cfg = wise_he_config_to_lattigo_init_config(cfg)

        self.assertEqual(init_cfg["ckks"]["ring_type"], "ConjugateInvariant")
        self.assertEqual(cfg.infer_n_slots(), 1 << cfg.log_n)

        with init_context(init_cfg) as ctx:
            self.assertEqual(int(ctx.info["max_slots"]), cfg.infer_n_slots())
            self.assertEqual(str(ctx.info["ring_type"]), "ConjugateInvariant")

    def test_bridge_encrypt_add_and_bootstrap_smoke(self):
        small_cfg = load_he_config(Path(__file__).resolve().parents[1] / "config" / "small.yml")
        with init_context(wise_he_config_to_lattigo_init_config(small_cfg)) as ctx:
            x = torch.arange(small_cfg.infer_n_slots(), dtype=torch.float64) / 100.0
            ctx.reset_runtime_stats()
            info = ctx.encrypt(x.numpy(), level=small_cfg.max_level)
            y = torch.from_numpy(ctx.decrypt(int(info["handle"])))
            self.assertTrue(torch.allclose(y[:16], x[:16], atol=1e-6, rtol=1e-6))

            doubled = ctx.add_plain(int(info["handle"]), x.numpy())
            z = torch.from_numpy(ctx.decrypt(int(doubled["handle"])))
            self.assertTrue(torch.allclose(z[:16], (2 * x)[:16], atol=1e-6, rtol=1e-6))
            stats = ctx.get_runtime_stats()
            self.assertIn("peak_memory_kib", stats)
            self.assertGreaterEqual(int(stats["peak_memory_kib"]), 0)

        bootstrap_cfg = load_he_config(Path(__file__).resolve().parents[1] / "config" / "bootstrap-10.yml")
        with init_context(wise_he_config_to_lattigo_init_config(bootstrap_cfg)) as ctx:
            x = torch.zeros(bootstrap_cfg.infer_n_slots(), dtype=torch.float64)
            x[:8] = torch.arange(8, dtype=torch.float64) / 8.0
            info = ctx.encrypt(x.numpy(), level=1)
            boot = ctx.bootstrap(int(info["handle"]))
            self.assertEqual(int(boot["level"]), bootstrap_cfg.max_level)

    def test_bridge_linear_transform_identity_smoke(self):
        small_cfg = load_he_config(Path(__file__).resolve().parents[1] / "config" / "small.yml")
        with init_context(wise_he_config_to_lattigo_init_config(small_cfg)) as ctx:
            x = torch.arange(small_cfg.infer_n_slots(), dtype=torch.float64) / 100.0
            info = ctx.encrypt(x.numpy(), level=small_cfg.max_level)
            transform = ctx.create_linear_transform(
                [0],
                np.ones(small_cfg.infer_n_slots(), dtype=np.float64),
                level=small_cfg.max_level,
                bsgs_ratio=1,
            )
            handle = int(transform["handle"])
            ctx.ensure_linear_transform_keys([handle], [])
            payload = ctx.evaluate_linear_transforms_many(int(info["handle"]), [handle], include_stats=True)
            outs = payload["outputs"]
            y = torch.from_numpy(ctx.decrypt(int(outs[0]["handle"])))
            self.assertTrue(torch.allclose(y[:16], x[:16], atol=1e-6, rtol=1e-6))
            self.assertEqual(int(payload["stats"]["ptxt_ctxt_mul"]), 1)
            self.assertEqual(int(payload["stats"]["ctxt_ctxt_add"]), 0)
            self.assertEqual(int(payload["stats"]["rotations"]), 0)
            ctx.delete_linear_transform(handle)

    def test_bridge_grouped_linear_transform_identity_smoke(self):
        small_cfg = load_he_config(Path(__file__).resolve().parents[1] / "config" / "small.yml")
        with init_context(wise_he_config_to_lattigo_init_config(small_cfg)) as ctx:
            x = torch.arange(small_cfg.infer_n_slots(), dtype=torch.float64) / 100.0
            info = ctx.encrypt(x.numpy(), level=small_cfg.max_level)
            spec = {
                "level_q": small_cfg.max_level,
                "output_rotations": 0,
                "n1": 1,
                "t_rows": 1,
                "t_cols": 1,
                "v_bs": [[]],
                "rows": [
                    {
                        "groups": [
                            {
                                "gs": 0,
                                "terms": [
                                    {
                                        "by": 0,
                                        "bs": 0,
                                        "data_offset": 0,
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
            grouped = ctx.create_grouped_linear_transform(
                spec,
                np.ones(small_cfg.infer_n_slots(), dtype=np.float64),
            )
            handle = int(grouped["handle"])
            ctx.ensure_grouped_linear_transform_keys(handle)
            payload = ctx.evaluate_grouped_linear_transform([int(info["handle"])], handle, include_stats=True)
            outs = payload["outputs"]
            y = torch.from_numpy(ctx.decrypt(int(outs[0]["handle"])))
            self.assertTrue(torch.allclose(y[:16], x[:16], atol=1e-6, rtol=1e-6))
            self.assertEqual(int(payload["stats"]["ptxt_ctxt_mul"]), 1)
            self.assertEqual(int(payload["stats"]["ctxt_ctxt_add"]), 0)
            self.assertEqual(int(payload["stats"]["rotations"]), 0)
            ctx.delete_grouped_linear_transform(handle)

    def test_bridge_grouped_linear_transform_save_load_smoke(self):
        small_cfg = load_he_config(Path(__file__).resolve().parents[1] / "config" / "small.yml")
        with init_context(wise_he_config_to_lattigo_init_config(small_cfg)) as ctx, tempfile.TemporaryDirectory() as tmpdir:
            x = torch.arange(small_cfg.infer_n_slots(), dtype=torch.float64) / 100.0
            info = ctx.encrypt(x.numpy(), level=small_cfg.max_level)
            spec = {
                "level_q": small_cfg.max_level,
                "output_rotations": 0,
                "n1": 1,
                "t_rows": 1,
                "t_cols": 1,
                "v_bs": [[]],
                "rows": [
                    {
                        "groups": [
                            {
                                "gs": 0,
                                "terms": [
                                    {
                                        "by": 0,
                                        "bs": 0,
                                        "data_offset": 0,
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
            grouped = ctx.create_grouped_linear_transform(
                spec,
                np.ones(small_cfg.infer_n_slots(), dtype=np.float64),
            )
            handle = int(grouped["handle"])
            ctx.ensure_grouped_linear_transform_keys(handle)
            path = Path(tmpdir) / "identity.gltbin"
            ctx.save_grouped_linear_transform(handle, path)
            ctx.delete_grouped_linear_transform(handle)

            reloaded = ctx.load_grouped_linear_transform(path)
            reloaded_handle = int(reloaded["handle"])
            payload = ctx.evaluate_grouped_linear_transform([int(info["handle"])], reloaded_handle, include_stats=True)
            outs = payload["outputs"]
            y = torch.from_numpy(ctx.decrypt(int(outs[0]["handle"])))
            self.assertTrue(torch.allclose(y[:16], x[:16], atol=1e-6, rtol=1e-6))
            self.assertEqual(int(payload["stats"]["ptxt_ctxt_mul"]), 1)
            self.assertEqual(int(payload["stats"]["ctxt_ctxt_add"]), 0)
            self.assertEqual(int(payload["stats"]["rotations"]), 0)
            ctx.delete_grouped_linear_transform(reloaded_handle)

    def test_model_run_lattigo_matches_torch_for_simple_linear(self):
        model = SimpleNet().eval()
        with torch.no_grad():
            model.fc.weight.copy_(torch.tensor([[3.0, 4.0]], dtype=torch.float64))
        x = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
        config_path = Path(__file__).resolve().parents[1] / "config" / "small.yml"

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            got = model.run(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        ref = model.double()(x).flatten()
        self.assertTrue(torch.allclose(ref, got, atol=1e-6, rtol=1e-6))
        profile = getattr(model, "last_lattigo_profile", None)
        self.assertIsInstance(profile, dict)
        self.assertGreaterEqual(float(profile["total_online_time_s"]), 0.0)
        self.assertEqual(profile["nodes"][0]["name"], "fc")
        self.assertIn("ptxt_ctxt_mul", profile["nodes"][0])
        self.assertGreater(int(profile["nodes"][0]["lintrans_terms_executed"]), 0)
        self.assertGreater(int(profile["nodes"][0]["lintrans_row_finalizations_executed"]), 0)

    def test_model_run_lattigo_ignores_empty_linear_transform_blocks(self):
        model = SimpleNet().eval()
        with torch.no_grad():
            model.fc.weight.copy_(torch.tensor([[3.0, 4.0]], dtype=torch.float64))
        x = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
        config_path = Path(__file__).resolve().parents[1] / "config" / "small.yml"

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            artifact_path = artifact_dir / "fc.pkl"
            with artifact_path.open("rb") as f:
                payload = pickle.load(f)
            payload["T_cols"] = 2
            payload["diags"][(0, 1)] = {}
            with artifact_path.open("wb") as f:
                pickle.dump(payload, f)

            got = model.run(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        ref = model.double()(x).flatten()
        self.assertTrue(torch.allclose(ref, got, atol=1e-6, rtol=1e-6))

    def test_model_run_lattigo_matches_torch_for_conv_nonlinear(self):
        torch.manual_seed(0)
        model = TinyConvNonlinear().eval()
        x = torch.randn(1, 1, 4, 4, dtype=torch.float64)
        config_path = Path(__file__).resolve().parents[1] / "config" / "small.yml"

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            got = model.run(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        ref = model.double()(x).flatten()
        self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))
        profile = getattr(model, "last_lattigo_profile", None)
        self.assertIsInstance(profile, dict)
        conv_node = next(node for node in profile["nodes"] if node["name"] == "conv__core")
        self.assertGreater(int(conv_node["lintrans_terms_executed"]), 0)
        self.assertGreater(int(conv_node["lintrans_groups_executed"]), 0)

    def test_model_run_lattigo_profiles_nonlinear_with_actual_internal_counts(self):
        torch.manual_seed(0)
        model = TinyNonlinear().eval()
        x = torch.randn(1, 1, 4, 4, dtype=torch.float64)
        config_path = Path(__file__).resolve().parents[1] / "config" / "small.yml"

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            model.run(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        profile = getattr(model, "last_lattigo_profile", None)
        self.assertIsInstance(profile, dict)
        nodes = {node["name"]: node for node in profile["nodes"]}
        self.assertIn("act", nodes)
        self.assertEqual(nodes["act"]["counts_source"], "actual")
        self.assertGreaterEqual(int(nodes["act"]["ctxt_ctxt_mul"]), 1)
        self.assertEqual(int(nodes["act"]["rotations"]), 0)

    def test_lattigo_compile_emits_offline_artifacts(self):
        torch.manual_seed(0)
        model = TinyConvNonlinear().eval()
        x = torch.randn(1, 1, 4, 4, dtype=torch.float64)
        config_path = Path(__file__).resolve().parents[1] / "config" / "small.yml"

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

            manifest_path = artifact_dir / "lattigo" / "manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertIn("conv__core", manifest["linear_transforms"])
            self.assertIn("conv", manifest["bias_plaintexts"])
            self.assertTrue((artifact_dir / "lattigo" / "keys" / "secret_key.bin").exists())
            self.assertTrue((artifact_dir / "lattigo" / "keys" / "public_key.bin").exists())
            self.assertTrue((artifact_dir / "lattigo" / "keys" / "evaluation_keys.bin").exists())

            conv_spec = manifest["linear_transforms"]["conv__core"]
            self.assertEqual(conv_spec["kind"], "grouped_bsgs")
            self.assertEqual(conv_spec["storage"], "row_sharded")
            self.assertTrue(conv_spec["row_paths"])
            self.assertTrue((artifact_dir / conv_spec["row_paths"][0]).exists())

            bias_paths = manifest["bias_plaintexts"]["conv"]["paths"]
            self.assertTrue(bias_paths)
            self.assertTrue((artifact_dir / bias_paths[0]).exists())

    def test_model_run_lattigo_chunks_with_shared_context(self):
        model = SimpleNet().eval()
        with torch.no_grad():
            model.fc.weight.copy_(torch.tensor([[3.0, 4.0]], dtype=torch.float64))
        x = torch.tensor([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]], dtype=torch.float64)
        compile_x = x[:1]
        config_path = Path(__file__).resolve().parents[1] / "config" / "small.yml"

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                compile_x,
                backend=Backend.LATTIGO,
                batch_size=1,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            got = model.run(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        ref = model.double()(x).flatten()
        self.assertTrue(torch.allclose(ref, got, atol=1e-6, rtol=1e-6))
        profile = getattr(model, "last_lattigo_profile", None)
        self.assertIsInstance(profile, dict)
        self.assertEqual(int(profile["chunks"]), 3)
        self.assertEqual(len(profile["nodes"]), 1)
        self.assertEqual(profile["nodes"][0]["name"], "fc")

    def test_model_run_lattigo_matches_torch_for_exact_poly(self):
        class TinyExactPoly(FHEModel):
            def __init__(self):
                super().__init__()
                self.act = FHEPoly(coeffs=[0.0, 1.0, 1.0], name="act")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.act(x)

        model = TinyExactPoly().eval()
        x = torch.randn(1, 1, 4, 4, dtype=torch.float64)
        config_path = Path(__file__).resolve().parents[1] / "config" / "small.yml"

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_dir = Path(tmpdir) / "artifacts"
            model.compile(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )
            got = model.run(
                x,
                backend=Backend.LATTIGO,
                config_path=config_path,
                artifact_dir=artifact_dir,
            )

        ref = model.double()(x).flatten()
        self.assertTrue(torch.allclose(ref, got, atol=1e-6, rtol=1e-6))
