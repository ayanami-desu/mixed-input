from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPORTER_PATH = REPO_ROOT / "ml" / "tools" / "export_decoder_coreml.py"


class _FakeTensor:
    def __init__(self, values: list[float], floating: bool = True) -> None:
        self.values = list(values)
        self._floating = floating

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return _FakeTensor([float(v) for v in self.values], floating=True)

    def cpu(self) -> _FakeTensor:
        return self

    def is_floating_point(self) -> bool:
        return self._floating

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeTensor) and self.values == other.values and self._floating == other._floating


_EXECUTION_SENTINEL: list[str] = []


def _record_rce(marker: str) -> str:
    _EXECUTION_SENTINEL.append(marker)
    return marker


class _ArbitraryPicklePayload:
    def __reduce__(self):
        return (_record_rce, ("pwned",))


class _RestrictedUnpickler(pickle.Unpickler):
    """Simulates PyTorch weights_only=True by allowing only _FakeTensor and rejecting arbitrary globals."""

    def find_class(self, module: str, name: str):
        if module == __name__ and name == "_FakeTensor":
            return _FakeTensor
        raise pickle.UnpicklingError(f"Weights only load failed: unsupported global {module}.{name}")


def _build_stub_modules():
    load_calls: list[dict] = []

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _FakeTensor
    torch_mod.set_grad_enabled = lambda _enabled: None
    torch_mod.equal = lambda a, b: a == b

    def _fake_torch_load(path, map_location=None, weights_only=False):
        load_calls.append({"path": path, "map_location": map_location, "weights_only": weights_only})
        with open(path, "rb") as fh:
            if weights_only:
                return _RestrictedUnpickler(fh).load()
            return pickle.load(fh)

    torch_mod.load = _fake_torch_load

    torch_nn = types.ModuleType("torch.nn")
    torch_nn.Module = object
    torch_nn_f = types.ModuleType("torch.nn.functional")
    torch_mod.nn = torch_nn
    torch_nn.functional = torch_nn_f

    ct_mod = types.ModuleType("coremltools")
    ct_models = types.ModuleType("coremltools.models")
    ct_models.MLModel = object
    ct_mod.models = ct_models
    ct_opt = types.ModuleType("coremltools.optimize")
    ct_opt_cm = types.ModuleType("coremltools.optimize.coreml")
    ct_opt.coreml = ct_opt_cm
    ct_mod.optimize = ct_opt

    np_mod = types.ModuleType("numpy")

    stubs = {
        "torch": torch_mod,
        "torch.nn": torch_nn,
        "torch.nn.functional": torch_nn_f,
        "coremltools": ct_mod,
        "coremltools.models": ct_models,
        "coremltools.optimize": ct_opt,
        "coremltools.optimize.coreml": ct_opt_cm,
        "numpy": np_mod,
    }
    return stubs, load_calls


def _import_exporter_with_stubs():
    stubs, load_calls = _build_stub_modules()
    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location("_test_export_decoder_coreml_mod", EXPORTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, load_calls
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


class ExportDecoderCoreMLSafeLoadTests(unittest.TestCase):
    def setUp(self) -> None:
        _EXECUTION_SENTINEL.clear()
        self.mod, self.load_calls = _import_exporter_with_stubs()

    def test_source_enforces_weights_only_true_on_all_torch_load_calls(self) -> None:
        tree = ast.parse(EXPORTER_PATH.read_text(encoding="utf-8"))
        torch_load_calls: list[ast.Call] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                torch_load_calls.append(node)

        self.assertGreaterEqual(len(torch_load_calls), 1)
        for call in torch_load_calls:
            kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
            self.assertIn("weights_only", kw)
            self.assertIsInstance(kw["weights_only"], ast.Constant)
            self.assertIs(kw["weights_only"].value, True)

    def test_rejects_arbitrary_pickle_payload_without_executing_or_falling_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "malicious.pt"
            with open(ckpt, "wb") as fh:
                pickle.dump({"model_config": {}, "model": _ArbitraryPicklePayload()}, fh)

            with self.assertRaises(pickle.UnpicklingError) as ctx:
                self.mod.load_checkpoint(ckpt)

            self.assertEqual(_EXECUTION_SENTINEL, [])
            self.assertEqual(len(self.load_calls), 1)
            self.assertIs(self.load_calls[0]["weights_only"], True)
            self.assertIn("weights_only=True", str(ctx.exception))
            self.assertIn("--config-json", str(ctx.exception))

    def test_rejects_legacy_non_primitive_config_without_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "legacy_namespace.pt"
            with open(ckpt, "wb") as fh:
                pickle.dump(
                    {
                        "model_config": argparse.Namespace(d_model=64),
                        "model": {"tok_emb.weight": _FakeTensor([1.0, 2.0])},
                    },
                    fh,
                )

            with self.assertRaises(pickle.UnpicklingError):
                self.mod.load_checkpoint(ckpt)

            self.assertEqual(len(self.load_calls), 1)
            self.assertIs(self.load_calls[0]["weights_only"], True)

    def test_loads_standard_dict_checkpoint_and_prepares_state_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "decoder_best.pt"
            payload = {
                "model_config": {
                    "n_layers": 2,
                    "d_model": 64,
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "ffn_dim": 128,
                    "vocab_size": 1000,
                },
                "model": {
                    "_orig_mod.tok_emb.weight": _FakeTensor([1.0, 2.0]),
                    "final_norm": _FakeTensor([1.0]),
                    "cos": _FakeTensor([0.0]),
                },
            }
            with open(ckpt, "wb") as fh:
                pickle.dump(payload, fh)

            cfg, raw_sd = self.mod.load_checkpoint(ckpt)
            sd, untied = self.mod.prepare_state_dict(raw_sd, cfg)

            self.assertEqual(len(self.load_calls), 1)
            self.assertIs(self.load_calls[0]["weights_only"], True)
            self.assertEqual(cfg["d_model"], 64)
            self.assertFalse(untied)
            self.assertIn("tok_emb.weight", sd)
            self.assertIn("cn_head.weight", sd)
            self.assertNotIn("cos", sd)

    def test_loads_weights_only_checkpoint_with_external_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_data = {"n_layers": 2, "d_model": 64, "vocab_size": 512, "untied_cn_head": True}
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            raw_ckpt = Path(tmp) / "weights_only_raw.pt"
            with open(raw_ckpt, "wb") as fh:
                pickle.dump({"tok_emb.weight": _FakeTensor([0.5, 1.5])}, fh)

            cfg, raw_sd = self.mod.load_checkpoint(raw_ckpt, config_json=cfg_path)
            self.assertEqual(cfg, cfg_data)
            self.assertEqual(list(raw_sd.keys()), ["tok_emb.weight"])

            wrapped_ckpt = Path(tmp) / "weights_only_wrapped.pt"
            with open(wrapped_ckpt, "wb") as fh:
                pickle.dump({"model": {"tok_emb.weight": _FakeTensor([2.5, 3.5])}}, fh)

            cfg2, raw_sd2 = self.mod.load_checkpoint(wrapped_ckpt, config_json=cfg_path)
            self.assertEqual(cfg2, cfg_data)
            self.assertEqual(raw_sd2["tok_emb.weight"], _FakeTensor([2.5, 3.5]))

    def test_validates_checkpoint_and_config_structures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            cases = [
                ("non_dict_root.pt", [1, 2, 3], None, "to be a dict"),
                ("missing_config.pt", {"model": {"w": _FakeTensor([1.0])}}, None, "missing 'model_config'"),
                ("non_dict_config.pt", {"model_config": "bad", "model": {"w": _FakeTensor([1.0])}}, None, "model_config"),
                ("missing_model.pt", {"model_config": {}}, None, "missing 'model'"),
                ("empty_model.pt", {"model_config": {}, "model": {}}, None, "non-empty dict"),
                ("non_tensor_weight.pt", {"model_config": {}, "model": {"w": [1.0, 2.0]}}, None, "torch.Tensor"),
            ]
            for filename, obj, cfg_file, expected_msg in cases:
                path = root / filename
                with open(path, "wb") as fh:
                    pickle.dump(obj, fh)
                with self.subTest(case=filename):
                    with self.assertRaises(ValueError) as ctx:
                        self.mod.load_checkpoint(path, config_json=cfg_file)
                    self.assertIn(expected_msg, str(ctx.exception))

            bad_cfg = root / "bad_config.json"
            bad_cfg.write_text("[1, 2, 3]", encoding="utf-8")
            valid_raw = root / "valid_raw.pt"
            with open(valid_raw, "wb") as fh:
                pickle.dump({"w": _FakeTensor([1.0])}, fh)
            with self.assertRaises(ValueError) as ctx:
                self.mod.load_checkpoint(valid_raw, config_json=bad_cfg)
            self.assertIn("JSON object", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
