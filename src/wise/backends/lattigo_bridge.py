from __future__ import annotations

import ctypes
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..he_config import HEConfig


class LattigoError(RuntimeError):
    pass


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_library_candidates() -> list[Path]:
    root = _project_root()
    names = [
        "libwise_lattigo_bindings.so",
        "libwise_lattigo_bindings.dylib",
        "wise_lattigo_bindings.dll",
    ]
    return [root / "build" / name for name in names]


def _resolve_library_path(library_path: str | os.PathLike[str] | None) -> Path:
    if library_path is not None:
        path = Path(library_path).expanduser().resolve()
        if not path.exists():
            raise LattigoError(f"shared library not found: {path}")
        return path

    env_path = os.getenv("WISE_LATTIGO_BRIDGE_LIB")
    if env_path:
        path = Path(env_path).expanduser().resolve()
        if not path.exists():
            raise LattigoError(f"WISE_LATTIGO_BRIDGE_LIB points to a missing file: {path}")
        return path

    for candidate in _default_library_candidates():
        if candidate.exists():
            return candidate

    raise LattigoError(
        "shared library not found. Build it first with "
        "./scripts/build_lattigo_bindings.sh or set WISE_LATTIGO_BRIDGE_LIB."
    )


def _as_float64_array(values: Any) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_double) | None]:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64).reshape(-1))
    if arr.size == 0:
        return arr, None
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _as_int32_array(values: Any) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_int) | None]:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.int32).reshape(-1))
    if arr.size == 0:
        return arr, None
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _as_uint64_array(values: Any) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_uint64) | None]:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.uint64).reshape(-1))
    if arr.size == 0:
        return arr, None
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


class _BridgeLibrary:
    def __init__(self, library_path: str | os.PathLike[str] | None = None) -> None:
        path = _resolve_library_path(library_path)
        self.path = path
        self.lib = ctypes.CDLL(str(path))

        self.lib.LattigoInit.argtypes = [ctypes.c_char_p]
        self.lib.LattigoInit.restype = ctypes.c_void_p

        self.lib.LattigoGetContextInfo.argtypes = [ctypes.c_uint64]
        self.lib.LattigoGetContextInfo.restype = ctypes.c_void_p

        self.lib.LattigoResetRuntimeStats.argtypes = [ctypes.c_uint64]
        self.lib.LattigoResetRuntimeStats.restype = ctypes.c_void_p

        self.lib.LattigoGetRuntimeStats.argtypes = [ctypes.c_uint64]
        self.lib.LattigoGetRuntimeStats.restype = ctypes.c_void_p

        self.lib.LattigoCloseContext.argtypes = [ctypes.c_uint64]
        self.lib.LattigoCloseContext.restype = ctypes.c_void_p

        self.lib.LattigoEncryptRealVector.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        self.lib.LattigoEncryptRealVector.restype = ctypes.c_void_p

        self.lib.LattigoDecryptRealVector.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoDecryptRealVector.restype = ctypes.c_void_p

        self.lib.LattigoCiphertextInfo.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoCiphertextInfo.restype = ctypes.c_void_p

        self.lib.LattigoFreeCiphertext.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoFreeCiphertext.restype = ctypes.c_void_p

        self.lib.LattigoAddCipher.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoAddCipher.restype = ctypes.c_void_p

        self.lib.LattigoSubCipher.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoSubCipher.restype = ctypes.c_void_p

        self.lib.LattigoAddPlainVector.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
        ]
        self.lib.LattigoAddPlainVector.restype = ctypes.c_void_p

        self.lib.LattigoMulPlainVector.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
        ]
        self.lib.LattigoMulPlainVector.restype = ctypes.c_void_p

        self.lib.LattigoMulCipher.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoMulCipher.restype = ctypes.c_void_p

        self.lib.LattigoRotate.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
        self.lib.LattigoRotate.restype = ctypes.c_void_p

        self.lib.LattigoDropLevel.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
        self.lib.LattigoDropLevel.restype = ctypes.c_void_p

        self.lib.LattigoBootstrap.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoBootstrap.restype = ctypes.c_void_p

        self.lib.LattigoPrepareBootstrapper.argtypes = [ctypes.c_uint64]
        self.lib.LattigoPrepareBootstrapper.restype = ctypes.c_void_p

        self.lib.LattigoSaveContextMaterial.argtypes = [ctypes.c_uint64, ctypes.c_char_p]
        self.lib.LattigoSaveContextMaterial.restype = ctypes.c_void_p

        self.lib.LattigoLoadContextMaterial.argtypes = [ctypes.c_uint64, ctypes.c_char_p]
        self.lib.LattigoLoadContextMaterial.restype = ctypes.c_void_p

        self.lib.LattigoEncodePlainVector.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        self.lib.LattigoEncodePlainVector.restype = ctypes.c_void_p

        self.lib.LattigoPlaintextInfo.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoPlaintextInfo.restype = ctypes.c_void_p

        self.lib.LattigoFreePlaintext.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoFreePlaintext.restype = ctypes.c_void_p

        self.lib.LattigoAddPlaintext.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoAddPlaintext.restype = ctypes.c_void_p

        self.lib.LattigoMulPlaintext.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoMulPlaintext.restype = ctypes.c_void_p

        self.lib.LattigoSavePlaintext.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
        self.lib.LattigoSavePlaintext.restype = ctypes.c_void_p

        self.lib.LattigoLoadPlaintext.argtypes = [ctypes.c_uint64, ctypes.c_char_p]
        self.lib.LattigoLoadPlaintext.restype = ctypes.c_void_p

        self.lib.LattigoEvalMonomialPoly.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
        ]
        self.lib.LattigoEvalMonomialPoly.restype = ctypes.c_void_p

        self.lib.LattigoEvalChebyshev.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self.lib.LattigoEvalChebyshev.restype = ctypes.c_void_p

        self.lib.LattigoCreateLinearTransform.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.LattigoCreateLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoEnsureLinearTransformKeys.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint64,
        ]
        self.lib.LattigoEnsureLinearTransformKeys.restype = ctypes.c_void_p

        self.lib.LattigoEvaluateLinearTransformsMany.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]
        self.lib.LattigoEvaluateLinearTransformsMany.restype = ctypes.c_void_p

        self.lib.LattigoDeleteLinearTransform.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoDeleteLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoSaveLinearTransform.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
        self.lib.LattigoSaveLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoLoadLinearTransform.argtypes = [ctypes.c_uint64, ctypes.c_char_p]
        self.lib.LattigoLoadLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoCreateGroupedLinearTransform.argtypes = [
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint64,
        ]
        self.lib.LattigoCreateGroupedLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoEnsureGroupedLinearTransformKeys.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoEnsureGroupedLinearTransformKeys.restype = ctypes.c_void_p

        self.lib.LattigoEvaluateGroupedLinearTransform.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        self.lib.LattigoEvaluateGroupedLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoPrepareGroupedLinearTransformInputs.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        self.lib.LattigoPrepareGroupedLinearTransformInputs.restype = ctypes.c_void_p

        self.lib.LattigoEvaluatePreparedGroupedLinearTransform.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        self.lib.LattigoEvaluatePreparedGroupedLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoDeleteGroupedLinearTransform.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoDeleteGroupedLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoDeletePreparedGroupedLinearTransform.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.LattigoDeletePreparedGroupedLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoSaveGroupedLinearTransform.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p]
        self.lib.LattigoSaveGroupedLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoLoadGroupedLinearTransform.argtypes = [ctypes.c_uint64, ctypes.c_char_p]
        self.lib.LattigoLoadGroupedLinearTransform.restype = ctypes.c_void_p

        self.lib.LattigoFreeCString.argtypes = [ctypes.c_void_p]
        self.lib.LattigoFreeCString.restype = None

    def _call_json(self, func_name: str, *args: Any) -> Any:
        func = getattr(self.lib, func_name)
        raw_ptr = func(*args)
        if not raw_ptr:
            raise LattigoError(f"{func_name} returned a null pointer")

        try:
            raw_bytes = ctypes.cast(raw_ptr, ctypes.c_char_p).value
            if raw_bytes is None:
                raise LattigoError(f"{func_name} returned an empty response")
            payload = json.loads(raw_bytes.decode("utf-8"))
        finally:
            self.lib.LattigoFreeCString(raw_ptr)

        if not payload.get("ok"):
            raise LattigoError(payload.get("error", f"{func_name} failed"))
        return payload.get("data")

    def init_context(self, config: Mapping[str, Any]) -> dict[str, Any]:
        payload = json.dumps(dict(config)).encode("utf-8")
        return self._call_json("LattigoInit", ctypes.c_char_p(payload))

    def get_context_info(self, handle: int) -> dict[str, Any]:
        return self._call_json("LattigoGetContextInfo", ctypes.c_uint64(handle))

    def reset_runtime_stats(self, handle: int) -> dict[str, Any]:
        return self._call_json("LattigoResetRuntimeStats", ctypes.c_uint64(handle))

    def get_runtime_stats(self, handle: int) -> dict[str, Any]:
        return self._call_json("LattigoGetRuntimeStats", ctypes.c_uint64(handle))

    def close_context(self, handle: int) -> dict[str, Any]:
        return self._call_json("LattigoCloseContext", ctypes.c_uint64(handle))

    def encrypt_real_vector(self, handle: int, values: Any, level: int) -> dict[str, Any]:
        arr, ptr = _as_float64_array(values)
        return self._call_json(
            "LattigoEncryptRealVector",
            ctypes.c_uint64(handle),
            ptr,
            ctypes.c_uint64(arr.size),
            ctypes.c_int(level),
        )

    def decrypt_real_vector(self, handle: int, ciphertext_handle: int) -> np.ndarray:
        values = self._call_json(
            "LattigoDecryptRealVector",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
        )
        return np.ascontiguousarray(np.asarray(values, dtype=np.float64))

    def ciphertext_info(self, handle: int, ciphertext_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoCiphertextInfo",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
        )

    def free_ciphertext(self, handle: int, ciphertext_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoFreeCiphertext",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
        )

    def add_cipher(self, handle: int, lhs: int, rhs: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoAddCipher",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(lhs),
            ctypes.c_uint64(rhs),
        )

    def sub_cipher(self, handle: int, lhs: int, rhs: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoSubCipher",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(lhs),
            ctypes.c_uint64(rhs),
        )

    def add_plain_vector(self, handle: int, ciphertext_handle: int, values: Any) -> dict[str, Any]:
        arr, ptr = _as_float64_array(values)
        return self._call_json(
            "LattigoAddPlainVector",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            ptr,
            ctypes.c_uint64(arr.size),
        )

    def mul_plain_vector(self, handle: int, ciphertext_handle: int, values: Any) -> dict[str, Any]:
        arr, ptr = _as_float64_array(values)
        return self._call_json(
            "LattigoMulPlainVector",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            ptr,
            ctypes.c_uint64(arr.size),
        )

    def mul_cipher(self, handle: int, lhs: int, rhs: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoMulCipher",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(lhs),
            ctypes.c_uint64(rhs),
        )

    def rotate(self, handle: int, ciphertext_handle: int, offset: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoRotate",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            ctypes.c_int(offset),
        )

    def drop_level(self, handle: int, ciphertext_handle: int, levels: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoDropLevel",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            ctypes.c_int(levels),
        )

    def bootstrap(self, handle: int, ciphertext_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoBootstrap",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
        )

    def prepare_bootstrapper(self, handle: int) -> dict[str, Any]:
        return self._call_json("LattigoPrepareBootstrapper", ctypes.c_uint64(handle))

    def save_context_material(self, handle: int, directory: str | os.PathLike[str]) -> dict[str, Any]:
        payload = str(Path(directory)).encode("utf-8")
        return self._call_json("LattigoSaveContextMaterial", ctypes.c_uint64(handle), ctypes.c_char_p(payload))

    def load_context_material(self, handle: int, directory: str | os.PathLike[str]) -> dict[str, Any]:
        payload = str(Path(directory)).encode("utf-8")
        return self._call_json("LattigoLoadContextMaterial", ctypes.c_uint64(handle), ctypes.c_char_p(payload))

    def encode_plain_vector(self, handle: int, values: Any, level: int) -> dict[str, Any]:
        arr, ptr = _as_float64_array(values)
        return self._call_json(
            "LattigoEncodePlainVector",
            ctypes.c_uint64(handle),
            ptr,
            ctypes.c_uint64(arr.size),
            ctypes.c_int(level),
        )

    def plaintext_info(self, handle: int, plaintext_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoPlaintextInfo",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(plaintext_handle),
        )

    def free_plaintext(self, handle: int, plaintext_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoFreePlaintext",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(plaintext_handle),
        )

    def add_plaintext(self, handle: int, ciphertext_handle: int, plaintext_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoAddPlaintext",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            ctypes.c_uint64(plaintext_handle),
        )

    def mul_plaintext(self, handle: int, ciphertext_handle: int, plaintext_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoMulPlaintext",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            ctypes.c_uint64(plaintext_handle),
        )

    def save_plaintext(self, handle: int, plaintext_handle: int, path: str | os.PathLike[str]) -> dict[str, Any]:
        payload = str(Path(path)).encode("utf-8")
        return self._call_json(
            "LattigoSavePlaintext",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(plaintext_handle),
            ctypes.c_char_p(payload),
        )

    def load_plaintext(self, handle: int, path: str | os.PathLike[str]) -> dict[str, Any]:
        payload = str(Path(path)).encode("utf-8")
        return self._call_json(
            "LattigoLoadPlaintext",
            ctypes.c_uint64(handle),
            ctypes.c_char_p(payload),
        )

    def eval_monomial_poly(self, handle: int, ciphertext_handle: int, coeffs: Any) -> dict[str, Any]:
        arr, ptr = _as_float64_array(coeffs)
        return self._call_json(
            "LattigoEvalMonomialPoly",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            ptr,
            ctypes.c_uint64(arr.size),
        )

    def eval_chebyshev(
        self,
        handle: int,
        ciphertext_handle: int,
        coeffs: Any,
        *,
        interval_a: float,
        interval_b: float,
    ) -> dict[str, Any]:
        arr, ptr = _as_float64_array(coeffs)
        return self._call_json(
            "LattigoEvalChebyshev",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            ptr,
            ctypes.c_uint64(arr.size),
            ctypes.c_double(interval_a),
            ctypes.c_double(interval_b),
        )

    def create_linear_transform(
        self,
        handle: int,
        diag_indices: Any,
        diag_data: Any,
        *,
        level: int,
        bsgs_ratio: int,
    ) -> dict[str, Any]:
        idx_arr, idx_ptr = _as_int32_array(diag_indices)
        data_arr, data_ptr = _as_float64_array(diag_data)
        return self._call_json(
            "LattigoCreateLinearTransform",
            ctypes.c_uint64(handle),
            idx_ptr,
            ctypes.c_uint64(idx_arr.size),
            data_ptr,
            ctypes.c_uint64(data_arr.size),
            ctypes.c_int(level),
            ctypes.c_int(bsgs_ratio),
        )

    def ensure_linear_transform_keys(
        self,
        handle: int,
        transform_handles: Any,
        extra_rotations: Any,
    ) -> dict[str, Any]:
        handle_arr, handle_ptr = _as_uint64_array(transform_handles)
        rot_arr, rot_ptr = _as_int32_array(extra_rotations)
        return self._call_json(
            "LattigoEnsureLinearTransformKeys",
            ctypes.c_uint64(handle),
            handle_ptr,
            ctypes.c_uint64(handle_arr.size),
            rot_ptr,
            ctypes.c_uint64(rot_arr.size),
        )

    def evaluate_linear_transforms_many(
        self,
        handle: int,
        ciphertext_handle: int,
        transform_handles: Any,
    ) -> Any:
        handle_arr, handle_ptr = _as_uint64_array(transform_handles)
        return self._call_json(
            "LattigoEvaluateLinearTransformsMany",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(ciphertext_handle),
            handle_ptr,
            ctypes.c_uint64(handle_arr.size),
        )

    def delete_linear_transform(self, handle: int, transform_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoDeleteLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(transform_handle),
        )

    def save_linear_transform(
        self,
        handle: int,
        transform_handle: int,
        path: str | os.PathLike[str],
    ) -> dict[str, Any]:
        payload = str(Path(path)).encode("utf-8")
        return self._call_json(
            "LattigoSaveLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(transform_handle),
            ctypes.c_char_p(payload),
        )

    def load_linear_transform(self, handle: int, path: str | os.PathLike[str]) -> dict[str, Any]:
        payload = str(Path(path)).encode("utf-8")
        return self._call_json(
            "LattigoLoadLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_char_p(payload),
        )

    def create_grouped_linear_transform(
        self,
        handle: int,
        spec: Mapping[str, Any],
        diag_data: Any,
    ) -> dict[str, Any]:
        payload = json.dumps(dict(spec)).encode("utf-8")
        data_arr, data_ptr = _as_float64_array(diag_data)
        return self._call_json(
            "LattigoCreateGroupedLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_char_p(payload),
            data_ptr,
            ctypes.c_uint64(data_arr.size),
        )

    def ensure_grouped_linear_transform_keys(self, handle: int, grouped_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoEnsureGroupedLinearTransformKeys",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(grouped_handle),
        )

    def evaluate_grouped_linear_transform(
        self,
        handle: int,
        ciphertext_handles: Any,
        grouped_handle: int,
    ) -> Any:
        ct_arr, ct_ptr = _as_uint64_array(ciphertext_handles)
        return self._call_json(
            "LattigoEvaluateGroupedLinearTransform",
            ctypes.c_uint64(handle),
            ct_ptr,
            ctypes.c_uint64(ct_arr.size),
            ctypes.c_uint64(grouped_handle),
        )

    def prepare_grouped_linear_transform_inputs(
        self,
        handle: int,
        ciphertext_handles: Any,
        grouped_handle: int,
    ) -> Any:
        ct_arr, ct_ptr = _as_uint64_array(ciphertext_handles)
        return self._call_json(
            "LattigoPrepareGroupedLinearTransformInputs",
            ctypes.c_uint64(handle),
            ct_ptr,
            ctypes.c_uint64(ct_arr.size),
            ctypes.c_uint64(grouped_handle),
        )

    def evaluate_prepared_grouped_linear_transform(
        self,
        handle: int,
        prepared_handle: int,
        grouped_handle: int,
    ) -> Any:
        return self._call_json(
            "LattigoEvaluatePreparedGroupedLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(prepared_handle),
            ctypes.c_uint64(grouped_handle),
        )

    def delete_grouped_linear_transform(self, handle: int, grouped_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoDeleteGroupedLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(grouped_handle),
        )

    def delete_prepared_grouped_linear_transform(self, handle: int, prepared_handle: int) -> dict[str, Any]:
        return self._call_json(
            "LattigoDeletePreparedGroupedLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(prepared_handle),
        )

    def save_grouped_linear_transform(
        self,
        handle: int,
        grouped_handle: int,
        path: str | os.PathLike[str],
    ) -> dict[str, Any]:
        payload = str(Path(path)).encode("utf-8")
        return self._call_json(
            "LattigoSaveGroupedLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_uint64(grouped_handle),
            ctypes.c_char_p(payload),
        )

    def load_grouped_linear_transform(self, handle: int, path: str | os.PathLike[str]) -> dict[str, Any]:
        payload = str(Path(path)).encode("utf-8")
        return self._call_json(
            "LattigoLoadGroupedLinearTransform",
            ctypes.c_uint64(handle),
            ctypes.c_char_p(payload),
        )


@dataclass
class LattigoContext:
    handle: int
    info: dict[str, Any]
    _bridge: _BridgeLibrary
    _closed: bool = False

    def refresh(self) -> dict[str, Any]:
        self.info = self._bridge.get_context_info(self.handle)
        return self.info

    def reset_runtime_stats(self) -> dict[str, Any]:
        return self._bridge.reset_runtime_stats(self.handle)

    def get_runtime_stats(self) -> dict[str, Any]:
        return self._bridge.get_runtime_stats(self.handle)

    def encrypt(self, values: Any, *, level: int) -> dict[str, Any]:
        return self._bridge.encrypt_real_vector(self.handle, values, level)

    def decrypt(self, ciphertext_handle: int) -> np.ndarray:
        return self._bridge.decrypt_real_vector(self.handle, ciphertext_handle)

    def ciphertext_info(self, ciphertext_handle: int) -> dict[str, Any]:
        return self._bridge.ciphertext_info(self.handle, ciphertext_handle)

    def free_ciphertext(self, ciphertext_handle: int) -> None:
        self._bridge.free_ciphertext(self.handle, ciphertext_handle)

    def add_cipher(self, lhs: int, rhs: int) -> dict[str, Any]:
        return self._bridge.add_cipher(self.handle, lhs, rhs)

    def sub_cipher(self, lhs: int, rhs: int) -> dict[str, Any]:
        return self._bridge.sub_cipher(self.handle, lhs, rhs)

    def add_plain(self, ciphertext_handle: int, values: Any) -> dict[str, Any]:
        return self._bridge.add_plain_vector(self.handle, ciphertext_handle, values)

    def mul_plain(self, ciphertext_handle: int, values: Any) -> dict[str, Any]:
        return self._bridge.mul_plain_vector(self.handle, ciphertext_handle, values)

    def mul_cipher(self, lhs: int, rhs: int) -> dict[str, Any]:
        return self._bridge.mul_cipher(self.handle, lhs, rhs)

    def rotate(self, ciphertext_handle: int, *, offset: int) -> dict[str, Any]:
        return self._bridge.rotate(self.handle, ciphertext_handle, offset)

    def drop_level(self, ciphertext_handle: int, *, levels: int) -> dict[str, Any]:
        return self._bridge.drop_level(self.handle, ciphertext_handle, levels)

    def bootstrap(self, ciphertext_handle: int) -> dict[str, Any]:
        return self._bridge.bootstrap(self.handle, ciphertext_handle)

    def prepare_bootstrapper(self) -> dict[str, Any]:
        return self._bridge.prepare_bootstrapper(self.handle)

    def save_context_material(self, directory: str | os.PathLike[str]) -> dict[str, Any]:
        return self._bridge.save_context_material(self.handle, directory)

    def load_context_material(self, directory: str | os.PathLike[str]) -> dict[str, Any]:
        return self._bridge.load_context_material(self.handle, directory)

    def encode_plain(self, values: Any, *, level: int) -> dict[str, Any]:
        return self._bridge.encode_plain_vector(self.handle, values, level)

    def plaintext_info(self, plaintext_handle: int) -> dict[str, Any]:
        return self._bridge.plaintext_info(self.handle, plaintext_handle)

    def free_plaintext(self, plaintext_handle: int) -> None:
        self._bridge.free_plaintext(self.handle, plaintext_handle)

    def add_plaintext(self, ciphertext_handle: int, plaintext_handle: int) -> dict[str, Any]:
        return self._bridge.add_plaintext(self.handle, ciphertext_handle, plaintext_handle)

    def mul_plaintext(self, ciphertext_handle: int, plaintext_handle: int) -> dict[str, Any]:
        return self._bridge.mul_plaintext(self.handle, ciphertext_handle, plaintext_handle)

    def save_plaintext(self, plaintext_handle: int, path: str | os.PathLike[str]) -> dict[str, Any]:
        return self._bridge.save_plaintext(self.handle, plaintext_handle, path)

    def load_plaintext(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        return self._bridge.load_plaintext(self.handle, path)

    def eval_monomial_poly(
        self,
        ciphertext_handle: int,
        coeffs: Any,
        *,
        include_stats: bool = False,
    ) -> dict[str, Any]:
        payload = self._bridge.eval_monomial_poly(self.handle, ciphertext_handle, coeffs)
        if include_stats:
            return dict(payload or {})
        return dict(payload or {})

    def eval_chebyshev(
        self,
        ciphertext_handle: int,
        coeffs: Any,
        *,
        interval_a: float,
        interval_b: float,
        include_stats: bool = False,
    ) -> dict[str, Any]:
        payload = self._bridge.eval_chebyshev(
            self.handle,
            ciphertext_handle,
            coeffs,
            interval_a=interval_a,
            interval_b=interval_b,
        )
        if include_stats:
            return dict(payload or {})
        return dict(payload or {})

    def create_linear_transform(
        self,
        diag_indices: Any,
        diag_data: Any,
        *,
        level: int,
        bsgs_ratio: int = 1,
    ) -> dict[str, Any]:
        return self._bridge.create_linear_transform(
            self.handle,
            diag_indices,
            diag_data,
            level=level,
            bsgs_ratio=bsgs_ratio,
        )

    def ensure_linear_transform_keys(
        self,
        transform_handles: Any,
        extra_rotations: Any = (),
    ) -> dict[str, Any]:
        return self._bridge.ensure_linear_transform_keys(
            self.handle,
            transform_handles,
            extra_rotations,
        )

    def evaluate_linear_transforms_many(
        self,
        ciphertext_handle: int,
        transform_handles: Any,
        *,
        include_stats: bool = False,
    ) -> Any:
        payload = self._bridge.evaluate_linear_transforms_many(
            self.handle,
            ciphertext_handle,
            transform_handles,
        )
        if include_stats:
            if isinstance(payload, dict):
                return {
                    "outputs": list(payload.get("outputs") or []),
                    "stats": dict(payload.get("stats") or {}),
                }
            return {"outputs": list(payload or []), "stats": {}}
        if isinstance(payload, dict):
            return list(payload.get("outputs") or [])
        return list(payload or [])

    def delete_linear_transform(self, transform_handle: int) -> dict[str, Any]:
        return self._bridge.delete_linear_transform(self.handle, transform_handle)

    def save_linear_transform(self, transform_handle: int, path: str | os.PathLike[str]) -> dict[str, Any]:
        return self._bridge.save_linear_transform(self.handle, transform_handle, path)

    def load_linear_transform(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        return self._bridge.load_linear_transform(self.handle, path)

    def create_grouped_linear_transform(
        self,
        spec: Mapping[str, Any],
        diag_data: Any,
    ) -> dict[str, Any]:
        return self._bridge.create_grouped_linear_transform(self.handle, spec, diag_data)

    def ensure_grouped_linear_transform_keys(self, grouped_handle: int) -> dict[str, Any]:
        return self._bridge.ensure_grouped_linear_transform_keys(self.handle, grouped_handle)

    def evaluate_grouped_linear_transform(
        self,
        ciphertext_handles: Any,
        grouped_handle: int,
        *,
        include_stats: bool = False,
    ) -> Any:
        payload = self._bridge.evaluate_grouped_linear_transform(
            self.handle,
            ciphertext_handles,
            grouped_handle,
        )
        if include_stats:
            if isinstance(payload, dict):
                return {
                    "outputs": list(payload.get("outputs") or []),
                    "stats": dict(payload.get("stats") or {}),
                }
            return {"outputs": list(payload or []), "stats": {}}
        if isinstance(payload, dict):
            return list(payload.get("outputs") or [])
        return list(payload or [])

    def prepare_grouped_linear_transform_inputs(
        self,
        ciphertext_handles: Any,
        grouped_handle: int,
    ) -> dict[str, Any]:
        return self._bridge.prepare_grouped_linear_transform_inputs(
            self.handle,
            ciphertext_handles,
            grouped_handle,
        )

    def evaluate_prepared_grouped_linear_transform(
        self,
        prepared_handle: int,
        grouped_handle: int,
    ) -> dict[str, Any]:
        return dict(
            self._bridge.evaluate_prepared_grouped_linear_transform(
                self.handle,
                prepared_handle,
                grouped_handle,
            )
            or {}
        )

    def delete_grouped_linear_transform(self, grouped_handle: int) -> dict[str, Any]:
        return self._bridge.delete_grouped_linear_transform(self.handle, grouped_handle)

    def delete_prepared_grouped_linear_transform(self, prepared_handle: int) -> dict[str, Any]:
        return self._bridge.delete_prepared_grouped_linear_transform(self.handle, prepared_handle)

    def save_grouped_linear_transform(self, grouped_handle: int, path: str | os.PathLike[str]) -> dict[str, Any]:
        return self._bridge.save_grouped_linear_transform(self.handle, grouped_handle, path)

    def load_grouped_linear_transform(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        return self._bridge.load_grouped_linear_transform(self.handle, path)

    def close(self) -> None:
        if self._closed:
            return
        self._bridge.close_context(self.handle)
        self._closed = True

    def __enter__(self) -> "LattigoContext":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def init_context(
    config: Mapping[str, Any],
    *,
    library_path: str | os.PathLike[str] | None = None,
) -> LattigoContext:
    bridge = _BridgeLibrary(library_path)
    info = bridge.init_context(config)
    handle = int(info["handle"])
    return LattigoContext(handle=handle, info=info, _bridge=bridge)


def _lookup(mapping: Mapping[str, Any], *names: str) -> Any:
    normalized = {str(key).strip().lower().replace("-", "_"): value for key, value in mapping.items()}
    for name in names:
        key = name.strip().lower().replace("-", "_")
        if key in normalized:
            return normalized[key]
    raise KeyError(f"Missing required config key; expected one of {names!r}")


def wise_he_config_to_lattigo_init_config(he_config: HEConfig) -> dict[str, Any]:
    ckks = he_config.ckks
    log_default_scale = _lookup(
        ckks,
        "LogDefaultScale",
        "log_default_scale",
        "logDefaultScale",
        "LogScale",
        "log_scale",
        "logScale",
    )

    init_cfg: dict[str, Any] = {
        "scheme": "ckks",
        "ckks": {
            "log_n": int(_lookup(ckks, "LogN", "log_n", "logN")),
            "log_q": [int(v) for v in _lookup(ckks, "LogQ", "log_q", "logQ")],
            "log_default_scale": int(log_default_scale),
            "ring_type": str(ckks.get("RingType", ckks.get("ring_type", ckks.get("ringType", "standard")))),
        },
    }

    log_p = ckks.get("LogP", ckks.get("log_p", ckks.get("logP")))
    if log_p is not None:
        init_cfg["ckks"]["log_p"] = [int(v) for v in log_p]

    if he_config.bootstrap is not None:
        init_cfg["boot_params"] = dict(he_config.bootstrap)

    return init_cfg
