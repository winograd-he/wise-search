import unittest
from pathlib import Path
import sys
import math

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wise.ir import (
    avgpool_diagonalize,
    DiagMethod,
    fc_diagonalize,
    Layout,
    NumDiagsJob,
    num_diags,
    num_diags_batch,
    rust_bindings_available,
    toeplitz_diagonalize,
    winograd2233_diagonalize,
)


def _b_total(layout: Layout) -> int:
    return layout.batchsize[0] * layout.batchsize[1] * layout.batchsize[2]


def _physical_slot(layout: Layout, b: int, c: int, h: int, w: int) -> int:
    b0, b1, b2 = layout.batchsize
    ht, wt = layout.tilesize
    g1, g2 = layout.gap

    cg_dim = layout.C // (g1 * g2)
    hi_dim = layout.H // ht
    wi_dim = layout.W // wt

    b_i = b % b2
    b_tmp = b // b2
    bi = b_tmp % b1
    bo = b_tmp // b1

    g2i = c % g2
    c_tmp = c // g2
    g1i = c_tmp % g1
    cg = c_tmp // g1

    ht_i = h % ht
    hi = h // ht

    wt_i = w % wt
    wi = w // wt

    return (
        ((((((((ht_i * wt + wt_i) * b0 + bo) * cg_dim + cg) * b1 + bi) * hi_dim + hi) * g1 + g1i) * wi_dim + wi) * g2 + g2i) * b2 + b_i
    )


def _reference_toeplitz_diagonalize(
    in_layout: Layout,
    out_layout: Layout,
    r: int,
    s: int,
    stride: int,
    kernel: np.ndarray,
    n_slots: int,
) -> dict[str, object]:
    matrix_height = _b_total(out_layout) * out_layout.C * out_layout.H * out_layout.W
    matrix_width = _b_total(in_layout) * in_layout.C * in_layout.H * in_layout.W
    t_rows = math.ceil(matrix_height / n_slots)
    t_cols = math.ceil(matrix_width / n_slots)

    if t_rows == 1:
        block_height = 1 << (matrix_height - 1).bit_length()
        output_rotations = int(math.log2(n_slots // block_height))
    else:
        block_height = n_slots
        output_rotations = 0

    diags = {(br, bc): {} for br in range(t_rows) for bc in range(t_cols)}
    h_radius = r // 2
    w_radius = s // 2

    for b in range(_b_total(in_layout)):
        for m in range(out_layout.C_real):
            for oh in range(out_layout.H_real):
                for ow in range(out_layout.W_real):
                    row = _physical_slot(out_layout, b, m, oh, ow)
                    br = row // n_slots
                    lr = row - br * n_slots

                    for c in range(in_layout.C_real):
                        for kh in range(r):
                            ih = oh * stride + kh - h_radius
                            if ih < 0 or ih >= in_layout.H_real:
                                continue
                            for kw in range(s):
                                iw = ow * stride + kw - w_radius
                                if iw < 0 or iw >= in_layout.W_real:
                                    continue

                                val = float(kernel[m, c, kh, kw])
                                if val == 0.0:
                                    continue

                                col = _physical_slot(in_layout, b, c, ih, iw)
                                bc = col // n_slots
                                lc = col - bc * n_slots
                                diag = (lc - lr) % block_height
                                j_index = (lc - diag) % n_slots

                                block = diags[(br, bc)]
                                row_vec = block.setdefault(diag, [0.0] * n_slots)
                                row_vec[j_index] = val

    return {
        "diags": diags,
        "T_rows": t_rows,
        "T_cols": t_cols,
        "output_rotations": output_rotations,
    }


_WINOGRAD2233_A_KRON = [
    [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, -1, -1, 0, 1, -1, -1, 0, 1, -1, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 0, -1, -1, -1, 0, -1, -1, -1, 0],
    [0, 0, 0, 0, 0, 1, -1, -1, 0, -1, 1, 1, 0, -1, 1, 1],
]

_WINOGRAD2233_B_KRON = [
    [1, 0, -1, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0, 0, -1, -1, 0, 0, 0, 0, 0],
    [0, -1, 1, 0, 0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 0],
    [0, 1, 0, -1, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, -1, 0, 1, 0, -1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, -1, 1, 0, 0, -1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, -1, 0, 1, 0, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, -1, 0, 1, 0, 1, 0, -1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, -1, -1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, -1, 0, 0, -1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, -1, 0, 1, 0, 1, 0, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, -1, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, -1, -1, 0],
    [0, 0, 0, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 1, -1, 0],
    [0, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, -1, 0, 1],
]

_WINOGRAD2233_G_KRON = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, -0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0],
        [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
        [0.25, -0.25, 0.25, 0.25, -0.25, 0.25, 0.25, -0.25, 0.25],
        [0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5],
        [0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0],
        [0.25, 0.25, 0.25, -0.25, -0.25, -0.25, 0.25, 0.25, 0.25],
        [0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25],
        [0.0, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _reference_winograd2233_diagonalize(
    in_layout: Layout,
    out_layout: Layout,
    r: int,
    s: int,
    stride: int,
    kernel: np.ndarray,
    n_slots: int,
) -> dict[str, object]:
    ht = wt = 2
    matrix_height = _b_total(out_layout) * out_layout.C * (out_layout.H // ht) * (out_layout.W // wt)
    matrix_width = _b_total(in_layout) * in_layout.C * (in_layout.H // ht) * (in_layout.W // wt)
    t_rows = math.ceil(matrix_height / n_slots)
    t_cols = math.ceil(matrix_width / n_slots)

    if t_rows == 1:
        block_height = 1 << (matrix_height - 1).bit_length()
        output_rotations = int(math.log2(n_slots // block_height))
    else:
        block_height = n_slots
        output_rotations = 0

    base_diags = {(br, bc): {} for br in range(t_rows) for bc in range(t_cols)}

    for b in range(_b_total(in_layout)):
        for m in range(out_layout.C_real):
            for oh in range(0, out_layout.H_real, ht):
                for ow in range(0, out_layout.W_real, wt):
                    row = _physical_slot(out_layout, b, m, oh, ow)
                    br = row // n_slots
                    lr = row - br * n_slots

                    for c in range(in_layout.C_real):
                        col = _physical_slot(in_layout, b, c, oh, ow)
                        bc = col // n_slots
                        lc = col - bc * n_slots
                        diag = (lc - lr) % block_height
                        j_index = (lc - diag) % n_slots

                        block = base_diags[(br, bc)]
                        row_vec = block.setdefault(diag, [0] * n_slots)
                        row_vec[j_index] = m * in_layout.C + c + 1

    g_tilde = np.zeros((out_layout.C_real * in_layout.C, 16), dtype=np.float64)
    for m in range(out_layout.C_real):
        for c in range(in_layout.C_real):
            g_tilde[m * in_layout.C + c, :] = _WINOGRAD2233_G_KRON @ kernel[m, c].reshape(-1)

    diagss: list[dict[tuple[int, int], dict[int, list[float]]]] = []
    for t in range(16):
        diags_t = {}
        for br in range(t_rows):
            for bc in range(t_cols):
                block = {}
                for diag, row_ids in base_diags[(br, bc)].items():
                    block[diag] = [
                        0.0 if encoded == 0 else float(g_tilde[encoded - 1, t])
                        for encoded in row_ids
                    ]
                diags_t[(br, bc)] = block
        diagss.append(diags_t)

    alpha_h, alpha_w = ht + r - 1, wt + s - 1
    pad_h, pad_w = (r - 1) // 2, (s - 1) // 2
    step_w = in_layout.gap[1] * in_layout.batchsize[2]
    step_h = (in_layout.W // wt) * in_layout.gap[0] * in_layout.gap[1] * in_layout.batchsize[2]
    i2c_target = [[] for _ in range(ht * wt)]
    i2c_offset = [[] for _ in range(ht * wt)]
    for u in range(alpha_h):
        for v in range(alpha_w):
            dh = u - pad_h
            dw = v - pad_w
            rh = dh % ht
            rw = dw % wt
            ch = dh // ht
            cw = dw // wt
            source_cipher = rh * wt + rw
            target_cipher = u * alpha_w + v
            offset = ch * step_h + cw * step_w
            i2c_target[source_cipher].append(target_cipher)
            i2c_offset[source_cipher].append(offset)

    return {
        "diagss": diagss,
        "T_rows": t_rows,
        "T_cols": t_cols,
        "output_rotations": output_rotations,
        "R": r,
        "S": s,
        "Ht": ht,
        "Wt": wt,
        "i2c_target": i2c_target,
        "i2c_offset": i2c_offset,
        "A_kron": _WINOGRAD2233_A_KRON,
        "B_kron": _WINOGRAD2233_B_KRON,
    }


def _infer_avgpool_padding(in_real: int, out_real: int, k: int, stride: int) -> int:
    matches = []
    for padding in range(k // 2 + 1):
        span = in_real + 2 * padding - k
        if span < 0:
            continue
        if span // stride + 1 == out_real:
            matches.append(padding)

    if len(matches) != 1:
        raise ValueError(
            "avgpool padding inference is ambiguous: "
            f"in_real={in_real}, out_real={out_real}, kernel={k}, stride={stride}, matches={matches}"
        )
    return matches[0]


def _reference_avgpool_num_diags(
    in_layout: Layout,
    out_layout: Layout,
    r: int,
    s: int,
    stride: int,
    n_slots: int,
) -> int:
    matrix_height = _b_total(out_layout) * out_layout.C * out_layout.H * out_layout.W
    matrix_width = _b_total(in_layout) * in_layout.C * in_layout.H * in_layout.W
    t_rows = math.ceil(matrix_height / n_slots)

    if t_rows == 1:
        block_height = 1 << (matrix_height - 1).bit_length()
    else:
        block_height = n_slots

    pad_h = _infer_avgpool_padding(in_layout.H_real, out_layout.H_real, r, stride)
    pad_w = _infer_avgpool_padding(in_layout.W_real, out_layout.W_real, s, stride)
    diags: set[tuple[int, int, int]] = set()

    for b in range(_b_total(in_layout)):
        for c in range(out_layout.C_real):
            for oh in range(out_layout.H_real):
                for ow in range(out_layout.W_real):
                    row = _physical_slot(out_layout, b, c, oh, ow)
                    br = row // n_slots
                    lr = row - br * n_slots

                    for kh in range(r):
                        ih = oh * stride - pad_h + kh
                        if ih < 0 or ih >= in_layout.H_real:
                            continue
                        for kw in range(s):
                            iw = ow * stride - pad_w + kw
                            if iw < 0 or iw >= in_layout.W_real:
                                continue

                            col = _physical_slot(in_layout, b, c, ih, iw)
                            bc = col // n_slots
                            lc = col - bc * n_slots
                            diag = (lc - lr) % block_height
                            diags.add((br, bc, diag))

    return len(diags)


def _reference_avgpool_num_diags_with_padding(
    in_layout: Layout,
    out_layout: Layout,
    r: int,
    s: int,
    stride: int,
    pad_h: int,
    pad_w: int,
    n_slots: int,
) -> int:
    matrix_height = _b_total(out_layout) * out_layout.C * out_layout.H * out_layout.W
    t_rows = math.ceil(matrix_height / n_slots)

    if t_rows == 1:
        block_height = 1 << (matrix_height - 1).bit_length()
    else:
        block_height = n_slots

    diags: set[tuple[int, int, int]] = set()

    for b in range(_b_total(in_layout)):
        for c in range(out_layout.C_real):
            for oh in range(out_layout.H_real):
                for ow in range(out_layout.W_real):
                    row = _physical_slot(out_layout, b, c, oh, ow)
                    br = row // n_slots
                    lr = row - br * n_slots

                    for kh in range(r):
                        ih = oh * stride - pad_h + kh
                        if ih < 0 or ih >= in_layout.H_real:
                            continue
                        for kw in range(s):
                            iw = ow * stride - pad_w + kw
                            if iw < 0 or iw >= in_layout.W_real:
                                continue

                            col = _physical_slot(in_layout, b, c, ih, iw)
                            bc = col // n_slots
                            lc = col - bc * n_slots
                            diag = (lc - lr) % block_height
                            diags.add((br, bc, diag))

    return len(diags)


def _reference_avgpool_diagonalize(
    in_layout: Layout,
    out_layout: Layout,
    r: int,
    s: int,
    stride: int,
    n_slots: int,
) -> dict[str, object]:
    matrix_height = _b_total(out_layout) * out_layout.C * out_layout.H * out_layout.W
    matrix_width = _b_total(in_layout) * in_layout.C * in_layout.H * in_layout.W
    t_rows = math.ceil(matrix_height / n_slots)
    t_cols = math.ceil(matrix_width / n_slots)

    if t_rows == 1:
        block_height = 1 << (matrix_height - 1).bit_length()
        output_rotations = int(math.log2(n_slots // block_height))
    else:
        block_height = n_slots
        output_rotations = 0

    pad_h = _infer_avgpool_padding(in_layout.H_real, out_layout.H_real, r, stride)
    pad_w = _infer_avgpool_padding(in_layout.W_real, out_layout.W_real, s, stride)
    diags = {(br, bc): {} for br in range(t_rows) for bc in range(t_cols)}
    scale = 1.0 / (r * s)

    for b in range(_b_total(in_layout)):
        for c in range(out_layout.C_real):
            for oh in range(out_layout.H_real):
                for ow in range(out_layout.W_real):
                    row = _physical_slot(out_layout, b, c, oh, ow)
                    br = row // n_slots
                    lr = row - br * n_slots

                    for kh in range(r):
                        ih = oh * stride - pad_h + kh
                        if ih < 0 or ih >= in_layout.H_real:
                            continue
                        for kw in range(s):
                            iw = ow * stride - pad_w + kw
                            if iw < 0 or iw >= in_layout.W_real:
                                continue

                            col = _physical_slot(in_layout, b, c, ih, iw)
                            bc = col // n_slots
                            lc = col - bc * n_slots
                            diag = (lc - lr) % block_height
                            j_index = (lc - diag) % n_slots

                            block = diags[(br, bc)]
                            row_vec = block.setdefault(diag, [0.0] * n_slots)
                            row_vec[j_index] = scale

    return {
        "diags": diags,
        "T_rows": t_rows,
        "T_cols": t_cols,
        "output_rotations": output_rotations,
    }


def _reference_fc_diagonalize(
    in_layout: Layout,
    out_layout: Layout,
    weight: np.ndarray,
    n_slots: int,
) -> dict[str, object]:
    matrix_height = _b_total(out_layout) * out_layout.C * out_layout.H * out_layout.W
    matrix_width = _b_total(in_layout) * in_layout.C * in_layout.H * in_layout.W
    t_rows = math.ceil(matrix_height / n_slots)
    t_cols = math.ceil(matrix_width / n_slots)

    if t_rows == 1:
        block_height = 1 << (matrix_height - 1).bit_length()
        output_rotations = int(math.log2(n_slots // block_height))
    else:
        block_height = n_slots
        output_rotations = 0

    expected_shape = (
        out_layout.C_real * out_layout.H_real * out_layout.W_real,
        in_layout.C_real * in_layout.H_real * in_layout.W_real,
    )
    if weight.shape != expected_shape:
        raise ValueError(f"expected weight shape {expected_shape}, got {weight.shape}")

    diags = {(br, bc): {} for br in range(t_rows) for bc in range(t_cols)}

    for b in range(_b_total(in_layout)):
        for oc in range(out_layout.C_real):
            for oh in range(out_layout.H_real):
                for ow in range(out_layout.W_real):
                    out_feature = ((oc * out_layout.H_real + oh) * out_layout.W_real) + ow
                    row = _physical_slot(out_layout, b, oc, oh, ow)
                    br = row // n_slots
                    lr = row - br * n_slots

                    for ic in range(in_layout.C_real):
                        for ih in range(in_layout.H_real):
                            for iw in range(in_layout.W_real):
                                in_feature = ((ic * in_layout.H_real + ih) * in_layout.W_real) + iw
                                val = float(weight[out_feature, in_feature])
                                if val == 0.0:
                                    continue

                                col = _physical_slot(in_layout, b, ic, ih, iw)
                                bc = col // n_slots
                                lc = col - bc * n_slots
                                diag = (lc - lr) % block_height
                                j_index = (lc - diag) % n_slots

                                block = diags[(br, bc)]
                                row_vec = block.setdefault(diag, [0.0] * n_slots)
                                row_vec[j_index] = val

    return {
        "diags": diags,
        "T_rows": t_rows,
        "T_cols": t_cols,
        "output_rotations": output_rotations,
    }


class RustBindingApiTests(unittest.TestCase):
    def test_job_normalizes_python_friendly_inputs(self):
        job = NumDiagsJob(
            in_layout=Layout(C=64, H=64, W=64),
            out_layout=Layout(C=64, H=64, W=64),
            method="toeplitz",
            kernel_size=3,
            stride=(1, 1),
        )

        self.assertEqual(job.method, DiagMethod.TOEPLITZ)
        self.assertEqual(job.kernel_size, (3, 3))
        self.assertEqual(job.stride, 1)
        self.assertEqual(job.r, 3)
        self.assertEqual(job.s, 3)

    def test_num_diags_batch_smoke(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        job = NumDiagsJob(
            in_layout=Layout(C=64, H=64, W=64),
            out_layout=Layout(C=64, H=64, W=64),
            method=DiagMethod.TOEPLITZ,
            kernel_size=(3, 3),
            stride=1,
        )

        self.assertEqual(num_diags_batch([job], n_slots=1 << 15, num_workers=1), [4608])
        self.assertEqual(
            num_diags(
                job.in_layout,
                job.out_layout,
                job.method,
                job.kernel_size,
                stride=job.stride,
                n_slots=1 << 15,
                num_workers=1,
            ),
            4608,
        )

    def test_toeplitz_diagonalize_matches_python_reference(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=4,
            H=4,
            W=4,
            C_real=3,
            H_real=3,
            W_real=3,
            tilesize=(2, 2),
            gap=(2, 2),
        )
        out_layout = Layout(
            C=4,
            H=4,
            W=4,
            C_real=2,
            H_real=3,
            W_real=3,
            tilesize=(2, 2),
            gap=(2, 2),
        )
        kernel = np.arange(2 * 3 * 3 * 3, dtype=np.float64).reshape(2, 3, 3, 3)
        kernel[0, 1, 1, 1] = 0.0
        n_slots = 32

        got = toeplitz_diagonalize(
            in_layout,
            out_layout,
            3,
            3,
            1,
            kernel,
            n_slots=n_slots,
        )
        expected = _reference_toeplitz_diagonalize(
            in_layout,
            out_layout,
            3,
            3,
            1,
            kernel,
            n_slots,
        )

        self.assertEqual(got, expected)

    def test_toeplitz_diagonalize_default_n_slots_matches_explicit(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=8,
            H=2,
            W=2,
            C_real=6,
            H_real=2,
            W_real=2,
            gap=(2, 2),
        )
        out_layout = Layout(
            C=4,
            H=2,
            W=2,
            C_real=2,
            H_real=2,
            W_real=2,
            gap=(2, 2),
        )
        kernel = np.arange(2 * 6, dtype=np.float64).reshape(2, 6, 1, 1)

        got_default = toeplitz_diagonalize(
            in_layout,
            out_layout,
            1,
            1,
            1,
            kernel,
        )
        got_explicit = toeplitz_diagonalize(
            in_layout,
            out_layout,
            1,
            1,
            1,
            kernel,
            n_slots=32,
        )

        self.assertEqual(got_default, got_explicit)

    def test_winograd2233_diagonalize_matches_python_reference(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=4,
            H=4,
            W=4,
            C_real=3,
            H_real=4,
            W_real=4,
            tilesize=(2, 2),
            gap=(2, 2),
        )
        out_layout = Layout(
            C=4,
            H=4,
            W=4,
            C_real=2,
            H_real=4,
            W_real=4,
            tilesize=(2, 2),
            gap=(2, 2),
        )
        kernel = np.arange(2 * 3 * 3 * 3, dtype=np.float64).reshape(2, 3, 3, 3)
        kernel[1, 2, 0, 1] = 0.0
        n_slots = 32

        got = winograd2233_diagonalize(
            in_layout,
            out_layout,
            3,
            3,
            1,
            kernel,
            n_slots=n_slots,
        )
        expected = _reference_winograd2233_diagonalize(
            in_layout,
            out_layout,
            3,
            3,
            1,
            kernel,
            n_slots,
        )

        self.assertEqual(got, expected)

    def test_winograd2233_diagonalize_default_n_slots_matches_explicit(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=4,
            H=2,
            W=2,
            C_real=2,
            H_real=2,
            W_real=2,
            tilesize=(2, 2),
            gap=(2, 2),
        )
        out_layout = Layout(
            C=4,
            H=2,
            W=2,
            C_real=2,
            H_real=2,
            W_real=2,
            tilesize=(2, 2),
            gap=(2, 2),
        )
        kernel = np.arange(2 * 2 * 3 * 3, dtype=np.float64).reshape(2, 2, 3, 3)

        got_default = winograd2233_diagonalize(
            in_layout,
            out_layout,
            3,
            3,
            1,
            kernel,
        )
        got_explicit = winograd2233_diagonalize(
            in_layout,
            out_layout,
            3,
            3,
            1,
            kernel,
            n_slots=4,
        )

        self.assertEqual(got_default, got_explicit)

    def test_winograd2233_diagonalize_supports_nontrivial_inner_batch(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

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
        kernel = np.arange(16 * 16 * 3 * 3, dtype=np.float64).reshape(16, 16, 3, 3)

        got = winograd2233_diagonalize(
            in_layout,
            out_layout,
            3,
            3,
            1,
            kernel,
            n_slots=1024,
        )
        expected = _reference_winograd2233_diagonalize(
            in_layout,
            out_layout,
            3,
            3,
            1,
            kernel,
            1024,
        )

        self.assertEqual(got["i2c_target"], expected["i2c_target"])
        self.assertEqual(got["i2c_offset"], expected["i2c_offset"])

    def test_avgpool_num_diags_matches_python_reference(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=4,
            H=4,
            W=4,
            C_real=3,
            H_real=4,
            W_real=4,
            tilesize=(2, 2),
            gap=(2, 2),
        )
        out_layout = Layout(
            C=4,
            H=2,
            W=2,
            C_real=3,
            H_real=2,
            W_real=2,
            tilesize=(1, 1),
            gap=(2, 2),
        )
        n_slots = 32

        got = num_diags(
            in_layout,
            out_layout,
            DiagMethod.AVGPOOL,
            (2, 2),
            stride=2,
            n_slots=n_slots,
            num_workers=1,
        )
        expected = _reference_avgpool_num_diags(
            in_layout,
            out_layout,
            2,
            2,
            2,
            n_slots,
        )

        self.assertEqual(got, expected)

    def test_avgpool_diagonalize_matches_python_reference(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=4,
            H=4,
            W=4,
            C_real=3,
            H_real=4,
            W_real=4,
            tilesize=(2, 2),
            gap=(2, 2),
        )
        out_layout = Layout(
            C=4,
            H=2,
            W=2,
            C_real=3,
            H_real=2,
            W_real=2,
            tilesize=(1, 1),
            gap=(2, 2),
        )
        n_slots = 32

        got = avgpool_diagonalize(
            in_layout,
            out_layout,
            2,
            2,
            2,
            n_slots=n_slots,
        )
        expected = _reference_avgpool_diagonalize(
            in_layout,
            out_layout,
            2,
            2,
            2,
            n_slots,
        )

        self.assertEqual(got, expected)

    def test_avgpool_diagonalize_default_n_slots_matches_explicit(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=4,
            H=2,
            W=2,
            C_real=2,
            H_real=2,
            W_real=2,
            gap=(2, 2),
        )
        out_layout = Layout(
            C=4,
            H=1,
            W=1,
            C_real=2,
            H_real=1,
            W_real=1,
            gap=(2, 2),
        )

        got_default = avgpool_diagonalize(
            in_layout,
            out_layout,
            2,
            2,
            2,
        )
        got_explicit = avgpool_diagonalize(
            in_layout,
            out_layout,
            2,
            2,
            2,
            n_slots=16,
        )

        self.assertEqual(got_default, got_explicit)

    def test_avgpool_explicit_padding_resolves_ambiguous_inference(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=512,
            H=8,
            W=8,
            C_real=512,
            H_real=7,
            W_real=7,
            tilesize=(1, 1),
            gap=(1, 1),
        )
        out_layout = Layout(
            C=512,
            H=1,
            W=1,
            C_real=512,
            H_real=1,
            W_real=1,
            tilesize=(1, 1),
            gap=(1, 1),
        )
        n_slots = 32768

        with self.assertRaises(ValueError):
            num_diags(
                in_layout,
                out_layout,
                DiagMethod.AVGPOOL,
                (7, 7),
                stride=7,
                n_slots=n_slots,
                num_workers=1,
            )

        got = num_diags(
            in_layout,
            out_layout,
            DiagMethod.AVGPOOL,
            (7, 7),
            stride=7,
            padding=(0, 0),
            n_slots=n_slots,
            num_workers=1,
        )
        expected = _reference_avgpool_num_diags_with_padding(
            in_layout,
            out_layout,
            7,
            7,
            7,
            0,
            0,
            n_slots,
        )
        self.assertEqual(got, expected)

        diag = avgpool_diagonalize(
            in_layout,
            out_layout,
            7,
            7,
            7,
            padding=(0, 0),
            n_slots=n_slots,
        )
        self.assertEqual(diag["T_rows"], 1)
        self.assertEqual(diag["T_cols"], 1)

    def test_fc_diagonalize_matches_python_reference(self):
        if not rust_bindings_available():
            self.skipTest("Rust bindings are not built in this environment")

        in_layout = Layout(
            C=4,
            H=4,
            W=4,
            C_real=3,
            H_real=3,
            W_real=3,
            tilesize=(2, 2),
        )
        out_layout = Layout(
            C=4,
            H=1,
            W=1,
            C_real=2,
            H_real=1,
            W_real=1,
        )
        weight = np.arange(2 * 27, dtype=np.float64).reshape(2, 27)
        weight[1, 5] = 0.0
        n_slots = 32

        got = fc_diagonalize(in_layout, out_layout, weight, n_slots=n_slots)
        expected = _reference_fc_diagonalize(in_layout, out_layout, weight, n_slots)

        self.assertEqual(got, expected)
