#!/home/jyh/project/wise-iccad/.venv/bin/python3
# run  := python3 search.py
# dir  := .
# kid  :=

import math
import numpy as np
from wise.ir.layout import Layout, LayoutIndexer
import scipy.sparse as sp
from tqdm.auto import tqdm

def conv2d_toeplitz(in_order, out_order, R, S, stride, kernel, bn_a=1.0, bn_b=0.0, out_scale=1.0, out_offset=0.0, in_scale=1.0, in_offset=0.0):

    def reform(x, C):
        if isinstance(x, np.ndarray):
            if x.ndim != 1 or x.shape[0] != C:
                raise ValueError(f"BatchNorm parameter shape mismatch: expected ({C},), got {x.shape}")
            return x
        else:
            return np.array([x] * C)

    bn_a = reform(bn_a, out_order.C)
    bn_b = reform(bn_b, out_order.C)

    out_scale = reform(out_scale, out_order.C)
    out_offset = reform(out_offset, out_order.C)
    in_scale = reform(in_scale, in_order.C)
    in_offset = reform(in_offset, in_order.C)

    outs = np.zeros((out_order.B * out_order.C * out_order.H * out_order.W))
    outo = np.zeros((out_order.B * out_order.C * out_order.H * out_order.W))
    ino = np.zeros((in_order.B * in_order.C * in_order.H * in_order.W))
    ins = np.zeros((in_order.B * in_order.C * in_order.H * in_order.W))
    bns = np.zeros((out_order.B * out_order.C * out_order.H * out_order.W))
    bno = np.zeros((out_order.B * out_order.C * out_order.H * out_order.W))

    for b in range(in_order.B):
        for c in range(in_order.C):
            for h in range(in_order.H):
                for w in range(in_order.W):
                    idx = in_order.idx(bi=b, ci=c, hi=h, wi=w)
                    ins[idx] = in_scale[c]
                    ino[idx] = in_offset[c]
    for b in range(out_order.B):
        for c in range(out_order.C):
            for h in range(out_order.H):
                for w in range(out_order.W):
                    idx = out_order.idx(bi=b, ci=c, hi=h, wi=w)
                    outs[idx] = out_scale[c]
                    outo[idx] = out_offset[c]
                    if c < out_order.C_real and h < out_order.H_real and w < out_order.W_real:
                        bns[idx] = bn_a[c]
                        bno[idx] = bn_b[c]

    assert in_order.B == out_order.B

    def window(b, m, h, w):
        cols, data = [], []
        flop = 0
        for c in range(in_order.C_real):
            for h_off in range(-(R // 2), R // 2 + 1):
                for w_off in range(-(S // 2), S // 2 + 1):
                    if 0 <= h + h_off < in_order.H_real and 0 <= w + w_off < in_order.W_real:
                        idx = int(in_order.idx(bi=b, ci=c, hi=h + h_off, wi=w + w_off))
                        val = kernel[m, c, h_off + R // 2, w_off + S // 2]
                        flop += 1
                        cols.append(idx)
                        data.append(val)
        return cols, data, flop

    B, C, M, H, W = in_order.B, in_order.C, out_order.C, in_order.H, in_order.W

    data, rows, cols = [], [], []

    pbar = tqdm(total=B * out_order.C_real * out_order.H_real * out_order.W_real, desc="conv2d toeplitz")

    total_flop = 0
    for b in range(B):
        for m in range(out_order.C_real):
            for h in range(out_order.H_real):
                for w in range(out_order.W_real):
                    r = out_order.idx(bi=b, ci=m, hi=h, wi=w)
                    cs, ds, flop = window(b, m, h * stride, w * stride)
                    total_flop += flop
                    assert len(cs) == len(ds)
                    rows.extend([int(r)] * len(cs))
                    cols.extend(cs)
                    data.extend(ds)
                    pbar.update(1)
    print(f"Total FLOP: {total_flop}")

    pbar.close()

    mat = sp.csr_matrix((data, (rows, cols)), shape=(B * M * H // stride * W // stride, B * C * H * W))

    bias = -outs * (mat @ (ino / ins)) * bns + outs * bno + outo

    mat = mat.tocsr()
    inv_ins = 1.0 / ins
    m_csc = mat.tocsc()
    m_csc.data *= np.repeat(inv_ins, np.diff(m_csc.indptr))
    mat = m_csc.tocsr()
    mat.data *= np.repeat(outs, np.diff(mat.indptr))
    mat.data *= np.repeat(bns, np.diff(mat.indptr))

    mat.eliminate_zeros()

    return mat, bias

def num_diags(mat, n_slots):
    H, W = mat.shape
    # assert H % n_slots == 0 and W % n_slots == 0
    Br, Bc = math.ceil(H / n_slots), math.ceil(W / n_slots)

    coo = mat.tocoo()
    mask = coo.data != 0
    r = coo.row[mask]
    c = coo.col[mask]

    br = r // n_slots
    bc = c // n_slots
    rl = r % n_slots
    cl = c % n_slots
    d = (cl - rl) % n_slots

    present = np.zeros((Br, Bc, n_slots), dtype=bool)
    present[br, bc, d] = True

    counts = present.sum(axis=2).astype(np.int32)
    return counts

def main():
    n_slots = 2**15
    in_order = LayoutIndexer(Layout(C=64, H=64, W=64))
    out_order = LayoutIndexer(Layout(C=64, H=64, W=64))
    kernel = np.random.rand(out_order.C_real, in_order.C_real, 3, 3)
    mat, bias = conv2d_toeplitz(in_order, out_order, R=3, S=3, stride=1, kernel=kernel)

    print(num_diags(mat, n_slots))

if __name__ == "__main__":
    main()
