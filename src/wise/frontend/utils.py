from __future__ import annotations

import math

import einops
import torch

from wise.ir import Layout

__all__ = [
    "convert_from_bchw",
    "convert_to_bchw",
    "pad_to_kN",
]


def pad_to_kN(arr: torch.Tensor, N: int) -> torch.Tensor:
    assert arr.ndim == 1
    n = len(arr)
    k = math.ceil(n / N)
    if n >= k * N:
        return arr
    return torch.nn.functional.pad(arr, (0, k * N - n), mode="constant", value=0)


def _reshape_bchw_input(
    x: torch.Tensor,
    *,
    batch: int,
    channels: int,
    height: int,
    width: int,
    name: str,
) -> torch.Tensor:
    expected = batch * channels * height * width
    if x.numel() != expected:
        raise ValueError(
            f"{name} expected {expected} values for BCHW=({batch}, {channels}, {height}, {width}), "
            f"got shape {tuple(x.shape)} with {x.numel()} values"
        )
    return x.reshape(batch, channels, height, width)


def _pad_bchw_to_logical(
    x: torch.Tensor,
    *,
    batch: int,
    C: int,
    H: int,
    W: int,
    C_real: int,
    H_real: int,
    W_real: int,
) -> torch.Tensor:
    x = _reshape_bchw_input(
        x,
        batch=batch,
        channels=C_real,
        height=H_real,
        width=W_real,
        name="convert_from_bchw",
    )
    if (C, H, W) == (C_real, H_real, W_real):
        return x

    padded = x.new_zeros((batch, C, H, W))
    padded[:, :C_real, :H_real, :W_real] = x
    return padded


def _reshape_packed_input(
    x: torch.Tensor,
    *,
    layout: Layout,
    name: str,
) -> torch.Tensor:
    expected = layout.B * layout.C * layout.H * layout.W
    if x.numel() != expected:
        raise ValueError(
            f"{name} expected {expected} packed values for layout={layout}, "
            f"got shape {tuple(x.shape)} with {x.numel()} values"
        )
    cg = layout.C // math.prod(layout.gap)
    ht, wt = layout.tilesize
    return x.reshape(
        ht,
        wt,
        layout.batchsize[0],
        cg,
        layout.batchsize[1],
        layout.H // ht,
        layout.gap[0],
        layout.W // wt,
        layout.gap[1],
        layout.batchsize[2],
    )


def _layout_rearrange_kwargs(layout: Layout) -> dict[str, int]:
    ht, wt = layout.tilesize
    go, gi = layout.gap
    return {
        "bo": layout.batchsize[0],
        "bi": layout.batchsize[1],
        "bI": layout.batchsize[2],
        "cg": layout.C // (go * gi),
        "go": go,
        "gi": gi,
        "hi": layout.H // ht,
        "wi": layout.W // wt,
        "ht": ht,
        "wt": wt,
    }


def _pack_bchw_to_layout(x: torch.Tensor, layout: Layout) -> torch.Tensor:
    return einops.rearrange(
        x,
        "(bo bi bI) (cg go gi) (hi ht) (wi wt) -> ht wt bo cg bi hi go wi gi bI",
        **_layout_rearrange_kwargs(layout),
    )


def _unpack_layout_to_bchw(x: torch.Tensor, layout: Layout) -> torch.Tensor:
    return einops.rearrange(
        x,
        "ht wt bo cg bi hi go wi gi bI -> (bo bi bI) (cg go gi) (hi ht) (wi wt)",
        **_layout_rearrange_kwargs(layout),
    )


def convert_from_bchw(x: torch.Tensor, layout: Layout) -> torch.Tensor:
    total_batch = layout.B
    x = _pad_bchw_to_logical(
        x,
        batch=total_batch,
        C=layout.C,
        H=layout.H,
        W=layout.W,
        C_real=layout.C_real,
        H_real=layout.H_real,
        W_real=layout.W_real,
    )
    return _pack_bchw_to_layout(x, layout).flatten()


def convert_to_bchw(x: torch.Tensor, layout: Layout) -> torch.Tensor:
    packed = _reshape_packed_input(x, layout=layout, name="convert_to_bchw")
    unpacked = _unpack_layout_to_bchw(packed, layout)
    return unpacked[:, :layout.C_real, :layout.H_real, :layout.W_real].contiguous().flatten()
