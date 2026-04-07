use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

#[pyclass(module = "toeplitz_num_diags_rs", frozen, skip_from_py_object)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Layout {
    #[pyo3(get)]
    pub c: usize,
    #[pyo3(get)]
    pub h: usize,
    #[pyo3(get)]
    pub w: usize,

    #[pyo3(get)]
    pub c_real: usize,
    #[pyo3(get)]
    pub h_real: usize,
    #[pyo3(get)]
    pub w_real: usize,

    #[pyo3(get)]
    pub batchsize: (usize, usize, usize),
    #[pyo3(get)]
    pub tilesize: (usize, usize),
    #[pyo3(get)]
    pub gap: (usize, usize),
}

impl Layout {
    #[inline(always)]
    fn b_total(&self) -> usize {
        self.batchsize.0 * self.batchsize.1 * self.batchsize.2
    }

    #[inline(always)]
    fn tile_h(&self) -> usize {
        self.tilesize.0
    }

    #[inline(always)]
    fn tile_w(&self) -> usize {
        self.tilesize.1
    }

    #[inline(always)]
    fn nht_internal(&self) -> usize {
        self.h / self.tile_h()
    }

    #[inline(always)]
    fn nwt_internal(&self) -> usize {
        self.w / self.tile_w()
    }

    fn validate(&self) -> Result<(), String> {
        if self.c == 0 || self.h == 0 || self.w == 0 {
            return Err("c, h, w must all be > 0".to_string());
        }
        if self.c_real == 0 || self.h_real == 0 || self.w_real == 0 {
            return Err("c_real, h_real, w_real must all be > 0".to_string());
        }
        if self.c_real > self.c || self.h_real > self.h || self.w_real > self.w {
            return Err("c_real/h_real/w_real must be <= c/h/w".to_string());
        }
        if self.batchsize.0 == 0 || self.batchsize.1 == 0 || self.batchsize.2 == 0 {
            return Err("each batchsize component must be > 0".to_string());
        }
        if self.tilesize.0 == 0 || self.tilesize.1 == 0 {
            return Err("tilesize components must be > 0".to_string());
        }
        if self.gap.0 == 0 || self.gap.1 == 0 {
            return Err("gap components must be > 0".to_string());
        }

        let gap_prod = self.gap.0 * self.gap.1;
        if self.c % gap_prod != 0 {
            return Err(format!(
                "c ({}) must be divisible by gap[0] * gap[1] ({})",
                self.c, gap_prod
            ));
        }
        if self.h % self.tilesize.0 != 0 {
            return Err(format!(
                "h ({}) must be divisible by tilesize[0] ({})",
                self.h, self.tilesize.0
            ));
        }
        if self.w % self.tilesize.1 != 0 {
            return Err(format!(
                "w ({}) must be divisible by tilesize[1] ({})",
                self.w, self.tilesize.1
            ));
        }

        let total = self
            .b_total()
            .checked_mul(self.c)
            .and_then(|x| x.checked_mul(self.h))
            .and_then(|x| x.checked_mul(self.w))
            .ok_or_else(|| "layout size overflowed usize".to_string())?;

        if total > u32::MAX as usize {
            return Err(format!(
                "layout has {} slots, which exceeds u32::MAX ({})",
                total,
                u32::MAX
            ));
        }

        Ok(())
    }
}

#[pymethods]
impl Layout {
    #[new]
    #[pyo3(signature = (c, h, w, c_real=None, h_real=None, w_real=None, batchsize=(1, 1, 1), tilesize=(1, 1), gap=(1, 1)))]
    fn py_new(
        c: usize,
        h: usize,
        w: usize,
        c_real: Option<usize>,
        h_real: Option<usize>,
        w_real: Option<usize>,
        batchsize: (usize, usize, usize),
        tilesize: (usize, usize),
        gap: (usize, usize),
    ) -> PyResult<Self> {
        let layout = Self {
            c,
            h,
            w,
            c_real: c_real.unwrap_or(c),
            h_real: h_real.unwrap_or(h),
            w_real: w_real.unwrap_or(w),
            batchsize,
            tilesize,
            gap,
        };
        layout.validate().map_err(PyValueError::new_err)?;
        Ok(layout)
    }

    #[getter]
    fn b(&self) -> usize {
        self.b_total()
    }

    #[getter]
    fn ht(&self) -> usize {
        self.tile_h()
    }

    #[getter]
    fn wt(&self) -> usize {
        self.tile_w()
    }

    #[getter]
    fn nht(&self) -> usize {
        self.nht_internal()
    }

    #[getter]
    fn nwt(&self) -> usize {
        self.nwt_internal()
    }

    fn __repr__(&self) -> String {
        format!(
            "Layout(c={}, h={}, w={}, c_real={}, h_real={}, w_real={}, batchsize={:?}, tilesize={:?}, gap={:?})",
            self.c,
            self.h,
            self.w,
            self.c_real,
            self.h_real,
            self.w_real,
            self.batchsize,
            self.tilesize,
            self.gap,
        )
    }
}

#[derive(Clone, Debug)]
struct PreparedLayout {
    layout: Layout,
    slot_of: Vec<u32>,
}

impl PreparedLayout {
    fn new(layout: Layout) -> Result<Self, String> {
        layout.validate()?;

        let total = layout.b_total() * layout.c * layout.h * layout.w;
        let mut slot_of = vec![0u32; total];

        for b in 0..layout.b_total() {
            for c in 0..layout.c {
                for h in 0..layout.h {
                    for w in 0..layout.w {
                        let logical = ((b * layout.c + c) * layout.h + h) * layout.w + w;
                        slot_of[logical] = physical_slot(&layout, b, c, h, w) as u32;
                    }
                }
            }
        }

        Ok(Self { layout, slot_of })
    }

    #[inline(always)]
    fn idx_linear(&self, linear_bchw: usize) -> u32 {
        unsafe { *self.slot_of.get_unchecked(linear_bchw) }
    }
}

#[inline(always)]
fn physical_slot(layout: &Layout, b: usize, c: usize, h: usize, w: usize) -> usize {
    let (b0, b1, b2) = layout.batchsize;
    let (ht, wt) = layout.tilesize;
    let (g1, g2) = layout.gap;

    let cg_dim = layout.c / (g1 * g2);
    let hi_dim = layout.h / ht;
    let wi_dim = layout.w / wt;

    let b_i = b % b2;
    let b_tmp = b / b2;
    let bi = b_tmp % b1;
    let bo = b_tmp / b1;

    let g2i = c % g2;
    let c_tmp = c / g2;
    let g1i = c_tmp % g1;
    let cg = c_tmp / g1;

    let ht_i = h % ht;
    let hi = h / ht;

    let wt_i = w % wt;
    let wi = w / wt;

    ((((((((ht_i * wt + wt_i) * b0 + bo) * cg_dim + cg) * b1 + bi) * hi_dim + hi) * g1 + g1i)
        * wi_dim
        + wi)
        * g2
        + g2i)
        * b2
        + b_i
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Method {
    Toeplitz,
    Winograd2233,
    Winograd4433,
    Winograd2255,
    AvgPool,
    Fc,
}

impl Method {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "toeplitz" => Ok(Self::Toeplitz),
            "winograd2233" => Ok(Self::Winograd2233),
            "winograd4433" => Ok(Self::Winograd4433),
            "winograd2255" => Ok(Self::Winograd2255),
            "avgpool" => Ok(Self::AvgPool),
            "fc" => Ok(Self::Fc),
            other => Err(format!(
                "unknown method '{other}', expected one of: \
toeplitz, winograd2233, winograd4433, winograd2255, avgpool, fc"
            )),
        }
    }
}

#[derive(Clone, Debug)]
struct DiagPackingPlan {
    br_cnt: usize,
    bc_cnt: usize,
    n_slots: usize,

    block_height: usize,
    diag_words: usize,
    total_words: usize,
    folded_single_br: bool,

    n_slots_is_pow2: bool,
    n_slots_mask: usize,
    block_height_mask: usize,
}

impl DiagPackingPlan {
    fn new(matrix_height: usize, matrix_width: usize, n_slots: usize) -> Result<Self, String> {
        if n_slots == 0 {
            return Err("n_slots must be > 0".to_string());
        }
        if matrix_height == 0 || matrix_width == 0 {
            return Err("matrix dimensions must be > 0".to_string());
        }

        let br_cnt = matrix_height.div_ceil(n_slots);
        let bc_cnt = matrix_width.div_ceil(n_slots);

        let block_height = if br_cnt == 1 {
            matrix_height
                .checked_next_power_of_two()
                .ok_or_else(|| "matrix_height too large for next_power_of_two".to_string())?
        } else {
            n_slots
        };

        if n_slots % block_height != 0 {
            return Err(format!(
                "n_slots ({}) must be divisible by block_height ({})",
                n_slots, block_height
            ));
        }

        let diag_words = block_height.div_ceil(64);
        let total_words = br_cnt
            .checked_mul(bc_cnt)
            .and_then(|x| x.checked_mul(diag_words))
            .ok_or_else(|| "bitset size overflowed usize".to_string())?;

        Ok(Self {
            br_cnt,
            bc_cnt,
            n_slots,
            block_height,
            diag_words,
            total_words,
            folded_single_br: br_cnt == 1 && block_height < n_slots,
            n_slots_is_pow2: n_slots.is_power_of_two(),
            n_slots_mask: n_slots.wrapping_sub(1),
            block_height_mask: block_height.wrapping_sub(1),
        })
    }

    #[inline(always)]
    fn output_rotations(&self) -> Result<usize, String> {
        if self.br_cnt != 1 {
            return Ok(0);
        }

        let ratio = self.n_slots / self.block_height;
        if ratio == 0 {
            return Err("n_slots / block_height must be > 0".to_string());
        }
        if !ratio.is_power_of_two() {
            return Err(format!(
                "n_slots / block_height must be a power of two, got {ratio}"
            ));
        }

        Ok(ratio.ilog2() as usize)
    }
}

#[derive(Clone, Debug)]
struct Kernel4D {
    out_c: usize,
    in_c: usize,
    r: usize,
    s: usize,
    data: Vec<f64>,
}

impl Kernel4D {
    fn from_nested(
        kernel: Vec<Vec<Vec<Vec<f64>>>>,
        expected_out_c: usize,
        expected_in_c: usize,
        r: usize,
        s: usize,
    ) -> Result<Self, String> {
        if kernel.len() != expected_out_c {
            return Err(format!(
                "kernel output channel dimension mismatch: expected {}, got {}",
                expected_out_c,
                kernel.len()
            ));
        }

        let mut data = Vec::with_capacity(expected_out_c * expected_in_c * r * s);
        for (m, in_channels) in kernel.into_iter().enumerate() {
            if in_channels.len() != expected_in_c {
                return Err(format!(
                    "kernel input channel dimension mismatch at output channel {}: expected {}, got {}",
                    m,
                    expected_in_c,
                    in_channels.len()
                ));
            }

            for (c, kernel_h) in in_channels.into_iter().enumerate() {
                if kernel_h.len() != r {
                    return Err(format!(
                        "kernel height mismatch at output channel {}, input channel {}: expected {}, got {}",
                        m,
                        c,
                        r,
                        kernel_h.len()
                    ));
                }

                for (kh, kernel_w) in kernel_h.into_iter().enumerate() {
                    if kernel_w.len() != s {
                        return Err(format!(
                            "kernel width mismatch at output channel {}, input channel {}, kernel row {}: expected {}, got {}",
                            m,
                            c,
                            kh,
                            s,
                            kernel_w.len()
                        ));
                    }
                    data.extend(kernel_w);
                }
            }
        }

        Ok(Self {
            out_c: expected_out_c,
            in_c: expected_in_c,
            r,
            s,
            data,
        })
    }

    #[inline(always)]
    fn get(&self, m: usize, c: usize, kh: usize, kw: usize) -> f64 {
        debug_assert!(m < self.out_c);
        debug_assert!(c < self.in_c);
        debug_assert!(kh < self.r);
        debug_assert!(kw < self.s);
        let idx = (((m * self.in_c + c) * self.r + kh) * self.s) + kw;
        unsafe { *self.data.get_unchecked(idx) }
    }
}

#[derive(Clone, Debug)]
struct WeightMatrix2D {
    out_features: usize,
    in_features: usize,
    data: Vec<f64>,
}

impl WeightMatrix2D {
    fn from_nested(
        weight: Vec<Vec<f64>>,
        expected_out_features: usize,
        expected_in_features: usize,
    ) -> Result<Self, String> {
        if weight.len() != expected_out_features {
            return Err(format!(
                "weight output dimension mismatch: expected {}, got {}",
                expected_out_features,
                weight.len()
            ));
        }

        let mut data = Vec::with_capacity(expected_out_features * expected_in_features);
        for (out_idx, row) in weight.into_iter().enumerate() {
            if row.len() != expected_in_features {
                return Err(format!(
                    "weight input dimension mismatch at output feature {}: expected {}, got {}",
                    out_idx,
                    expected_in_features,
                    row.len()
                ));
            }
            data.extend(row);
        }

        Ok(Self {
            out_features: expected_out_features,
            in_features: expected_in_features,
            data,
        })
    }

    #[inline(always)]
    fn get(&self, out_idx: usize, in_idx: usize) -> f64 {
        debug_assert!(out_idx < self.out_features);
        debug_assert!(in_idx < self.in_features);
        unsafe { *self.data.get_unchecked(out_idx * self.in_features + in_idx) }
    }
}

#[derive(Clone, Debug)]
struct DiagonalizedToeplitz {
    diags: Vec<Vec<HashMap<usize, Vec<f64>>>>,
    t_rows: usize,
    t_cols: usize,
    output_rotations: usize,
}

#[derive(Clone, Debug)]
struct DiagonalizedWinograd2233 {
    diagss: Vec<Vec<Vec<HashMap<usize, Vec<f64>>>>>,
    t_rows: usize,
    t_cols: usize,
    output_rotations: usize,
    r: usize,
    s: usize,
    ht: usize,
    wt: usize,
    i2c_target: Vec<Vec<usize>>,
    i2c_offset: Vec<Vec<isize>>,
    a_kron: Vec<Vec<i32>>,
    b_kron: Vec<Vec<i32>>,
}

const WINOGRAD2233_A_KRON: [[i32; 16]; 4] = [
    [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, -1, -1, 0, 1, -1, -1, 0, 1, -1, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 0, -1, -1, -1, 0, -1, -1, -1, 0],
    [0, 0, 0, 0, 0, 1, -1, -1, 0, -1, 1, 1, 0, -1, 1, 1],
];

const WINOGRAD2233_B_KRON: [[i32; 16]; 16] = [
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
];

const WINOGRAD2233_G_KRON: [[f64; 9]; 16] = [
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
];

fn build_winograd2233_input_to_cipher(
    layout: &Layout,
) -> Result<(Vec<Vec<usize>>, Vec<Vec<isize>>), String> {
    let ht = 2isize;
    let wt = 2isize;
    let r = 3isize;
    let s = 3isize;
    let alpha_h = ht + r - 1;
    let alpha_w = wt + s - 1;
    let pad_h = (r - 1) / 2;
    let pad_w = (s - 1) / 2;

    let step_w = layout
        .gap
        .1
        .checked_mul(layout.batchsize.2)
        .ok_or_else(|| "winograd input-to-cipher width step overflowed usize".to_string())?;
    let step_h = layout
        .nwt_internal()
        .checked_mul(layout.gap.0)
        .and_then(|x| x.checked_mul(layout.gap.1))
        .and_then(|x| x.checked_mul(layout.batchsize.2))
        .ok_or_else(|| "winograd input-to-cipher height step overflowed usize".to_string())?;
    let step_w = isize::try_from(step_w)
        .map_err(|_| "winograd input-to-cipher width step overflowed isize".to_string())?;
    let step_h = isize::try_from(step_h)
        .map_err(|_| "winograd input-to-cipher height step overflowed isize".to_string())?;

    let ts_out = usize::try_from(ht * wt)
        .map_err(|_| "winograd output tile size overflowed usize".to_string())?;
    let mut i2c_target = vec![Vec::new(); ts_out];
    let mut i2c_offset = vec![Vec::new(); ts_out];

    for u in 0..alpha_h {
        for v in 0..alpha_w {
            let dh = u - pad_h;
            let dw = v - pad_w;

            let rh = dh.rem_euclid(ht);
            let rw = dw.rem_euclid(wt);
            let ch = dh.div_euclid(ht);
            let cw = dw.div_euclid(wt);

            let source_cipher = usize::try_from(rh * wt + rw)
                .map_err(|_| "winograd source cipher index overflowed usize".to_string())?;
            let target_cipher = usize::try_from(u * alpha_w + v)
                .map_err(|_| "winograd target cipher index overflowed usize".to_string())?;
            let offset = ch
                .checked_mul(step_h)
                .and_then(|x| cw.checked_mul(step_w).and_then(|y| x.checked_add(y)))
                .ok_or_else(|| "winograd input-to-cipher offset overflowed isize".to_string())?;

            i2c_target[source_cipher].push(target_cipher);
            i2c_offset[source_cipher].push(offset);
        }
    }

    Ok((i2c_target, i2c_offset))
}

fn compute_winograd2233_g_tilde(kernel: &Kernel4D, padded_in_c: usize) -> Vec<Vec<f64>> {
    let mut g_tilde = vec![vec![0.0; 16]; kernel.out_c * padded_in_c];

    for m in 0..kernel.out_c {
        for c in 0..kernel.in_c {
            let row = &mut g_tilde[m * padded_in_c + c];
            for t in 0..16 {
                let mut acc = 0.0;
                for kh in 0..kernel.r {
                    for kw in 0..kernel.s {
                        acc +=
                            WINOGRAD2233_G_KRON[t][kh * kernel.s + kw] * kernel.get(m, c, kh, kw);
                    }
                }
                row[t] = acc;
            }
        }
    }

    g_tilde
}

fn diagonalize_winograd2233_conv2d(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    kernel: &Kernel4D,
    r: usize,
    s: usize,
    stride: usize,
    n_slots: usize,
) -> Result<DiagonalizedWinograd2233, String> {
    let plan = WinogradPlan::new(in_order, out_order, 2, 2, 3, 3, r, s, stride, n_slots)?;
    let diag_modulus = if plan.packing.br_cnt == 1 {
        plan.packing.block_height
    } else {
        plan.packing.n_slots
    };
    let output_rotations = plan.packing.output_rotations()?;

    let mut base_diags: Vec<Vec<HashMap<usize, Vec<u32>>>> = (0..plan.packing.br_cnt)
        .map(|_| (0..plan.packing.bc_cnt).map(|_| HashMap::new()).collect())
        .collect();

    for b in 0..plan.out_b {
        for m in 0..plan.out_c_real {
            for oh in (0..plan.out_h_real).step_by(plan.tile_h) {
                let row_base = ((b * plan.out_c + m) * plan.out_h + oh) * plan.out_w;

                for ow in (0..plan.out_w_real).step_by(plan.tile_w) {
                    let row = out_order.idx_linear(row_base + ow) as usize;
                    let br = row / plan.packing.n_slots;
                    let lr = row - br * plan.packing.n_slots;

                    for c in 0..plan.in_c_real {
                        let col = in_order
                            .idx_linear(((b * plan.in_c + c) * plan.in_h + oh) * plan.in_w + ow)
                            as usize;
                        let bc = col / plan.packing.n_slots;
                        let lc = col - bc * plan.packing.n_slots;
                        let diag = mod_sub(lc, lr, diag_modulus);
                        let j_index = mod_sub(lc, diag, plan.packing.n_slots);

                        let row_vec = base_diags[br][bc]
                            .entry(diag)
                            .or_insert_with(|| vec![0u32; plan.packing.n_slots]);
                        row_vec[j_index] = (m * in_order.layout.c + c + 1) as u32;
                    }
                }
            }
        }
    }

    let g_tilde = compute_winograd2233_g_tilde(kernel, in_order.layout.c);
    let mut diagss: Vec<Vec<Vec<HashMap<usize, Vec<f64>>>>> = (0..16)
        .map(|_| {
            (0..plan.packing.br_cnt)
                .map(|_| (0..plan.packing.bc_cnt).map(|_| HashMap::new()).collect())
                .collect()
        })
        .collect();

    for br in 0..plan.packing.br_cnt {
        for bc in 0..plan.packing.bc_cnt {
            let mut diag_ids: Vec<usize> = base_diags[br][bc].keys().copied().collect();
            diag_ids.sort_unstable();

            for diag in diag_ids {
                let row_ids = base_diags[br][bc]
                    .get(&diag)
                    .expect("diag id collected from the same block");

                for t in 0..16 {
                    let mut row = vec![0.0; plan.packing.n_slots];
                    for (j, encoded) in row_ids.iter().copied().enumerate() {
                        if encoded != 0 {
                            row[j] = g_tilde[encoded as usize - 1][t];
                        }
                    }
                    diagss[t][br][bc].insert(diag, row);
                }
            }
        }
    }

    let (i2c_target, i2c_offset) = build_winograd2233_input_to_cipher(&in_order.layout)?;

    Ok(DiagonalizedWinograd2233 {
        diagss,
        t_rows: plan.packing.br_cnt,
        t_cols: plan.packing.bc_cnt,
        output_rotations,
        r,
        s,
        ht: 2,
        wt: 2,
        i2c_target,
        i2c_offset,
        a_kron: WINOGRAD2233_A_KRON.iter().map(|row| row.to_vec()).collect(),
        b_kron: WINOGRAD2233_B_KRON.iter().map(|row| row.to_vec()).collect(),
    })
}

fn py_diagonal_blocks(
    py: Python<'_>,
    blocks: &[Vec<HashMap<usize, Vec<f64>>>],
) -> PyResult<Py<PyDict>> {
    let py_diags = PyDict::new(py);

    for (br, row) in blocks.iter().enumerate() {
        for (bc, block_map) in row.iter().enumerate() {
            let block = PyDict::new(py);
            let mut diag_ids: Vec<usize> = block_map.keys().copied().collect();
            diag_ids.sort_unstable();
            for diag in diag_ids {
                let row_vec = block_map
                    .get(&diag)
                    .expect("diag id collected from the same block");
                block.set_item(diag, row_vec.clone())?;
            }
            py_diags.set_item((br, bc), block)?;
        }
    }

    Ok(py_diags.unbind())
}

#[derive(Clone, Debug)]
struct ToeplitzPlan {
    packing: DiagPackingPlan,

    out_b: usize,
    out_c: usize,
    out_c_real: usize,
    out_h: usize,
    out_w: usize,
    out_h_real: usize,
    out_w_real: usize,

    in_c: usize,
    in_c_real: usize,
    in_h: usize,
    in_w: usize,

    h_neighbors: Vec<Vec<usize>>,
    w_neighbors: Vec<Vec<usize>>,
}

impl ToeplitzPlan {
    fn new(
        in_order: &PreparedLayout,
        out_order: &PreparedLayout,
        r: usize,
        s: usize,
        stride: usize,
        n_slots: usize,
    ) -> Result<Self, String> {
        if stride == 0 {
            return Err("stride must be > 0".to_string());
        }
        if r == 0 || s == 0 {
            return Err("kernel height and width must be > 0".to_string());
        }
        if r % 2 == 0 || s % 2 == 0 {
            return Err(
                "kernel height and width must be odd (centered window convention)".to_string(),
            );
        }
        if in_order.layout.b_total() != out_order.layout.b_total() {
            return Err("input/output batch sizes must match".to_string());
        }

        let matrix_height = out_order.layout.b_total()
            * out_order.layout.c
            * out_order.layout.h
            * out_order.layout.w;
        let matrix_width =
            in_order.layout.b_total() * in_order.layout.c * in_order.layout.h * in_order.layout.w;

        let packing = DiagPackingPlan::new(matrix_height, matrix_width, n_slots)?;
        let h_neighbors =
            build_axis_neighbors(out_order.layout.h_real, in_order.layout.h_real, r, stride);
        let w_neighbors =
            build_axis_neighbors(out_order.layout.w_real, in_order.layout.w_real, s, stride);

        Ok(Self {
            packing,
            out_b: out_order.layout.b_total(),
            out_c: out_order.layout.c,
            out_c_real: out_order.layout.c_real,
            out_h: out_order.layout.h,
            out_w: out_order.layout.w,
            out_h_real: out_order.layout.h_real,
            out_w_real: out_order.layout.w_real,
            in_c: in_order.layout.c,
            in_c_real: in_order.layout.c_real,
            in_h: in_order.layout.h,
            in_w: in_order.layout.w,
            h_neighbors,
            w_neighbors,
        })
    }
}

#[derive(Clone, Debug)]
struct WinogradPlan {
    packing: DiagPackingPlan,

    out_b: usize,
    out_c: usize,
    out_c_real: usize,
    out_h: usize,
    out_w: usize,
    out_h_real: usize,
    out_w_real: usize,

    in_c: usize,
    in_c_real: usize,
    in_h: usize,
    in_w: usize,

    tile_h: usize,
    tile_w: usize,
}

impl WinogradPlan {
    fn new(
        in_order: &PreparedLayout,
        out_order: &PreparedLayout,
        expected_tile_h: usize,
        expected_tile_w: usize,
        expected_r: usize,
        expected_s: usize,
        r: usize,
        s: usize,
        stride: usize,
        n_slots: usize,
    ) -> Result<Self, String> {
        if stride == 0 {
            return Err("stride must be > 0".to_string());
        }
        if r != expected_r || s != expected_s {
            return Err(format!(
                "this method requires kernel size ({}, {})",
                expected_r, expected_s
            ));
        }
        if stride != 1 {
            return Err("winograd methods currently require stride = 1".to_string());
        }
        if in_order.layout.tile_h() != expected_tile_h
            || in_order.layout.tile_w() != expected_tile_w
        {
            return Err(format!(
                "input tilesize must be ({}, {})",
                expected_tile_h, expected_tile_w
            ));
        }
        if out_order.layout.tile_h() != expected_tile_h
            || out_order.layout.tile_w() != expected_tile_w
        {
            return Err(format!(
                "output tilesize must be ({}, {})",
                expected_tile_h, expected_tile_w
            ));
        }
        if in_order.layout.tile_h() != out_order.layout.tile_h()
            || in_order.layout.tile_w() != out_order.layout.tile_w()
        {
            return Err("input/output tile sizes must match".to_string());
        }
        if in_order.layout.h_real != out_order.layout.h_real
            || in_order.layout.w_real != out_order.layout.w_real
        {
            return Err("input/output real spatial sizes must match".to_string());
        }
        if in_order.layout.h != out_order.layout.h || in_order.layout.w != out_order.layout.w {
            return Err("input/output padded spatial sizes must match".to_string());
        }
        if in_order.layout.b_total() != out_order.layout.b_total() {
            return Err("input/output batch sizes must match".to_string());
        }
        if in_order.layout.h_real % expected_tile_h != 0
            || in_order.layout.w_real % expected_tile_w != 0
        {
            return Err(format!(
                "h_real and w_real must be divisible by tile size ({}, {})",
                expected_tile_h, expected_tile_w
            ));
        }

        let matrix_height = out_order.layout.b_total()
            * out_order.layout.c
            * out_order.layout.nht_internal()
            * out_order.layout.nwt_internal();

        let matrix_width = in_order.layout.b_total()
            * in_order.layout.c
            * in_order.layout.nht_internal()
            * in_order.layout.nwt_internal();

        let packing = DiagPackingPlan::new(matrix_height, matrix_width, n_slots)?;

        Ok(Self {
            packing,
            out_b: out_order.layout.b_total(),
            out_c: out_order.layout.c,
            out_c_real: out_order.layout.c_real,
            out_h: out_order.layout.h,
            out_w: out_order.layout.w,
            out_h_real: out_order.layout.h_real,
            out_w_real: out_order.layout.w_real,
            in_c: in_order.layout.c,
            in_c_real: in_order.layout.c_real,
            in_h: in_order.layout.h,
            in_w: in_order.layout.w,
            tile_h: expected_tile_h,
            tile_w: expected_tile_w,
        })
    }
}

#[derive(Clone, Debug)]
struct FcPlan {
    packing: DiagPackingPlan,

    out_b: usize,
    out_c: usize,
    out_c_real: usize,
    out_h: usize,
    out_w: usize,
    out_h_real: usize,
    out_w_real: usize,

    in_c: usize,
    in_c_real: usize,
    in_h: usize,
    in_w: usize,
    in_h_real: usize,
    in_w_real: usize,
}

impl FcPlan {
    fn new(
        in_order: &PreparedLayout,
        out_order: &PreparedLayout,
        n_slots: usize,
    ) -> Result<Self, String> {
        if in_order.layout.b_total() != out_order.layout.b_total() {
            return Err("input/output batch sizes must match".to_string());
        }

        let matrix_height = out_order.layout.b_total()
            * out_order.layout.c
            * out_order.layout.h
            * out_order.layout.w;
        let matrix_width =
            in_order.layout.b_total() * in_order.layout.c * in_order.layout.h * in_order.layout.w;

        let packing = DiagPackingPlan::new(matrix_height, matrix_width, n_slots)?;

        Ok(Self {
            packing,
            out_b: out_order.layout.b_total(),
            out_c: out_order.layout.c,
            out_c_real: out_order.layout.c_real,
            out_h: out_order.layout.h,
            out_w: out_order.layout.w,
            out_h_real: out_order.layout.h_real,
            out_w_real: out_order.layout.w_real,
            in_c: in_order.layout.c,
            in_c_real: in_order.layout.c_real,
            in_h: in_order.layout.h,
            in_w: in_order.layout.w,
            in_h_real: in_order.layout.h_real,
            in_w_real: in_order.layout.w_real,
        })
    }
}

#[derive(Clone, Debug)]
struct AvgPoolPlan {
    packing: DiagPackingPlan,

    out_b: usize,
    out_c: usize,
    out_c_real: usize,
    out_h: usize,
    out_w: usize,
    out_h_real: usize,
    out_w_real: usize,

    in_c: usize,
    in_h: usize,
    in_w: usize,

    h_neighbors: Vec<Vec<usize>>,
    w_neighbors: Vec<Vec<usize>>,
}

impl AvgPoolPlan {
    fn new(
        in_order: &PreparedLayout,
        out_order: &PreparedLayout,
        r: usize,
        s: usize,
        stride: usize,
        padding: Option<(usize, usize)>,
        n_slots: usize,
    ) -> Result<Self, String> {
        if stride == 0 {
            return Err("stride must be > 0".to_string());
        }
        if r == 0 || s == 0 {
            return Err("kernel height and width must be > 0".to_string());
        }
        if in_order.layout.b_total() != out_order.layout.b_total() {
            return Err("input/output batch sizes must match".to_string());
        }
        if in_order.layout.c != out_order.layout.c {
            return Err(format!(
                "avgpool requires matching channel counts, got input c={} and output c={}",
                in_order.layout.c, out_order.layout.c
            ));
        }
        if in_order.layout.c_real != out_order.layout.c_real {
            return Err(format!(
                "avgpool requires matching real channel counts, got input c_real={} and output c_real={}",
                in_order.layout.c_real, out_order.layout.c_real
            ));
        }

        let (h_padding, w_padding) = match padding {
            Some((h_padding, w_padding)) => (h_padding, w_padding),
            None => (
                infer_avgpool_padding(
                    in_order.layout.h_real,
                    out_order.layout.h_real,
                    r,
                    stride,
                    "height",
                )?,
                infer_avgpool_padding(
                    in_order.layout.w_real,
                    out_order.layout.w_real,
                    s,
                    stride,
                    "width",
                )?,
            ),
        };

        let matrix_height = out_order.layout.b_total()
            * out_order.layout.c
            * out_order.layout.h
            * out_order.layout.w;
        let matrix_width =
            in_order.layout.b_total() * in_order.layout.c * in_order.layout.h * in_order.layout.w;

        let packing = DiagPackingPlan::new(matrix_height, matrix_width, n_slots)?;
        let h_neighbors = build_axis_window_neighbors(
            out_order.layout.h_real,
            in_order.layout.h_real,
            r,
            stride,
            h_padding,
        );
        let w_neighbors = build_axis_window_neighbors(
            out_order.layout.w_real,
            in_order.layout.w_real,
            s,
            stride,
            w_padding,
        );

        Ok(Self {
            packing,
            out_b: out_order.layout.b_total(),
            out_c: out_order.layout.c,
            out_c_real: out_order.layout.c_real,
            out_h: out_order.layout.h,
            out_w: out_order.layout.w,
            out_h_real: out_order.layout.h_real,
            out_w_real: out_order.layout.w_real,
            in_c: in_order.layout.c,
            in_h: in_order.layout.h,
            in_w: in_order.layout.w,
            h_neighbors,
            w_neighbors,
        })
    }
}

#[inline(always)]
fn build_axis_neighbors(
    out_real: usize,
    in_real: usize,
    k: usize,
    stride: usize,
) -> Vec<Vec<usize>> {
    let radius = k / 2;
    let mut ans = Vec::with_capacity(out_real);

    for o in 0..out_real {
        let base = o * stride;
        let mut xs = Vec::with_capacity(k);

        for kk in 0..k {
            let delta = kk as isize - radius as isize;
            let i = base as isize + delta;
            if 0 <= i && (i as usize) < in_real {
                xs.push(i as usize);
            }
        }

        ans.push(xs);
    }

    ans
}

#[inline(always)]
fn build_axis_window_neighbors(
    out_real: usize,
    in_real: usize,
    k: usize,
    stride: usize,
    padding: usize,
) -> Vec<Vec<usize>> {
    let mut ans = Vec::with_capacity(out_real);
    let in_real = in_real as isize;
    let padding = padding as isize;

    for o in 0..out_real {
        let start = (o * stride) as isize - padding;
        let mut xs = Vec::with_capacity(k);

        for kk in 0..k {
            let i = start + kk as isize;
            if 0 <= i && i < in_real {
                xs.push(i as usize);
            }
        }

        ans.push(xs);
    }

    ans
}

#[inline(always)]
fn mod_sub(a: usize, b: usize, modulus: usize) -> usize {
    let a = a % modulus;
    let b = b % modulus;
    if a >= b { a - b } else { a + modulus - b }
}

fn infer_default_n_slots(matrix_height: usize, matrix_width: usize) -> Result<usize, String> {
    let max_dim = matrix_height.max(matrix_width);
    if max_dim == 0 {
        return Err("matrix dimensions must be > 0".to_string());
    }

    max_dim
        .checked_next_power_of_two()
        .ok_or_else(|| "default n_slots overflowed usize".to_string())
}

fn infer_avgpool_padding(
    in_real: usize,
    out_real: usize,
    k: usize,
    stride: usize,
    axis: &str,
) -> Result<usize, String> {
    let max_padding = k / 2;
    let mut found: Option<usize> = None;

    for padding in 0..=max_padding {
        let padded = in_real
            .checked_add(
                padding
                    .checked_mul(2)
                    .ok_or_else(|| format!("avgpool {axis} padding overflowed usize"))?,
            )
            .ok_or_else(|| format!("avgpool {axis} padded size overflowed usize"))?;

        let Some(span) = padded.checked_sub(k) else {
            continue;
        };

        if span / stride + 1 == out_real {
            if let Some(prev) = found {
                return Err(format!(
                    "avgpool {axis} padding is ambiguous: both {prev} and {padding} match \
in_real={in_real}, out_real={out_real}, kernel={k}, stride={stride}"
                ));
            }
            found = Some(padding);
        }
    }

    found.ok_or_else(|| {
        format!(
            "could not infer avgpool {axis} padding from in_real={in_real}, out_real={out_real}, \
kernel={k}, stride={stride}"
        )
    })
}

fn diagonalize_toeplitz_conv2d(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    kernel: &Kernel4D,
    r: usize,
    s: usize,
    stride: usize,
    n_slots: usize,
) -> Result<DiagonalizedToeplitz, String> {
    let plan = ToeplitzPlan::new(in_order, out_order, r, s, stride, n_slots)?;
    let diag_modulus = if plan.packing.br_cnt == 1 {
        plan.packing.block_height
    } else {
        plan.packing.n_slots
    };
    let output_rotations = plan.packing.output_rotations()?;
    let h_radius = (r / 2) as isize;
    let w_radius = (s / 2) as isize;

    let mut diags: Vec<Vec<HashMap<usize, Vec<f64>>>> = (0..plan.packing.br_cnt)
        .map(|_| (0..plan.packing.bc_cnt).map(|_| HashMap::new()).collect())
        .collect();

    for b in 0..plan.out_b {
        for m in 0..plan.out_c_real {
            for oh in 0..plan.out_h_real {
                let row_base = ((b * plan.out_c + m) * plan.out_h + oh) * plan.out_w;
                let row_h_center = (oh * stride) as isize;
                let hlist = unsafe { plan.h_neighbors.get_unchecked(oh) };

                for ow in 0..plan.out_w_real {
                    let row = out_order.idx_linear(row_base + ow) as usize;
                    let br = row / plan.packing.n_slots;
                    let lr = row - br * plan.packing.n_slots;
                    let row_w_center = (ow * stride) as isize;
                    let wlist = unsafe { plan.w_neighbors.get_unchecked(ow) };

                    for c in 0..plan.in_c_real {
                        let col_ch_base = (b * plan.in_c + c) * plan.in_h * plan.in_w;

                        for &ih in hlist.iter() {
                            let kh = (ih as isize - row_h_center + h_radius) as usize;
                            let col_row_base = col_ch_base + ih * plan.in_w;

                            for &iw in wlist.iter() {
                                let kw = (iw as isize - row_w_center + w_radius) as usize;
                                let val = kernel.get(m, c, kh, kw);
                                if val == 0.0 {
                                    continue;
                                }

                                let col = in_order.idx_linear(col_row_base + iw) as usize;
                                let bc = col / plan.packing.n_slots;
                                let lc = col - bc * plan.packing.n_slots;
                                let diag = mod_sub(lc, lr, diag_modulus);
                                let j_index = mod_sub(lc, diag, plan.packing.n_slots);

                                let row_vec = diags[br][bc]
                                    .entry(diag)
                                    .or_insert_with(|| vec![0.0; plan.packing.n_slots]);
                                unsafe {
                                    *row_vec.get_unchecked_mut(j_index) = val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(DiagonalizedToeplitz {
        diags,
        t_rows: plan.packing.br_cnt,
        t_cols: plan.packing.bc_cnt,
        output_rotations,
    })
}

fn diagonalize_avgpool2d(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    r: usize,
    s: usize,
    stride: usize,
    padding: Option<(usize, usize)>,
    n_slots: usize,
) -> Result<DiagonalizedToeplitz, String> {
    let plan = AvgPoolPlan::new(in_order, out_order, r, s, stride, padding, n_slots)?;
    let diag_modulus = if plan.packing.br_cnt == 1 {
        plan.packing.block_height
    } else {
        plan.packing.n_slots
    };
    let output_rotations = plan.packing.output_rotations()?;
    let scale = 1.0 / ((r * s) as f64);

    let mut diags: Vec<Vec<HashMap<usize, Vec<f64>>>> = (0..plan.packing.br_cnt)
        .map(|_| (0..plan.packing.bc_cnt).map(|_| HashMap::new()).collect())
        .collect();

    for b in 0..plan.out_b {
        for c in 0..plan.out_c_real {
            for oh in 0..plan.out_h_real {
                let row_base = ((b * plan.out_c + c) * plan.out_h + oh) * plan.out_w;
                let hlist = unsafe { plan.h_neighbors.get_unchecked(oh) };

                for ow in 0..plan.out_w_real {
                    let row = out_order.idx_linear(row_base + ow) as usize;
                    let br = row / plan.packing.n_slots;
                    let lr = row - br * plan.packing.n_slots;
                    let wlist = unsafe { plan.w_neighbors.get_unchecked(ow) };
                    let col_ch_base = (b * plan.in_c + c) * plan.in_h * plan.in_w;

                    for &ih in hlist.iter() {
                        let col_row_base = col_ch_base + ih * plan.in_w;

                        for &iw in wlist.iter() {
                            let col = in_order.idx_linear(col_row_base + iw) as usize;
                            let bc = col / plan.packing.n_slots;
                            let lc = col - bc * plan.packing.n_slots;
                            let diag = mod_sub(lc, lr, diag_modulus);
                            let j_index = mod_sub(lc, diag, plan.packing.n_slots);

                            let row_vec = diags[br][bc]
                                .entry(diag)
                                .or_insert_with(|| vec![0.0; plan.packing.n_slots]);
                            unsafe {
                                *row_vec.get_unchecked_mut(j_index) = scale;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(DiagonalizedToeplitz {
        diags,
        t_rows: plan.packing.br_cnt,
        t_cols: plan.packing.bc_cnt,
        output_rotations,
    })
}

fn diagonalize_fc(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    weight: &WeightMatrix2D,
    n_slots: usize,
) -> Result<DiagonalizedToeplitz, String> {
    let plan = FcPlan::new(in_order, out_order, n_slots)?;
    let diag_modulus = if plan.packing.br_cnt == 1 {
        plan.packing.block_height
    } else {
        plan.packing.n_slots
    };
    let output_rotations = plan.packing.output_rotations()?;

    let mut diags: Vec<Vec<HashMap<usize, Vec<f64>>>> = (0..plan.packing.br_cnt)
        .map(|_| (0..plan.packing.bc_cnt).map(|_| HashMap::new()).collect())
        .collect();

    for b in 0..plan.out_b {
        for oc in 0..plan.out_c_real {
            for oh in 0..plan.out_h_real {
                let row_base = ((b * plan.out_c + oc) * plan.out_h + oh) * plan.out_w;

                for ow in 0..plan.out_w_real {
                    let out_feature = ((oc * plan.out_h_real + oh) * plan.out_w_real) + ow;
                    let row = out_order.idx_linear(row_base + ow) as usize;
                    let br = row / plan.packing.n_slots;
                    let lr = row - br * plan.packing.n_slots;

                    for ic in 0..plan.in_c_real {
                        for ih in 0..plan.in_h_real {
                            let col_base = ((b * plan.in_c + ic) * plan.in_h + ih) * plan.in_w;

                            for iw in 0..plan.in_w_real {
                                let in_feature = ((ic * plan.in_h_real + ih) * plan.in_w_real) + iw;
                                let val = weight.get(out_feature, in_feature);
                                if val == 0.0 {
                                    continue;
                                }

                                let col = in_order.idx_linear(col_base + iw) as usize;
                                let bc = col / plan.packing.n_slots;
                                let lc = col - bc * plan.packing.n_slots;
                                let diag = mod_sub(lc, lr, diag_modulus);
                                let j_index = mod_sub(lc, diag, plan.packing.n_slots);

                                let row_vec = diags[br][bc]
                                    .entry(diag)
                                    .or_insert_with(|| vec![0.0; plan.packing.n_slots]);
                                unsafe {
                                    *row_vec.get_unchecked_mut(j_index) = val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(DiagonalizedToeplitz {
        diags,
        t_rows: plan.packing.br_cnt,
        t_cols: plan.packing.bc_cnt,
        output_rotations,
    })
}

#[inline(always)]
fn count_kernel_toeplitz_normal(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &ToeplitzPlan,
    words: &mut [u64],
) {
    let pack = &p.packing;
    let bm_total = p.out_b * p.out_c_real;

    for bm in 0..bm_total {
        let b = bm / p.out_c_real;
        let m = bm % p.out_c_real;

        for oh in 0..p.out_h_real {
            let row_base = ((b * p.out_c + m) * p.out_h + oh) * p.out_w;
            let hlist = unsafe { p.h_neighbors.get_unchecked(oh) };

            for ow in 0..p.out_w_real {
                let row = out_order.idx_linear(row_base + ow) as usize;
                let br = row / pack.n_slots;
                let rr = row - br * pack.n_slots;
                let block_base = br * (pack.bc_cnt * pack.diag_words);
                let wlist = unsafe { p.w_neighbors.get_unchecked(ow) };

                for c in 0..p.in_c_real {
                    let col_ch_base = (b * p.in_c + c) * p.in_h * p.in_w;

                    for &ih in hlist.iter() {
                        let col_row_base = col_ch_base + ih * p.in_w;

                        for &iw in wlist.iter() {
                            let col = in_order.idx_linear(col_row_base + iw) as usize;
                            let bc = col / pack.n_slots;
                            let cc = col - bc * pack.n_slots;

                            let diag = if pack.n_slots_is_pow2 {
                                cc.wrapping_sub(rr) & pack.n_slots_mask
                            } else if cc >= rr {
                                cc - rr
                            } else {
                                cc + pack.n_slots - rr
                            };

                            let word = diag >> 6;
                            let bit = diag & 63;
                            let idx = block_base + bc * pack.diag_words + word;

                            unsafe {
                                *words.get_unchecked_mut(idx) |= 1u64 << bit;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn count_kernel_toeplitz_folded_single_br(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &ToeplitzPlan,
    words: &mut [u64],
) {
    let pack = &p.packing;
    debug_assert_eq!(pack.br_cnt, 1);
    debug_assert!(pack.block_height.is_power_of_two());
    debug_assert!(pack.block_height < pack.n_slots);

    let bm_total = p.out_b * p.out_c_real;

    for bm in 0..bm_total {
        let b = bm / p.out_c_real;
        let m = bm % p.out_c_real;

        for oh in 0..p.out_h_real {
            let row_base = ((b * p.out_c + m) * p.out_h + oh) * p.out_w;
            let hlist = unsafe { p.h_neighbors.get_unchecked(oh) };

            for ow in 0..p.out_w_real {
                let row = out_order.idx_linear(row_base + ow) as usize;
                let rr = row;
                let wlist = unsafe { p.w_neighbors.get_unchecked(ow) };

                for c in 0..p.in_c_real {
                    let col_ch_base = (b * p.in_c + c) * p.in_h * p.in_w;

                    for &ih in hlist.iter() {
                        let col_row_base = col_ch_base + ih * p.in_w;

                        for &iw in wlist.iter() {
                            let col = in_order.idx_linear(col_row_base + iw) as usize;
                            let bc = col / pack.n_slots;
                            let cc = col - bc * pack.n_slots;

                            let diag = cc.wrapping_sub(rr) & pack.block_height_mask;
                            let word = diag >> 6;
                            let bit = diag & 63;
                            let idx = bc * pack.diag_words + word;

                            unsafe {
                                *words.get_unchecked_mut(idx) |= 1u64 << bit;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn count_kernel_winograd_normal(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &WinogradPlan,
    words: &mut [u64],
) {
    let pack = &p.packing;
    let bm_total = p.out_b * p.out_c_real;

    for bm in 0..bm_total {
        let b = bm / p.out_c_real;
        let m = bm % p.out_c_real;

        for oh in (0..p.out_h_real).step_by(p.tile_h) {
            let row_base = ((b * p.out_c + m) * p.out_h + oh) * p.out_w;

            for ow in (0..p.out_w_real).step_by(p.tile_w) {
                let row = out_order.idx_linear(row_base + ow) as usize;
                let br = row / pack.n_slots;
                let rr = row - br * pack.n_slots;
                let block_base = br * (pack.bc_cnt * pack.diag_words);

                for c in 0..p.in_c_real {
                    let col = in_order.idx_linear(((b * p.in_c + c) * p.in_h + oh) * p.in_w + ow)
                        as usize;
                    let bc = col / pack.n_slots;
                    let cc = col - bc * pack.n_slots;

                    let diag = if pack.n_slots_is_pow2 {
                        cc.wrapping_sub(rr) & pack.n_slots_mask
                    } else if cc >= rr {
                        cc - rr
                    } else {
                        cc + pack.n_slots - rr
                    };

                    let word = diag >> 6;
                    let bit = diag & 63;
                    let idx = block_base + bc * pack.diag_words + word;

                    unsafe {
                        *words.get_unchecked_mut(idx) |= 1u64 << bit;
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn count_kernel_winograd_folded_single_br(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &WinogradPlan,
    words: &mut [u64],
) {
    let pack = &p.packing;
    debug_assert_eq!(pack.br_cnt, 1);
    debug_assert!(pack.block_height.is_power_of_two());
    debug_assert!(pack.block_height < pack.n_slots);

    let bm_total = p.out_b * p.out_c_real;

    for bm in 0..bm_total {
        let b = bm / p.out_c_real;
        let m = bm % p.out_c_real;

        for oh in (0..p.out_h_real).step_by(p.tile_h) {
            let row_base = ((b * p.out_c + m) * p.out_h + oh) * p.out_w;

            for ow in (0..p.out_w_real).step_by(p.tile_w) {
                let row = out_order.idx_linear(row_base + ow) as usize;
                let rr = row;

                for c in 0..p.in_c_real {
                    let col = in_order.idx_linear(((b * p.in_c + c) * p.in_h + oh) * p.in_w + ow)
                        as usize;
                    let bc = col / pack.n_slots;
                    let cc = col - bc * pack.n_slots;

                    let diag = cc.wrapping_sub(rr) & pack.block_height_mask;
                    let word = diag >> 6;
                    let bit = diag & 63;
                    let idx = bc * pack.diag_words + word;

                    unsafe {
                        *words.get_unchecked_mut(idx) |= 1u64 << bit;
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn count_kernel_fc_normal(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &FcPlan,
    words: &mut [u64],
) {
    let pack = &p.packing;

    for b in 0..p.out_b {
        for oc in 0..p.out_c_real {
            for oh in 0..p.out_h_real {
                let row_base = ((b * p.out_c + oc) * p.out_h + oh) * p.out_w;

                for ow in 0..p.out_w_real {
                    let row = out_order.idx_linear(row_base + ow) as usize;
                    let br = row / pack.n_slots;
                    let rr = row - br * pack.n_slots;
                    let block_base = br * (pack.bc_cnt * pack.diag_words);

                    for ic in 0..p.in_c_real {
                        for ih in 0..p.in_h_real {
                            let col_base = ((b * p.in_c + ic) * p.in_h + ih) * p.in_w;

                            for iw in 0..p.in_w_real {
                                let col = in_order.idx_linear(col_base + iw) as usize;
                                let bc = col / pack.n_slots;
                                let cc = col - bc * pack.n_slots;

                                let diag = if pack.n_slots_is_pow2 {
                                    cc.wrapping_sub(rr) & pack.n_slots_mask
                                } else if cc >= rr {
                                    cc - rr
                                } else {
                                    cc + pack.n_slots - rr
                                };

                                let word = diag >> 6;
                                let bit = diag & 63;
                                let idx = block_base + bc * pack.diag_words + word;

                                unsafe {
                                    *words.get_unchecked_mut(idx) |= 1u64 << bit;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn count_kernel_fc_folded_single_br(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &FcPlan,
    words: &mut [u64],
) {
    let pack = &p.packing;
    debug_assert_eq!(pack.br_cnt, 1);
    debug_assert!(pack.block_height.is_power_of_two());
    debug_assert!(pack.block_height < pack.n_slots);

    for b in 0..p.out_b {
        for oc in 0..p.out_c_real {
            for oh in 0..p.out_h_real {
                let row_base = ((b * p.out_c + oc) * p.out_h + oh) * p.out_w;

                for ow in 0..p.out_w_real {
                    let row = out_order.idx_linear(row_base + ow) as usize;
                    let rr = row;

                    for ic in 0..p.in_c_real {
                        for ih in 0..p.in_h_real {
                            let col_base = ((b * p.in_c + ic) * p.in_h + ih) * p.in_w;

                            for iw in 0..p.in_w_real {
                                let col = in_order.idx_linear(col_base + iw) as usize;
                                let bc = col / pack.n_slots;
                                let cc = col - bc * pack.n_slots;

                                let diag = cc.wrapping_sub(rr) & pack.block_height_mask;
                                let word = diag >> 6;
                                let bit = diag & 63;
                                let idx = bc * pack.diag_words + word;

                                unsafe {
                                    *words.get_unchecked_mut(idx) |= 1u64 << bit;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn count_kernel_avgpool_normal(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &AvgPoolPlan,
    words: &mut [u64],
) {
    let pack = &p.packing;

    for b in 0..p.out_b {
        for c in 0..p.out_c_real {
            for oh in 0..p.out_h_real {
                let row_base = ((b * p.out_c + c) * p.out_h + oh) * p.out_w;
                let hlist = unsafe { p.h_neighbors.get_unchecked(oh) };

                for ow in 0..p.out_w_real {
                    let row = out_order.idx_linear(row_base + ow) as usize;
                    let br = row / pack.n_slots;
                    let rr = row - br * pack.n_slots;
                    let block_base = br * (pack.bc_cnt * pack.diag_words);
                    let wlist = unsafe { p.w_neighbors.get_unchecked(ow) };
                    let col_ch_base = (b * p.in_c + c) * p.in_h * p.in_w;

                    for &ih in hlist.iter() {
                        let col_row_base = col_ch_base + ih * p.in_w;

                        for &iw in wlist.iter() {
                            let col = in_order.idx_linear(col_row_base + iw) as usize;
                            let bc = col / pack.n_slots;
                            let cc = col - bc * pack.n_slots;

                            let diag = if pack.n_slots_is_pow2 {
                                cc.wrapping_sub(rr) & pack.n_slots_mask
                            } else if cc >= rr {
                                cc - rr
                            } else {
                                cc + pack.n_slots - rr
                            };

                            let word = diag >> 6;
                            let bit = diag & 63;
                            let idx = block_base + bc * pack.diag_words + word;

                            unsafe {
                                *words.get_unchecked_mut(idx) |= 1u64 << bit;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn count_kernel_avgpool_folded_single_br(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &AvgPoolPlan,
    words: &mut [u64],
) {
    let pack = &p.packing;
    debug_assert_eq!(pack.br_cnt, 1);
    debug_assert!(pack.block_height.is_power_of_two());
    debug_assert!(pack.block_height < pack.n_slots);

    for b in 0..p.out_b {
        for c in 0..p.out_c_real {
            for oh in 0..p.out_h_real {
                let row_base = ((b * p.out_c + c) * p.out_h + oh) * p.out_w;
                let hlist = unsafe { p.h_neighbors.get_unchecked(oh) };

                for ow in 0..p.out_w_real {
                    let row = out_order.idx_linear(row_base + ow) as usize;
                    let rr = row;
                    let wlist = unsafe { p.w_neighbors.get_unchecked(ow) };
                    let col_ch_base = (b * p.in_c + c) * p.in_h * p.in_w;

                    for &ih in hlist.iter() {
                        let col_row_base = col_ch_base + ih * p.in_w;

                        for &iw in wlist.iter() {
                            let col = in_order.idx_linear(col_row_base + iw) as usize;
                            let bc = col / pack.n_slots;
                            let cc = col - bc * pack.n_slots;

                            let diag = cc.wrapping_sub(rr) & pack.block_height_mask;
                            let word = diag >> 6;
                            let bit = diag & 63;
                            let idx = bc * pack.diag_words + word;

                            unsafe {
                                *words.get_unchecked_mut(idx) |= 1u64 << bit;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn count_total_toeplitz(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    r: usize,
    s: usize,
    stride: usize,
    n_slots: usize,
) -> Result<u64, String> {
    let plan = ToeplitzPlan::new(in_order, out_order, r, s, stride, n_slots)?;
    let mut words = vec![0u64; plan.packing.total_words];

    if plan.packing.folded_single_br {
        count_kernel_toeplitz_folded_single_br(in_order, out_order, &plan, &mut words);
    } else {
        count_kernel_toeplitz_normal(in_order, out_order, &plan, &mut words);
    }

    Ok(words.iter().map(|w| w.count_ones() as u64).sum())
}

fn count_total_winograd(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    tile_h: usize,
    tile_w: usize,
    expected_r: usize,
    expected_s: usize,
    r: usize,
    s: usize,
    stride: usize,
    n_slots: usize,
) -> Result<u64, String> {
    let plan = WinogradPlan::new(
        in_order, out_order, tile_h, tile_w, expected_r, expected_s, r, s, stride, n_slots,
    )?;
    let mut words = vec![0u64; plan.packing.total_words];

    if plan.packing.folded_single_br {
        count_kernel_winograd_folded_single_br(in_order, out_order, &plan, &mut words);
    } else {
        count_kernel_winograd_normal(in_order, out_order, &plan, &mut words);
    }

    Ok(words.iter().map(|w| w.count_ones() as u64).sum())
}

fn count_total_fc(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    n_slots: usize,
) -> Result<u64, String> {
    let plan = FcPlan::new(in_order, out_order, n_slots)?;
    let mut words = vec![0u64; plan.packing.total_words];

    if plan.packing.folded_single_br {
        count_kernel_fc_folded_single_br(in_order, out_order, &plan, &mut words);
    } else {
        count_kernel_fc_normal(in_order, out_order, &plan, &mut words);
    }

    Ok(words.iter().map(|w| w.count_ones() as u64).sum())
}

fn count_total_avgpool(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    r: usize,
    s: usize,
    stride: usize,
    padding: Option<(usize, usize)>,
    n_slots: usize,
) -> Result<u64, String> {
    let plan = AvgPoolPlan::new(in_order, out_order, r, s, stride, padding, n_slots)?;
    let mut words = vec![0u64; plan.packing.total_words];

    if plan.packing.folded_single_br {
        count_kernel_avgpool_folded_single_br(in_order, out_order, &plan, &mut words);
    } else {
        count_kernel_avgpool_normal(in_order, out_order, &plan, &mut words);
    }

    Ok(words.iter().map(|w| w.count_ones() as u64).sum())
}

fn count_total_dispatch(
    method: Method,
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    r: usize,
    s: usize,
    stride: usize,
    padding: Option<(usize, usize)>,
    n_slots: usize,
) -> Result<u64, String> {
    match method {
        Method::Toeplitz => count_total_toeplitz(in_order, out_order, r, s, stride, n_slots),
        Method::Winograd2233 => {
            count_total_winograd(in_order, out_order, 2, 2, 3, 3, r, s, stride, n_slots)
        }
        Method::Winograd4433 => {
            count_total_winograd(in_order, out_order, 4, 4, 3, 3, r, s, stride, n_slots)
        }
        Method::Winograd2255 => {
            count_total_winograd(in_order, out_order, 2, 2, 5, 5, r, s, stride, n_slots)
        }
        Method::Fc => count_total_fc(in_order, out_order, n_slots),
        Method::AvgPool => count_total_avgpool(in_order, out_order, r, s, stride, padding, n_slots),
    }
}

fn get_or_prepare(
    cache: &mut HashMap<Layout, Arc<PreparedLayout>>,
    layout: &Layout,
) -> Result<Arc<PreparedLayout>, String> {
    if let Some(found) = cache.get(layout) {
        return Ok(found.clone());
    }

    let prepared = Arc::new(PreparedLayout::new(layout.clone())?);
    cache.insert(layout.clone(), prepared.clone());
    Ok(prepared)
}

#[derive(Clone)]
struct ResolvedJob {
    in_order: Arc<PreparedLayout>,
    out_order: Arc<PreparedLayout>,
    method: Method,
    r: usize,
    s: usize,
    stride: usize,
    padding: Option<(usize, usize)>,
}

#[pyfunction]
#[pyo3(signature = (jobs, n_slots, num_workers))]
fn num_diags_batch(
    py: Python<'_>,
    jobs: Vec<(Py<Layout>, Py<Layout>, String, (usize, usize), usize, Option<(usize, usize)>)>,
    n_slots: usize,
    num_workers: usize,
) -> PyResult<Vec<u64>> {
    if n_slots == 0 {
        return Err(PyValueError::new_err("n_slots must be > 0"));
    }
    if num_workers == 0 {
        return Err(PyValueError::new_err("num_workers must be > 0"));
    }

    let parsed_jobs: Vec<(Layout, Layout, Method, usize, usize, usize, Option<(usize, usize)>)> = jobs
        .into_iter()
        .map(
            |(in_py, out_py, method_str, (r, s), stride, padding)| -> PyResult<_> {
                if r == 0 || s == 0 {
                    return Err(PyValueError::new_err("kernel height and width must be > 0"));
                }
                if stride == 0 {
                    return Err(PyValueError::new_err("stride must be > 0"));
                }

                let method = Method::parse(&method_str).map_err(PyValueError::new_err)?;
                let in_layout = in_py.borrow(py).clone();
                let out_layout = out_py.borrow(py).clone();

                Ok((in_layout, out_layout, method, r, s, stride, padding))
            },
        )
        .collect::<PyResult<_>>()?;

    let mut layout_cache: HashMap<Layout, Arc<PreparedLayout>> = HashMap::new();
    let mut resolved_jobs: Vec<ResolvedJob> = Vec::with_capacity(parsed_jobs.len());

    for (in_layout, out_layout, method, r, s, stride, padding) in parsed_jobs {
        let in_prepared =
            get_or_prepare(&mut layout_cache, &in_layout).map_err(PyValueError::new_err)?;
        let out_prepared =
            get_or_prepare(&mut layout_cache, &out_layout).map_err(PyValueError::new_err)?;

        resolved_jobs.push(ResolvedJob {
            in_order: in_prepared,
            out_order: out_prepared,
            method,
            r,
            s,
            stride,
            padding,
        });
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .build()
        .map_err(|e| PyRuntimeError::new_err(format!("failed to build Rayon pool: {e}")))?;

    let results: Vec<Result<u64, String>> = py.detach(move || {
        pool.install(|| {
            resolved_jobs
                .par_iter()
                .map(|job| {
                    count_total_dispatch(
                        job.method,
                        job.in_order.as_ref(),
                        job.out_order.as_ref(),
                        job.r,
                        job.s,
                        job.stride,
                        job.padding,
                        n_slots,
                    )
                })
                .collect()
        })
    });

    let mut out = Vec::with_capacity(results.len());
    for (i, result) in results.into_iter().enumerate() {
        match result {
            Ok(v) => out.push(v),
            Err(msg) => {
                return Err(PyValueError::new_err(format!("job {i} failed: {msg}")));
            }
        }
    }

    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (in_order, out_order, r, s, stride, kernel, n_slots=None))]
fn toeplitz_diagonalize(
    py: Python<'_>,
    in_order: Py<Layout>,
    out_order: Py<Layout>,
    r: usize,
    s: usize,
    stride: usize,
    kernel: Vec<Vec<Vec<Vec<f64>>>>,
    n_slots: Option<usize>,
) -> PyResult<Py<PyDict>> {
    if r == 0 || s == 0 {
        return Err(PyValueError::new_err("kernel height and width must be > 0"));
    }
    if stride == 0 {
        return Err(PyValueError::new_err("stride must be > 0"));
    }

    let in_layout = in_order.borrow(py).clone();
    let out_layout = out_order.borrow(py).clone();
    let in_prepared = PreparedLayout::new(in_layout).map_err(PyValueError::new_err)?;
    let out_prepared = PreparedLayout::new(out_layout).map_err(PyValueError::new_err)?;
    let kernel = Kernel4D::from_nested(
        kernel,
        out_prepared.layout.c_real,
        in_prepared.layout.c_real,
        r,
        s,
    )
    .map_err(PyValueError::new_err)?;

    let matrix_height = out_prepared.layout.b_total()
        * out_prepared.layout.c
        * out_prepared.layout.h
        * out_prepared.layout.w;
    let matrix_width = in_prepared.layout.b_total()
        * in_prepared.layout.c
        * in_prepared.layout.h
        * in_prepared.layout.w;
    let resolved_n_slots = match n_slots {
        Some(value) => value,
        None => {
            infer_default_n_slots(matrix_height, matrix_width).map_err(PyValueError::new_err)?
        }
    };
    if resolved_n_slots == 0 {
        return Err(PyValueError::new_err("n_slots must be > 0"));
    }

    let diagonalized = py
        .detach(move || {
            diagonalize_toeplitz_conv2d(
                &in_prepared,
                &out_prepared,
                &kernel,
                r,
                s,
                stride,
                resolved_n_slots,
            )
        })
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    let py_diags = PyDict::new(py);
    for br in 0..diagonalized.t_rows {
        for bc in 0..diagonalized.t_cols {
            let block = PyDict::new(py);
            let mut diag_ids: Vec<usize> = diagonalized.diags[br][bc].keys().copied().collect();
            diag_ids.sort_unstable();
            for diag in diag_ids {
                let row_vec = diagonalized.diags[br][bc]
                    .get(&diag)
                    .expect("diag id collected from the same block");
                block.set_item(diag, row_vec.clone())?;
            }
            py_diags.set_item((br, bc), block)?;
        }
    }

    out.set_item("diags", py_diags)?;
    out.set_item("T_rows", diagonalized.t_rows)?;
    out.set_item("T_cols", diagonalized.t_cols)?;
    out.set_item("output_rotations", diagonalized.output_rotations)?;
    Ok(out.unbind())
}

#[pyfunction]
#[pyo3(signature = (in_order, out_order, r, s, stride, kernel, n_slots=None))]
fn winograd2233_diagonalize(
    py: Python<'_>,
    in_order: Py<Layout>,
    out_order: Py<Layout>,
    r: usize,
    s: usize,
    stride: usize,
    kernel: Vec<Vec<Vec<Vec<f64>>>>,
    n_slots: Option<usize>,
) -> PyResult<Py<PyDict>> {
    if r == 0 || s == 0 {
        return Err(PyValueError::new_err("kernel height and width must be > 0"));
    }
    if stride == 0 {
        return Err(PyValueError::new_err("stride must be > 0"));
    }

    let in_layout = in_order.borrow(py).clone();
    let out_layout = out_order.borrow(py).clone();
    let in_prepared = PreparedLayout::new(in_layout).map_err(PyValueError::new_err)?;
    let out_prepared = PreparedLayout::new(out_layout).map_err(PyValueError::new_err)?;
    let kernel = Kernel4D::from_nested(
        kernel,
        out_prepared.layout.c_real,
        in_prepared.layout.c_real,
        r,
        s,
    )
    .map_err(PyValueError::new_err)?;

    let matrix_height = out_prepared.layout.b_total()
        * out_prepared.layout.c
        * out_prepared.layout.nht_internal()
        * out_prepared.layout.nwt_internal();
    let matrix_width = in_prepared.layout.b_total()
        * in_prepared.layout.c
        * in_prepared.layout.nht_internal()
        * in_prepared.layout.nwt_internal();
    let resolved_n_slots = match n_slots {
        Some(value) => value,
        None => {
            infer_default_n_slots(matrix_height, matrix_width).map_err(PyValueError::new_err)?
        }
    };
    if resolved_n_slots == 0 {
        return Err(PyValueError::new_err("n_slots must be > 0"));
    }

    let diagonalized = py
        .detach(move || {
            diagonalize_winograd2233_conv2d(
                &in_prepared,
                &out_prepared,
                &kernel,
                r,
                s,
                stride,
                resolved_n_slots,
            )
        })
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    let py_diagss = PyList::empty(py);
    for diags in &diagonalized.diagss {
        py_diagss.append(py_diagonal_blocks(py, diags)?)?;
    }

    out.set_item("diagss", py_diagss)?;
    out.set_item("T_rows", diagonalized.t_rows)?;
    out.set_item("T_cols", diagonalized.t_cols)?;
    out.set_item("output_rotations", diagonalized.output_rotations)?;
    out.set_item("R", diagonalized.r)?;
    out.set_item("S", diagonalized.s)?;
    out.set_item("Ht", diagonalized.ht)?;
    out.set_item("Wt", diagonalized.wt)?;
    out.set_item("i2c_target", diagonalized.i2c_target)?;
    out.set_item("i2c_offset", diagonalized.i2c_offset)?;
    out.set_item("A_kron", diagonalized.a_kron)?;
    out.set_item("B_kron", diagonalized.b_kron)?;
    Ok(out.unbind())
}

#[pyfunction]
#[pyo3(signature = (in_order, out_order, r, s, stride, padding=None, n_slots=None))]
fn avgpool_diagonalize(
    py: Python<'_>,
    in_order: Py<Layout>,
    out_order: Py<Layout>,
    r: usize,
    s: usize,
    stride: usize,
    padding: Option<(usize, usize)>,
    n_slots: Option<usize>,
) -> PyResult<Py<PyDict>> {
    if r == 0 || s == 0 {
        return Err(PyValueError::new_err("kernel height and width must be > 0"));
    }
    if stride == 0 {
        return Err(PyValueError::new_err("stride must be > 0"));
    }

    let in_layout = in_order.borrow(py).clone();
    let out_layout = out_order.borrow(py).clone();
    let in_prepared = PreparedLayout::new(in_layout).map_err(PyValueError::new_err)?;
    let out_prepared = PreparedLayout::new(out_layout).map_err(PyValueError::new_err)?;

    let matrix_height = out_prepared.layout.b_total()
        * out_prepared.layout.c
        * out_prepared.layout.h
        * out_prepared.layout.w;
    let matrix_width = in_prepared.layout.b_total()
        * in_prepared.layout.c
        * in_prepared.layout.h
        * in_prepared.layout.w;
    let resolved_n_slots = match n_slots {
        Some(value) => value,
        None => {
            infer_default_n_slots(matrix_height, matrix_width).map_err(PyValueError::new_err)?
        }
    };
    if resolved_n_slots == 0 {
        return Err(PyValueError::new_err("n_slots must be > 0"));
    }

    let diagonalized = py
        .detach(move || {
            diagonalize_avgpool2d(&in_prepared, &out_prepared, r, s, stride, padding, resolved_n_slots)
        })
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("diags", py_diagonal_blocks(py, &diagonalized.diags)?)?;
    out.set_item("T_rows", diagonalized.t_rows)?;
    out.set_item("T_cols", diagonalized.t_cols)?;
    out.set_item("output_rotations", diagonalized.output_rotations)?;
    Ok(out.unbind())
}

#[pyfunction]
#[pyo3(signature = (in_order, out_order, weight, n_slots=None))]
fn fc_diagonalize(
    py: Python<'_>,
    in_order: Py<Layout>,
    out_order: Py<Layout>,
    weight: Vec<Vec<f64>>,
    n_slots: Option<usize>,
) -> PyResult<Py<PyDict>> {
    let in_layout = in_order.borrow(py).clone();
    let out_layout = out_order.borrow(py).clone();
    let in_prepared = PreparedLayout::new(in_layout).map_err(PyValueError::new_err)?;
    let out_prepared = PreparedLayout::new(out_layout).map_err(PyValueError::new_err)?;

    let expected_out_features = out_prepared.layout.c_real
        * out_prepared.layout.h_real
        * out_prepared.layout.w_real;
    let expected_in_features = in_prepared.layout.c_real
        * in_prepared.layout.h_real
        * in_prepared.layout.w_real;
    let weight = WeightMatrix2D::from_nested(weight, expected_out_features, expected_in_features)
        .map_err(PyValueError::new_err)?;

    let matrix_height = out_prepared.layout.b_total()
        * out_prepared.layout.c
        * out_prepared.layout.h
        * out_prepared.layout.w;
    let matrix_width = in_prepared.layout.b_total()
        * in_prepared.layout.c
        * in_prepared.layout.h
        * in_prepared.layout.w;
    let resolved_n_slots = match n_slots {
        Some(value) => value,
        None => {
            infer_default_n_slots(matrix_height, matrix_width).map_err(PyValueError::new_err)?
        }
    };
    if resolved_n_slots == 0 {
        return Err(PyValueError::new_err("n_slots must be > 0"));
    }

    let diagonalized = py
        .detach(move || diagonalize_fc(&in_prepared, &out_prepared, &weight, resolved_n_slots))
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("diags", py_diagonal_blocks(py, &diagonalized.diags)?)?;
    out.set_item("T_rows", diagonalized.t_rows)?;
    out.set_item("T_cols", diagonalized.t_cols)?;
    out.set_item("output_rotations", diagonalized.output_rotations)?;
    Ok(out.unbind())
}

#[pymodule]
fn toeplitz_num_diags_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Layout>()?;
    m.add_function(pyo3::wrap_pyfunction!(num_diags_batch, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(toeplitz_diagonalize, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(winograd2233_diagonalize, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(avgpool_diagonalize, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(fc_diagonalize, m)?)?;
    Ok(())
}
