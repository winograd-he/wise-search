// run  := RUSTFLAGS='-C target-cpu=native' cargo run --release
// dir  := .
// kid  :=

use rayon::prelude::*;
use std::thread;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Layout {
    pub c: usize,
    pub h: usize,
    pub w: usize,

    pub c_real: usize,
    pub h_real: usize,
    pub w_real: usize,

    pub batchsize: (usize, usize, usize),
    pub tilesize: (usize, usize),
    pub gap: (usize, usize),
}

impl Layout {
    pub fn new(
        c: usize,
        h: usize,
        w: usize,
        c_real: Option<usize>,
        h_real: Option<usize>,
        w_real: Option<usize>,
        batchsize: (usize, usize, usize),
        tilesize: (usize, usize),
        gap: (usize, usize),
    ) -> Self {
        Self {
            c,
            h,
            w,
            c_real: c_real.unwrap_or(c),
            h_real: h_real.unwrap_or(h),
            w_real: w_real.unwrap_or(w),
            batchsize,
            tilesize,
            gap,
        }
    }

    #[inline(always)]
    pub fn b(&self) -> usize {
        self.batchsize.0 * self.batchsize.1 * self.batchsize.2
    }

    #[inline(always)]
    pub fn ht(&self) -> usize {
        self.tilesize.0
    }

    #[inline(always)]
    pub fn wt(&self) -> usize {
        self.tilesize.1
    }

    #[inline(always)]
    pub fn nht(&self) -> usize {
        self.h / self.ht()
    }

    #[inline(always)]
    pub fn nwt(&self) -> usize {
        self.w / self.wt()
    }
}

/// logical BCHW linear index -> physical slot index
#[derive(Clone, Debug)]
pub struct PreparedLayout {
    pub layout: Layout,
    pub slot_of: Vec<u32>,
}

impl PreparedLayout {
    pub fn new(layout: Layout) -> Self {
        assert!(layout.c % (layout.gap.0 * layout.gap.1) == 0);
        assert!(layout.h % layout.tilesize.0 == 0);
        assert!(layout.w % layout.tilesize.1 == 0);

        let total = layout.b() * layout.c * layout.h * layout.w;
        assert!(total <= u32::MAX as usize, "total slots exceed u32 range");

        let mut slot_of = vec![0u32; total];

        for b in 0..layout.b() {
            for c in 0..layout.c {
                for h in 0..layout.h {
                    for w in 0..layout.w {
                        let logical = (((b * layout.c + c) * layout.h + h) * layout.w + w) as usize;
                        slot_of[logical] = physical_slot(&layout, b, c, h, w) as u32;
                    }
                }
            }
        }

        Self { layout, slot_of }
    }

    #[inline(always)]
    pub fn idx(&self, b: usize, c: usize, h: usize, w: usize) -> u32 {
        let linear = (((b * self.layout.c + c) * self.layout.h + h) * self.layout.w + w) as usize;
        unsafe { *self.slot_of.get_unchecked(linear) }
    }

    #[inline(always)]
    pub fn idx_linear(&self, linear_bchw: usize) -> u32 {
        unsafe { *self.slot_of.get_unchecked(linear_bchw) }
    }
}

#[inline(always)]
fn physical_slot(layout: &Layout, b: usize, c: usize, h: usize, w: usize) -> usize {
    // This analytically reproduces the Python:
    //
    // x = arange(...).reshape(
    //   ht, wt, B0, C//(g1*g2), B1, H//ht, g1, W//wt, g2, B2
    // )
    // x = rearrange(
    //   x,
    //   "ht wt bo cg bi hi g1 wi g2 bI -> (bo bi bI) (cg g1 g2) (hi ht) (wi wt)"
    // )
    //
    // and returns:
    // perm[logical_bchw] = physical_slot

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

#[derive(Clone, Debug)]
pub struct ToeplitzDiagCounts {
    pub br: usize,
    pub bc: usize,
    pub n_slots: usize,
    pub counts: Vec<u32>, // row-major [br][bc]
}

impl ToeplitzDiagCounts {
    #[inline(always)]
    pub fn get(&self, br: usize, bc: usize) -> u32 {
        self.counts[br * self.bc + bc]
    }

    pub fn total(&self) -> u64 {
        self.counts.iter().map(|&x| x as u64).sum()
    }
}

#[derive(Clone, Debug)]
pub struct ToeplitzCounter {
    pub in_order: PreparedLayout,
    pub out_order: PreparedLayout,
}

impl ToeplitzCounter {
    pub fn new(in_order: PreparedLayout, out_order: PreparedLayout) -> Self {
        assert_eq!(in_order.layout.b(), out_order.layout.b());
        Self {
            in_order,
            out_order,
        }
    }

    pub fn count_dense_single_thread(
        &self,
        r: usize,
        s: usize,
        stride: usize,
        n_slots: usize,
    ) -> ToeplitzDiagCounts {
        let params = CountParams::new(&self.in_order, &self.out_order, r, s, stride, n_slots);
        let mut words = vec![0u64; params.total_words];

        count_kernel(
            &self.in_order,
            &self.out_order,
            &params,
            &mut words,
            0,
            self.out_order.layout.b() * self.out_order.layout.c_real,
        );

        words_to_counts(&params, words)
    }

    pub fn count_dense_parallel(
        &self,
        r: usize,
        s: usize,
        stride: usize,
        n_slots: usize,
    ) -> ToeplitzDiagCounts {
        let params = CountParams::new(&self.in_order, &self.out_order, r, s, stride, n_slots);
        let bm_total = self.out_order.layout.b() * self.out_order.layout.c_real;

        let merged = (0..bm_total)
            .into_par_iter()
            .fold(
                || vec![0u64; params.total_words],
                |mut local_words, bm| {
                    count_kernel(
                        &self.in_order,
                        &self.out_order,
                        &params,
                        &mut local_words,
                        bm,
                        bm + 1,
                    );
                    local_words
                },
            )
            .reduce(
                || vec![0u64; params.total_words],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.into_iter()) {
                        *x |= y;
                    }
                    a
                },
            );

        words_to_counts(&params, merged)
    }
}

#[derive(Clone, Debug)]
struct CountParams {
    br_cnt: usize,
    bc_cnt: usize,
    n_slots: usize,
    n_words: usize,
    total_words: usize,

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

    n_slots_is_pow2: bool,
    slot_mask: usize,
}

impl CountParams {
    fn new(
        in_order: &PreparedLayout,
        out_order: &PreparedLayout,
        r: usize,
        s: usize,
        stride: usize,
        n_slots: usize,
    ) -> Self {
        assert!(n_slots > 0);
        assert!(
            r % 2 == 1 && s % 2 == 1,
            "this matches your Python centered window code"
        );

        let total_rows =
            out_order.layout.b() * out_order.layout.c * out_order.layout.h * out_order.layout.w;
        let total_cols =
            in_order.layout.b() * in_order.layout.c * in_order.layout.h * in_order.layout.w;

        let br_cnt = (total_rows + n_slots - 1) / n_slots;
        let bc_cnt = (total_cols + n_slots - 1) / n_slots;
        let n_words = (n_slots + 63) >> 6;
        let total_words = br_cnt * bc_cnt * n_words;

        let h_neighbors =
            build_axis_neighbors(out_order.layout.h_real, in_order.layout.h_real, r, stride);
        let w_neighbors =
            build_axis_neighbors(out_order.layout.w_real, in_order.layout.w_real, s, stride);

        Self {
            br_cnt,
            bc_cnt,
            n_slots,
            n_words,
            total_words,

            out_b: out_order.layout.b(),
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

            n_slots_is_pow2: n_slots.is_power_of_two(),
            slot_mask: n_slots.wrapping_sub(1),
        }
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
fn count_kernel(
    in_order: &PreparedLayout,
    out_order: &PreparedLayout,
    p: &CountParams,
    words: &mut [u64],
    bm_begin: usize,
    bm_end: usize,
) {
    for bm in bm_begin..bm_end {
        let b = bm / p.out_c_real;
        let m = bm % p.out_c_real;

        debug_assert!(b < p.out_b);

        for oh in 0..p.out_h_real {
            let row_base = ((b * p.out_c + m) * p.out_h + oh) * p.out_w;
            let hlist = unsafe { p.h_neighbors.get_unchecked(oh) };

            for ow in 0..p.out_w_real {
                let row = out_order.idx_linear(row_base + ow) as usize;
                let br = row / p.n_slots;
                let rr = row - br * p.n_slots;
                let block_base = br * (p.bc_cnt * p.n_words);

                let wlist = unsafe { p.w_neighbors.get_unchecked(ow) };

                for c in 0..p.in_c_real {
                    let col_ch_base = (b * p.in_c + c) * p.in_h * p.in_w;

                    for &ih in hlist.iter() {
                        let col_row_base = col_ch_base + ih * p.in_w;

                        for &iw in wlist.iter() {
                            let col = in_order.idx_linear(col_row_base + iw) as usize;
                            let bc = col / p.n_slots;
                            let cc = col - bc * p.n_slots;

                            let diag = if p.n_slots_is_pow2 {
                                cc.wrapping_sub(rr) & p.slot_mask
                            } else if cc >= rr {
                                cc - rr
                            } else {
                                cc + p.n_slots - rr
                            };

                            let word = diag >> 6;
                            let bit = diag & 63;
                            let idx = block_base + bc * p.n_words + word;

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

fn words_to_counts(p: &CountParams, words: Vec<u64>) -> ToeplitzDiagCounts {
    let mut counts = vec![0u32; p.br_cnt * p.bc_cnt];

    for br in 0..p.br_cnt {
        for bc in 0..p.bc_cnt {
            let base = (br * p.bc_cnt + bc) * p.n_words;
            let mut acc = 0u32;
            for k in 0..p.n_words {
                acc += words[base + k].count_ones();
            }
            counts[br * p.bc_cnt + bc] = acc;
        }
    }

    ToeplitzDiagCounts {
        br: p.br_cnt,
        bc: p.bc_cnt,
        n_slots: p.n_slots,
        counts,
    }
}

pub struct PreparedDenseJob<'a> {
    in_order: &'a PreparedLayout,
    out_order: &'a PreparedLayout,
    params: CountParams,
}

impl ToeplitzCounter {
    pub fn prepare_dense_job(
        &self,
        r: usize,
        s: usize,
        stride: usize,
        n_slots: usize,
    ) -> PreparedDenseJob<'_> {
        PreparedDenseJob {
            in_order: &self.in_order,
            out_order: &self.out_order,
            params: CountParams::new(&self.in_order, &self.out_order, r, s, stride, n_slots),
        }
    }
}

impl<'a> PreparedDenseJob<'a> {
    #[inline(always)]
    pub fn alloc_scratch(&self) -> Vec<u64> {
        vec![0u64; self.params.total_words]
    }

    pub fn run_total_only_with_scratch(&self, words: &mut [u64]) -> u64 {
        assert_eq!(words.len(), self.params.total_words);
        words.fill(0);

        count_kernel(
            self.in_order,
            self.out_order,
            &self.params,
            words,
            0,
            self.out_order.layout.b() * self.out_order.layout.c_real,
        );

        words.iter().map(|w| w.count_ones() as u64).sum()
    }
}

pub fn bench_batch_same_params(
    job: &PreparedDenseJob<'_>,
    workers: usize,
    repeats_per_worker: usize,
) {
    let t0 = Instant::now();
    let mut checksums = vec![0u64; workers];

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);

        for tid in 0..workers {
            handles.push(scope.spawn(move || {
                let mut scratch = job.alloc_scratch();
                let mut checksum = 0u64;

                for _ in 0..repeats_per_worker {
                    checksum ^= job.run_total_only_with_scratch(&mut scratch);
                }

                (tid, checksum)
            }));
        }

        for h in handles {
            let (tid, checksum) = h.join().unwrap();
            checksums[tid] = checksum;
        }
    });

    let wall = t0.elapsed();
    let total_jobs = workers * repeats_per_worker;
    let throughput = total_jobs as f64 / wall.as_secs_f64();
    let final_checksum = checksums.into_iter().fold(0u64, |a, b| a ^ b);

    println!(
        "workers={}, repeats/worker={}, total_jobs={}, wall={:.3?}, throughput={:.2} jobs/s, checksum={}",
        workers, repeats_per_worker, total_jobs, wall, throughput, final_checksum
    );
}

fn main() {
    let in_layout = Layout::new(64, 64, 64, None, None, None, (1, 1, 1), (1, 1), (1, 1));
    let out_layout = Layout::new(64, 64, 64, None, None, None, (1, 1, 1), (1, 1), (1, 1));

    let in_order = PreparedLayout::new(in_layout);
    let out_order = PreparedLayout::new(out_layout);
    let counter = ToeplitzCounter::new(in_order, out_order);

    let job = counter.prepare_dense_job(3, 3, 1, 1 << 15);

    bench_batch_same_params(&job, 16, 16);
}
