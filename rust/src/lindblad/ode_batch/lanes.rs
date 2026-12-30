//! Adaptive batches with interleaved initial conditions and one common drive.
use super::*;
use crate::lindblad::rhs::lanes::Group;
use crate::lindblad::rhs::reduced::Blocks;
use crate::ode::output::OdeOutput;

pub(super) struct Batch<'a> {
    pub reduce: bool,
    pub plan: &'a PreparedLindbladPlan,
    pub solver: OdeSolver,
    pub y0_batch: &'a [f64],
    pub trajectory_count: usize,
    pub t0: f64,
    pub t1: f64,
    pub options: &'a OdeOptions,
    pub output: &'a OutputSpec,
    pub parallel: bool,
    pub threads: Option<usize>,
}

// Deinterleave only at requested output times. Reuse the ordinary projections
// (including conjugation for lower-triangle selections) for each active lane.
struct LaneOutput<'a, const L: usize> {
    rows: Vec<ConcreteOutput>,
    state: Vec<f64>,
    blocks: Option<&'a Blocks>,
    times: Vec<f64>,
}

impl<const L: usize> OdeOutput for LaneOutput<'_, L> {
    fn times(&self) -> &[f64] {
        &self.times
    }
    fn push(&mut self, t: f64, y: &[f64]) {
        self.times.push(t);
        for (lane, row) in self.rows.iter_mut().enumerate() {
            if let Some(b) = self.blocks {
                let mut coords = y.chunks_exact(L);
                for (&idx, src) in b.map.iter().zip(&mut coords) {
                    self.state[idx] = src[lane];
                }
                if let Some(integral) = coords.next() {
                    *self.state.last_mut().unwrap() = integral[lane];
                }
            } else {
                for (dst, src) in self.state.iter_mut().zip(y.chunks_exact(L)) {
                    *dst = src[lane];
                }
            }
            let output: &mut dyn OdeOutput = match row {
                ConcreteOutput::Populations(o) => o,
                ConcreteOutput::Selected(o) => o,
                ConcreteOutput::Full(o) => o,
                ConcreteOutput::FullAndIntegral(o) => o,
                ConcreteOutput::WeightedIntegral(o) => o,
                ConcreteOutput::WeightedRate(o) => o,
            };
            output.push(t, &self.state);
        }
    }
}

impl Batch<'_> {
    fn group<const L: usize>(
        &self,
        start: usize,
        blocks: Option<&Blocks>,
    ) -> Result<(Vec<ConcreteOutput>, OdeStats), String> {
        let active = (self.trajectory_count - start).min(L);
        let dim = self.plan.layout.packed_len();
        // An observable gets its own integral coordinate per lane. These coordinates
        // are excluded from the adaptive controller, as for an independent solve.
        let weights = match self.output {
            OutputSpec::FullAndIntegral { weights, .. }
            | OutputSpec::WeightedIntegral { weights, .. } => Some(weights.as_slice()),
            _ => None,
        };
        let mut rhs = Group::<L>::new(blocks, self.plan, weights)?;
        let mut y = vec![0.; rhs.dim()];
        for lane in 0..L {
            // Duplicate the last real state in unused lanes so the maximum error is unchanged.
            let row = if self.y0_batch.len() == dim {
                0
            } else {
                start + lane.min(active - 1)
            };
            let src = &self.y0_batch[row * dim..(row + 1) * dim];
            if let Some(b) = blocks {
                for (v, &idx) in y.chunks_exact_mut(L).zip(&b.map) {
                    v[lane] = src[idx];
                }
            } else {
                for (v, &x) in y.chunks_exact_mut(L).zip(src) {
                    v[lane] = x;
                }
            }
        }
        let capacity = self.options.saveat.as_ref().map_or(1, Vec::len);
        let mut output = LaneOutput::<L> {
            rows: (0..active).map(|_| self.output.create(capacity)).collect(),
            blocks,
            state: vec![0.; dim + usize::from(weights.is_some())],
            times: Vec::with_capacity(capacity),
        };
        let mut stats = crate::ode::batch::solve_single(
            &mut rhs,
            &y,
            self.t0,
            self.t1,
            self.options,
            &mut output,
            self.solver,
        )?;
        if blocks.is_some() {
            stats.reduced_trajectories = active as u64;
        }
        Ok((output.rows, stats))
    }

    pub(super) fn solve<const L: usize>(&self) -> Result<BatchOdeResult, String> {
        // Validate all real rows once, before launching workers or padding a tail.
        let blocks = if self.reduce {
            let b = Blocks::new(self.plan, false)
                .ok_or("density_reduction=on could not construct Hamiltonian blocks")?;
            for (row, src) in self
                .y0_batch
                .chunks_exact(self.plan.layout.packed_len())
                .enumerate()
            {
                if !b.supports(src) {
                    return Err(format!("density_reduction=on cannot omit cross-block coherence in trajectory {row}"));
                }
            }
            Some(b)
        } else {
            None
        };
        let count = self.trajectory_count.div_ceil(L);
        let run = |index: usize| {
            self.group::<L>(index * L, blocks.as_ref())
                .map_err(|e| format!("SIMD group {index}: {e}"))
        };
        let groups = if !self.parallel || self.threads == Some(1) {
            (0..count).map(run).collect::<Result<Vec<_>, String>>()?
        } else {
            let compute = || {
                (0..count)
                    .into_par_iter()
                    .map(run)
                    .collect::<Result<Vec<_>, String>>()
            };
            if let Some(n) = self.threads {
                cached_thread_pool(n)?.install(compute)?
            } else {
                compute()?
            }
        };
        let mut results = Vec::with_capacity(self.trajectory_count);
        for (rows, mut stats) in groups {
            // Count steps and RHS evaluations once per group.
            for row in rows {
                results.push(Ok((row.finish(), std::mem::take(&mut stats))));
            }
        }
        collect_batch_results(
            results,
            self.trajectory_count,
            self.output.is_complex(),
            false,
            self.t1,
        )
    }
}
