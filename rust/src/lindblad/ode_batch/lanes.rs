//! Adaptive batches of interleaved trajectories with one common off-diagonal drive.
use super::*;
use crate::lindblad::rhs::lanes::Group;
use crate::lindblad::rhs::reduced::Blocks;
use crate::lindblad::rhs::DensityReduction;
use crate::ode::output::OdeOutput;

pub(super) struct Batch<'a> {
    pub reduce: bool,
    pub slots: &'a [usize],
    pub parameters: Option<&'a [Complex64]>,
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

fn compare(a: &[Complex64], b: &[Complex64], columns: &[usize]) -> std::cmp::Ordering {
    columns
        .iter()
        .map(|&k| {
            a[k].re
                .total_cmp(&b[k].re)
                .then(a[k].im.total_cmp(&b[k].im))
        })
        .find(|o| o.is_ne())
        .unwrap_or(std::cmp::Ordering::Equal)
}

impl Batch<'_> {
    fn parameter_row(&self, row: usize) -> &[Complex64] {
        let width = self.slots.len();
        &self.parameters.unwrap_or(&[])[row * width..(row + 1) * width]
    }

    /// Whether four-lane groups are expected to beat independent stepping.
    /// Benchmarks show losses with the full density, with fewer groups than
    /// workers, and with mostly padded groups.
    pub(super) fn worth_grouping(&self, reduction: DensityReduction) -> bool {
        if reduction == DensityReduction::Off || !self.plan.cpu_kernel.is_avx2_fma() {
            return false;
        }
        let workers = match (self.parallel, self.threads) {
            (false, _) => 1,
            (true, Some(n)) => n,
            (true, None) => rayon::current_num_threads(),
        };
        // Cheap bound first: small batches skip the structural checks.
        if self.trajectory_count < 4 * workers {
            return false;
        }
        let Ok(groups) = self.groups::<4>() else {
            return false;
        };
        if groups.len() < workers || self.trajectory_count < 3 * groups.len() {
            return false;
        }
        Blocks::new(self.plan, reduction == DensityReduction::Auto).is_some_and(|b| {
            self.y0_batch
                .chunks_exact(self.plan.layout.packed_len())
                .all(|y| b.supports(y))
        })
    }

    /// Rows integrated together. With parameters, groups hold rows that share
    /// every off-diagonal parameter, ordered by the diagonal ones so that
    /// neighbouring detunings share a step.
    fn groups<const L: usize>(&self) -> Result<Vec<Vec<usize>>, String> {
        let mut order: Vec<usize> = (0..self.trajectory_count).collect();
        if self.parameters.is_none() || self.slots.is_empty() {
            return Ok(order.chunks(L).map(<[usize]>::to_vec).collect());
        }
        let plan = self.plan;
        let (diagonal, shared): (Vec<usize>, Vec<usize>) = (0..self.slots.len()).partition(|&k| {
            plan.hamiltonian_plan
                .diagonal_coefficients(&plan.parameter_graph, &self.slots[k..=k])
                .is_some()
        });
        let row = |i: usize| self.parameter_row(i);
        order.sort_by(|&a, &b| {
            compare(row(a), row(b), &shared).then_with(|| compare(row(a), row(b), &diagonal))
        });
        let groups: Vec<Vec<usize>> = order
            .chunk_by(|&a, &b| compare(row(a), row(b), &shared).is_eq())
            .flat_map(|rows| rows.chunks(L).map(<[usize]>::to_vec))
            .collect();
        if groups.len() == self.trajectory_count && self.trajectory_count > 1 {
            return Err("simd_lanes found no trajectories to group: rows must share every parameter that changes an off-diagonal Hamiltonian element".into());
        }
        Ok(groups)
    }

    fn group<const L: usize>(
        &self,
        members: &[usize],
        blocks: Option<&Blocks>,
    ) -> Result<(Vec<ConcreteOutput>, OdeStats), String> {
        let active = members.len();
        let dim = self.plan.layout.packed_len();
        // An observable gets its own integral coordinate per lane. These coordinates
        // are excluded from the adaptive controller, as for an independent solve.
        let weights = match self.output {
            OutputSpec::FullAndIntegral { weights, .. }
            | OutputSpec::WeightedIntegral { weights, .. } => Some(weights.as_slice()),
            _ => None,
        };
        let mut rhs = Group::<L>::new(blocks, self.plan, weights)?;
        // Duplicate the last real row in unused lanes so the maximum error is unchanged.
        let rows: [usize; L] = std::array::from_fn(|lane| members[lane.min(active - 1)]);
        if self.parameters.is_some() {
            rhs.set_parameters(self.slots, rows.map(|row| self.parameter_row(row)))?;
        }
        let mut y = vec![0.; rhs.dim()];
        for lane in 0..L {
            let row = if self.y0_batch.len() == dim {
                0
            } else {
                rows[lane]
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
        let members = self.groups::<L>()?;
        let count = members.len();
        let run = |index: usize| {
            self.group::<L>(&members[index], blocks.as_ref())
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
        let mut results: Vec<_> = (0..self.trajectory_count).map(|_| None).collect();
        for (rows, (outputs, mut stats)) in members.iter().zip(groups) {
            // Count steps and RHS evaluations once per group.
            stats.simd_groups = 1;
            for (&row, output) in rows.iter().zip(outputs) {
                results[row] = Some(Ok((output.finish(), std::mem::take(&mut stats))));
            }
        }
        collect_batch_results(
            results.into_iter().flatten().collect(),
            self.trajectory_count,
            self.output.is_complex(),
            false,
            self.t1,
        )
    }
}
