use num_complex::Complex64;

pub trait OdeOutput: Send {
    fn initialize(&mut self, _t: f64, _y: &[f64]) {}
    fn push(&mut self, t: f64, y: &[f64]);
    fn push_solver_integral_interpolated(
        &mut self,
        t: f64,
        _y0: &[f64],
        y1: &[f64],
        _h: f64,
        _theta: f64,
    ) {
        self.push(t, y1);
    }
    fn times(&self) -> &[f64];
    fn solver_integral_weights(&self) -> Option<&[(usize, f64)]> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegralMethod {
    Solver,
    Sampled,
}

impl IntegralMethod {
    pub fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "solver" => Ok(Self::Solver),
            "sampled" => Ok(Self::Sampled),
            other => Err(format!(
                "integral_method must be 'solver' or 'sampled', got {other:?}"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct OdeOutputResult {
    pub times: Vec<f64>,
    pub values: OdeOutputValues,
    pub width: usize,
}

#[derive(Clone, Debug)]
pub enum OdeOutputValues {
    Full(Vec<f64>),
    Real(Vec<f64>),
    Complex(Vec<Complex64>),
}

pub struct FullOutput {
    times: Vec<f64>,
    values: Vec<f64>,
    dim: usize,
}

impl FullOutput {
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn new(dim: usize, capacity: usize) -> Self {
        Self {
            times: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity * dim),
            dim,
        }
    }

    pub fn finish(self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times,
            values: OdeOutputValues::Full(self.values),
            width: self.dim,
        }
    }

    pub fn reset(&mut self) {
        self.times.clear();
        self.values.clear();
    }

    pub fn snapshot(&self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times.clone(),
            values: OdeOutputValues::Full(self.values.clone()),
            width: self.dim,
        }
    }
}

impl OdeOutput for FullOutput {
    fn push(&mut self, t: f64, y: &[f64]) {
        self.times.push(t);
        self.values.extend_from_slice(y);
    }

    fn times(&self) -> &[f64] {
        &self.times
    }
}

pub struct PopulationsOutput {
    times: Vec<f64>,
    values: Vec<f64>,
    indices: Vec<usize>,
}

impl PopulationsOutput {
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn new(indices: Vec<usize>, capacity: usize) -> Self {
        let width = indices.len();
        Self {
            times: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity * width),
            indices,
        }
    }

    pub fn finish(self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times,
            values: OdeOutputValues::Real(self.values),
            width: self.indices.len(),
        }
    }

    pub fn reset(&mut self) {
        self.times.clear();
        self.values.clear();
    }

    pub fn snapshot(&self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times.clone(),
            values: OdeOutputValues::Real(self.values.clone()),
            width: self.indices.len(),
        }
    }
}

impl OdeOutput for PopulationsOutput {
    fn push(&mut self, t: f64, y: &[f64]) {
        self.times.push(t);
        for &idx in &self.indices {
            self.values.push(y[idx]);
        }
    }

    fn times(&self) -> &[f64] {
        &self.times
    }
}

pub struct SelectedOutput {
    times: Vec<f64>,
    values: Vec<Complex64>,
    extractions: Vec<SelectedExtraction>,
}

#[derive(Clone, Debug)]
pub enum SelectedExtraction {
    Real(usize),
    ComplexPair { real_idx: usize, imag_idx: usize },
    ComplexPairConj { real_idx: usize, imag_idx: usize },
}

impl SelectedOutput {
    pub(crate) fn values(&self) -> &[Complex64] {
        &self.values
    }

    pub fn new(extractions: Vec<SelectedExtraction>, capacity: usize) -> Self {
        let width = extractions.len();
        Self {
            times: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity * width),
            extractions,
        }
    }

    pub fn finish(self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times,
            values: OdeOutputValues::Complex(self.values),
            width: self.extractions.len(),
        }
    }

    pub fn reset(&mut self) {
        self.times.clear();
        self.values.clear();
    }

    pub fn snapshot(&self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times.clone(),
            values: OdeOutputValues::Complex(self.values.clone()),
            width: self.extractions.len(),
        }
    }
}

impl OdeOutput for SelectedOutput {
    fn push(&mut self, t: f64, y: &[f64]) {
        self.times.push(t);
        for extraction in &self.extractions {
            match extraction {
                SelectedExtraction::Real(idx) => {
                    self.values.push(Complex64::new(y[*idx], 0.0));
                }
                SelectedExtraction::ComplexPair { real_idx, imag_idx } => {
                    self.values.push(Complex64::new(y[*real_idx], y[*imag_idx]));
                }
                SelectedExtraction::ComplexPairConj { real_idx, imag_idx } => {
                    self.values
                        .push(Complex64::new(y[*real_idx], -y[*imag_idx]));
                }
            }
        }
    }

    fn times(&self) -> &[f64] {
        &self.times
    }
}

pub struct FinalOnlyOutput {
    time: Option<f64>,
    state: Vec<f64>,
    dim: usize,
}

impl FinalOnlyOutput {
    pub fn new(dim: usize) -> Self {
        Self {
            time: None,
            state: vec![0.0; dim],
            dim,
        }
    }

    pub fn finish(self) -> OdeOutputResult {
        let mut times = Vec::new();
        let mut values = Vec::new();
        if let Some(t) = self.time {
            times.push(t);
            values.extend_from_slice(&self.state);
        }
        OdeOutputResult {
            times,
            values: OdeOutputValues::Full(values),
            width: self.dim,
        }
    }

    pub fn reset(&mut self) {
        self.time = None;
        self.state.fill(0.0);
    }

    pub fn snapshot(&self) -> OdeOutputResult {
        let mut times = Vec::new();
        let mut values = Vec::new();
        if let Some(t) = self.time {
            times.push(t);
            values.extend_from_slice(&self.state);
        }
        OdeOutputResult {
            times,
            values: OdeOutputValues::Full(values),
            width: self.dim,
        }
    }
}

impl OdeOutput for FinalOnlyOutput {
    fn push(&mut self, t: f64, y: &[f64]) {
        self.time = Some(t);
        self.state.copy_from_slice(y);
    }

    fn times(&self) -> &[f64] {
        match &self.time {
            Some(_) => std::slice::from_ref(self.time.as_ref().unwrap()),
            None => &[],
        }
    }
}

pub struct WeightedIntegralOutput {
    weights: Vec<(usize, f64)>,
    integral: f64,
    last_t: f64,
    last_value: f64,
    times: Vec<f64>,
    values: Vec<f64>,
    store_trace: bool,
    method: IntegralMethod,
}

/// Save the packed density state together with a solver-native weighted
/// integral carried as the final coordinate of the augmented ODE state.
pub struct FullAndIntegralOutput {
    dim: usize,
    weights: Vec<(usize, f64)>,
    times: Vec<f64>,
    values: Vec<f64>,
}

impl FullAndIntegralOutput {
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn new(dim: usize, weights: Vec<(usize, f64)>, capacity: usize) -> Self {
        Self {
            dim,
            weights,
            times: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity * (dim + 1)),
        }
    }

    fn push_state_and_integral(&mut self, t: f64, y: &[f64], integral: f64) {
        self.times.push(t);
        self.values.extend_from_slice(&y[..self.dim]);
        self.values.push(integral);
    }

    pub fn finish(self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times,
            values: OdeOutputValues::Full(self.values),
            width: self.dim + 1,
        }
    }

    pub fn reset(&mut self) {
        self.times.clear();
        self.values.clear();
    }

    pub fn snapshot(&self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times.clone(),
            values: OdeOutputValues::Full(self.values.clone()),
            width: self.dim + 1,
        }
    }
}

// Fixed-step solvers call `push_solver_integral_interpolated` for interior save
// times. That is only right for the integral component: the full state stored
// here would be the end-of-step `y1`. Both solve entry points therefore reject
// `full_and_integral` with fixed-step solvers; keep that guard if this changes.
impl OdeOutput for FullAndIntegralOutput {
    fn push(&mut self, t: f64, y: &[f64]) {
        self.push_state_and_integral(t, y, y[self.dim]);
    }

    fn times(&self) -> &[f64] {
        &self.times
    }

    fn solver_integral_weights(&self) -> Option<&[(usize, f64)]> {
        Some(&self.weights)
    }

    fn push_solver_integral_interpolated(
        &mut self,
        t: f64,
        y0: &[f64],
        y1: &[f64],
        h: f64,
        theta: f64,
    ) {
        let theta2 = theta * theta;
        let theta3 = theta2 * theta;
        let h00 = 2.0 * theta3 - 3.0 * theta2 + 1.0;
        let h10 = theta3 - 2.0 * theta2 + theta;
        let h01 = -2.0 * theta3 + 3.0 * theta2;
        let h11 = theta3 - theta2;
        let rate0: f64 = self.weights.iter().map(|&(i, w)| w * y0[i]).sum();
        let rate1: f64 = self.weights.iter().map(|&(i, w)| w * y1[i]).sum();
        let integral = h00 * y0[self.dim] + h10 * h * rate0 + h01 * y1[self.dim] + h11 * h * rate1;
        self.push_state_and_integral(t, y1, integral);
    }
}

impl WeightedIntegralOutput {
    pub(crate) fn values(&self) -> &[f64] {
        if self.store_trace {
            &self.values
        } else {
            std::slice::from_ref(&self.integral)
        }
    }

    pub fn new(weights: Vec<(usize, f64)>) -> Self {
        Self::new_with_trace(weights, false, 1, IntegralMethod::Solver)
    }

    pub fn new_with_trace(
        weights: Vec<(usize, f64)>,
        store_trace: bool,
        capacity: usize,
        method: IntegralMethod,
    ) -> Self {
        Self {
            weights,
            integral: 0.0,
            last_t: f64::NAN,
            last_value: 0.0,
            times: Vec::with_capacity(if store_trace { capacity } else { 1 }),
            values: Vec::with_capacity(if store_trace { capacity } else { 1 }),
            store_trace,
            method,
        }
    }

    pub fn finish(mut self) -> OdeOutputResult {
        if !self.store_trace {
            self.values.clear();
            self.values.push(self.integral);
        }
        OdeOutputResult {
            times: self.times,
            values: OdeOutputValues::Real(self.values),
            width: 1,
        }
    }

    pub fn reset(&mut self) {
        self.integral = 0.0;
        self.last_t = f64::NAN;
        self.last_value = 0.0;
        self.times.clear();
        self.values.clear();
    }

    pub fn snapshot(&self) -> OdeOutputResult {
        let values = if self.store_trace {
            self.values.clone()
        } else {
            vec![self.integral]
        };
        OdeOutputResult {
            times: self.times.clone(),
            values: OdeOutputValues::Real(values),
            width: 1,
        }
    }
}

impl OdeOutput for WeightedIntegralOutput {
    fn initialize(&mut self, t: f64, y: &[f64]) {
        if self.method == IntegralMethod::Sampled {
            self.last_t = t;
            self.last_value = self.weights.iter().map(|&(i, w)| w * y[i]).sum();
        }
    }

    fn push(&mut self, t: f64, y: &[f64]) {
        if self.method == IntegralMethod::Solver {
            self.integral = *y.last().expect("solver integral state is appended");
        } else {
            let value: f64 = self.weights.iter().map(|&(i, w)| w * y[i]).sum();
            if self.last_t.is_finite() {
                self.integral += 0.5 * (self.last_value + value) * (t - self.last_t);
            }
            self.last_t = t;
            self.last_value = value;
        }
        if self.store_trace {
            self.times.push(t);
            self.values.push(self.integral);
        } else if self.times.is_empty() {
            self.times.push(t);
        } else {
            self.times[0] = t;
        }
    }

    fn times(&self) -> &[f64] {
        &self.times
    }

    fn solver_integral_weights(&self) -> Option<&[(usize, f64)]> {
        (self.method == IntegralMethod::Solver).then_some(&self.weights)
    }

    fn push_solver_integral_interpolated(
        &mut self,
        t: f64,
        y0: &[f64],
        y1: &[f64],
        h: f64,
        theta: f64,
    ) {
        let theta2 = theta * theta;
        let theta3 = theta2 * theta;
        let h00 = 2.0 * theta3 - 3.0 * theta2 + 1.0;
        let h10 = theta3 - 2.0 * theta2 + theta;
        let h01 = -2.0 * theta3 + 3.0 * theta2;
        let h11 = theta3 - theta2;
        let rate0: f64 = self.weights.iter().map(|&(i, w)| w * y0[i]).sum();
        let rate1: f64 = self.weights.iter().map(|&(i, w)| w * y1[i]).sum();
        self.integral =
            h00 * y0[y0.len() - 1] + h10 * h * rate0 + h01 * y1[y1.len() - 1] + h11 * h * rate1;
        if self.store_trace {
            self.times.push(t);
            self.values.push(self.integral);
        } else if self.times.is_empty() {
            self.times.push(t);
        } else {
            self.times[0] = t;
        }
    }
}

pub struct WeightedRateOutput {
    weights: Vec<(usize, f64)>,
    times: Vec<f64>,
    values: Vec<f64>,
}

impl WeightedRateOutput {
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn new(weights: Vec<(usize, f64)>, capacity: usize) -> Self {
        Self {
            weights,
            times: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }

    pub fn finish(self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times,
            values: OdeOutputValues::Real(self.values),
            width: 1,
        }
    }

    pub fn reset(&mut self) {
        self.times.clear();
        self.values.clear();
    }

    pub fn snapshot(&self) -> OdeOutputResult {
        OdeOutputResult {
            times: self.times.clone(),
            values: OdeOutputValues::Real(self.values.clone()),
            width: 1,
        }
    }
}

impl OdeOutput for WeightedRateOutput {
    fn push(&mut self, t: f64, y: &[f64]) {
        let value: f64 = self.weights.iter().map(|&(i, w)| w * y[i]).sum();
        self.times.push(t);
        self.values.push(value);
    }

    fn times(&self) -> &[f64] {
        &self.times
    }
}
