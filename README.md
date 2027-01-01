[![Python versions on PyPI](https://img.shields.io/pypi/pyversions/centrex-tlf.svg)](https://pypi.python.org/pypi/centrex-tlf/)
[![CeNTREX-TlF version on PyPI](https://img.shields.io/pypi/v/centrex-tlf.svg "CeNTREX-TlF on PyPI")](https://pypi.python.org/pypi/centrex-tlf/)

See the [changelog](https://github.com/ograsdijk/CeNTREX-TlF/blob/main/CHANGELOG.md)
for release notes and migration guidance.

## Extensions
[![CeNTREX-TlF-julia-extension version on PyPI](https://img.shields.io/badge/extension-julia-informational "CeNTREX-TlF-julia-extension on PyPI")](https://github.com/ograsdijk/CeNTREX-TlF-julia-extension) [![CeNTREX-TlF version on PyPI](https://img.shields.io/pypi/v/centrex-tlf-julia-extension.svg "CeNTREX-TlF on PyPI")](https://pypi.python.org/pypi/centrex-tlf-julia-extension/)
# CeNTREX-TlF
Code for generating the CeNTREX TlF States, Hamiltonians, Transitions, Couplings and Lindblad equations.

Consists of six modules:
* `states`
* `hamiltonian`
* `transitions`
* `couplings`
* `lindblad`
* `utils`

`states` has code to generate states and the classes that describe the `CoupledBasisState`, `UncoupledBasisState` and `State`; where `State` holds multiple `CoupledBasisStates` or `UncoupledBasisStates` with different amplitudes, i.e. when superpositions arise.

## Lindblad Solver Performance Options

Prepare a problem once and reuse it across solves and scans. When you rebuild
an OBE system at a different field, the rotating-frame builder can reuse
symbolic diagonal expressions. It still evaluates the current energies and
couplings on every build.

### CPU solves

The default Rust mode, `structured_sparse_dense_diag_soa_single_unpack` (D+S+U),
handles diagonal terms directly, accumulates real and imaginary parts separately
and unpacks the density matrix once per RHS call. During preparation,
`cpu_kernel="auto"` selects AVX2/FMA when supported and falls back safely.
The AVX2/FMA kernel uses precompiled rows for common system sizes and a dynamic
width for other sizes. No per-system compilation is required.

DOPRI5, Tsit5 and DOP853 also vectorize stage arithmetic and single-trajectory error
estimation on AVX2 CPUs. For loosely connected systems the default
`density_reduction="auto"` can skip identically zero coherences. See the
[eligibility rules](README_OBE_SOLVER.md#adaptive-cpu-density-reduction) and
[paired benchmarks](benchmarks/optimization_screen_042/combined.md).

```python
from centrex_tlf import lindblad

result = lindblad.solve_lindblad(prepared, rho0, (0.0, t_end))
```

For several initial states with the same drive, start with independent stepping
(`simd_lanes=1`). On AVX2/FMA CPUs, `dopri5`, `tsit5` and `dop853` can also group 2, 4 or
8 trajectories per worker. For example, with 32 initial states and eight workers,
try four lanes and compare against the default.

```python
batch = lindblad.solve_lindblad_batch(
    prepared, rho0_batch, (0.0, t_end),
    solver="dopri5", parallel=True, threads=8, simd_lanes=4,
)
```

Each group shares a step size. Detuning scans can be grouped the same way with
`simd_lanes="auto"`, which groups only when that should be faster. The [solver guide](README_OBE_SOLVER.md#optional-simd-across-initial-states)
covers lane selection and [CPU kernel choices](README_OBE_SOLVER.md#packed-dsu-cpu-kernels).
All eight D/S/U combinations and `execution_mode="expanded_sparse"` remain available.

`solver="dop853"` takes the same options as `dopri5` and is usually 1.3 to 1.9x faster at the
same tolerance, except for drives with frequent polarization switching. See the
[solver guide](README_OBE_SOLVER.md#dop853-solver).

### Repeated CUDA scans

For fixed-step CUDA ODE solves, use `fixed_ck54` or `fixed_tsit5` with a
decomposed problem and a step size you have checked for convergence.
CUDA uses `expanded_sparse` by default. To reuse device buffers and captured
graphs across scans, open one session for the unchanged prepared problem.
Each `rows` array below has one column per entry in `slots`.

```python
with lindblad.CudaLindbladSession(prepared) as session:
    for rows in parameter_batches:
        scan = lindblad.parameter_scan(
            prepared, rho0, (0.0, t_end),
            parameter_slots=slots, parameter_batch=rows,
            evolution_device="cuda", solver="fixed_ck54", dt=dt,
            cuda_session=session,
        )
        print(scan.metadata["cuda_workspace_hits"])
```

Use a separate session for each concurrent caller. Exiting the context releases
the session's references to device resources. See the [CUDA guide](README_OBE_SOLVER.md#optional-batched-cuda-ode-integration)
for installation, supported outputs and when a workspace is rebuilt.

### Benchmarks

Measured on one desktop PC. Expect other times, and possibly other break-even points, on other
hardware.

| | |
|---|---|
| CPU | AMD Ryzen 7 9800X3D, 8 cores, 16 threads, 96 MB L3 cache |
| Memory | 64 GB DDR5-6000 |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16 GB |
| Software | Windows 11 Pro, Python 3.11, NumPy 2.3, SciPy 1.16, CuPy 14.2 (CUDA 13) |

**Static drives on the CPU.** Seconds for a whole detuning scan with one initial state per point, 16
threads. `dopri5` and `dop853` use `reltol=1e-6, abstol=1e-8, simd_lanes="auto"`.

| System | Points | Interaction | `dopri5` | `dop853` | `dense_eig` |
|---|---|---|---|---|---|
| P(2) F1'=3/2 F'=1, 29 levels | 128 | 20 µs | 0.71 | 0.36 | **0.21** |
| | | 100 µs | 3.4 | 1.8 | **0.21** |
| R(2) F1'=7/2 F'=3, 38 levels | 64 | 20 µs | 0.44 | **0.25** | 0.75 |
| | | 100 µs | 2.0 | 1.3 | **0.80** |
| R(3) F1'=7/2 F'=4, 49 levels | 32 | 20 µs | 1.5 | **0.95** | 21 |
| | | 100 µs | 8.2 | **4.8** | 21 |
| Rotational cooling, frozen drive, 70 levels | 8 | 20 µs | 1.8 | **1.3** | 59 |
| | | 100 µs | 9.9 | **5.8** | 59 |

**Time-dependent drives on the CPU.** Speed of `dop853` relative to `dopri5`, same settings.

| System | Levels | Speed |
|---|---|---|
| R(0) F1'=3/2 F'=2 | 10 | 1.3x |
| Q(1) F1'=1/2 F'=0 | 17 | 1.6x |
| P(2) F1'=3/2 F'=1 | 29 | 1.8x |
| R(2) F1'=7/2 F'=3 | 38 | 1.5x |
| R(3) F1'=7/2 F'=4 | 49 | 1.6x |
| State cleanup 1, X/Z switching | 26 | 1.0x |
| Rotational cooling, polarization switching | 70 | 0.9x |

**Time-dependent drives on the GPU.** Seconds for 1020 trajectories (516 for R(3)) through five
Gaussian passes, at the longest stable step tested.

| System | `fixed_tsit5` | `fixed_ck54` | `fixed_ck54`, `coupling_precision="single"` |
|---|---|---|---|
| P(2), 29 levels, 40 µs | 5.5 | 2.3 | **1.9** |
| R(2), 38 levels, 40 µs | 5.6 | 2.5 | **1.8** |
| R(3), 49 levels, 10 µs | 7.3 | 2.5 | **1.3** |

The solver guide has the errors, step sizes and limits for
[`dop853`](README_OBE_SOLVER.md#dop853-solver),
[`dense_eig`](README_OBE_SOLVER.md#dense-solver-for-constant-fields-and-drives),
[`dyson`](README_OBE_SOLVER.md#dyson-series-solver-for-time-dependent-drives) and
[the GPU solvers](README_OBE_SOLVER.md#optional-batched-cuda-ode-integration).

## Dependencies
* `numpy`
* `scipy`
* `sympy`
* `pandas`
  
## Installation
`python -m pip install .`  
where `.` is the path to the directory. To install directly from `Github` use:  
`python -m pip install git+https://github.com/ograsdijk/CeNTREX-TlF`

# `states`
`states` contains the functions and classes to represent the TlF states:  
`CoupledBasisState` is a class representing a TlF state with coupled quantum numbers, i.e. F, mF, F1, J, I1, I2, Ω, P.  
`UncoupledBasisState` is a class representing a TlF state with uncoupled quantum numbers, i.e. J, mJ, I1, m1, I2, m2, Ω, P.  
Finally `State` is a class representing a collection of states, since in most cases the TlF molecules are in a superposition state.

```Python
from centrex_tlf import states
states.CoupledBasisState(F=1, mF=0, F1 = 1/2, J = 0, I1 = 1/2, I2 = 1/2, Omega = 0, P = 1)
```
or using some of the functions to generate all hyperfine substates in a given J level: 
```Python
from centrex_tlf import states
QN = states.generate_uncoupled_states_ground(Js = [0,1])
```
which returns an array containing the UncoupledBasisStates
```python
array([|X, J = 0, mJ = 0, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = -1/2, P = +, Ω = 0>,
       |X, J = 0, mJ = 0, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = 1/2, P = +, Ω = 0>,
       |X, J = 0, mJ = 0, I₁ = 1/2, m₁ = 1/2, I₂ = 1/2, m₂ = -1/2, P = +, Ω = 0>,
       |X, J = 0, mJ = 0, I₁ = 1/2, m₁ = 1/2, I₂ = 1/2, m₂ = 1/2, P = +, Ω = 0>,
       |X, J = 1, mJ = -1, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = -1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = -1, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = 1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = -1, I₁ = 1/2, m₁ = 1/2, I₂ = 1/2, m₂ = -1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = -1, I₁ = 1/2, m₁ = 1/2, I₂ = 1/2, m₂ = 1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = 0, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = -1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = 0, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = 1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = 0, I₁ = 1/2, m₁ = 1/2, I₂ = 1/2, m₂ = -1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = 0, I₁ = 1/2, m₁ = 1/2, I₂ = 1/2, m₂ = 1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = 1, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = -1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = 1, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = 1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = 1, I₁ = 1/2, m₁ = 1/2, I₂ = 1/2, m₂ = -1/2, P = -, Ω = 0>,
       |X, J = 1, mJ = 1, I₁ = 1/2, m₁ = 1/2, I₂ = 1/2, m₂ = 1/2, P = -, Ω = 0>],
      dtype=object)
```
State objects, which are superpositions of BasisStates are also generated easily:
```Python
superposition = 1*QN[0] + 0.1j*QN[1]
```
which returns
```Python
1.00 x |X, J = 0, mJ = 0, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = -1/2, P = +, Ω = 0>
0.00+0.10j x |X, J = 0, mJ = 0, I₁ = 1/2, m₁ = -1/2, I₂ = 1/2, m₂ = 1/2, P = +, Ω = 0>
```
A subset of `State`, `CoupledBasisStates` can be selected with the `QuantumSelector` as follows:
```Python
QN = states.generate_coupled_states_ground(Js = [0,1])
qn_select = states.QuantumSelector(J = 1, mF = 0, electronic = states.ElectronicState.X)
qn_select.get_indices(QN)
```
which returns all the indices with `J=1` and `mJ=0`:
```python
array([ 4,  6,  9, 13], dtype=int64)
```
# `hamiltonian`
`hamiltonian` contains the functions to generate TlF hamiltonians in the X and B state in either coupled or uncoupled form.  
Generating a ground state X hamiltonian can be accomplished easily using some convenience functions:
```Python
from centrex_tlf import states, hamiltonian

# generate the hyperfine sublevels in J=0 and J=1
QN = states.generate_uncoupled_states_ground(Js = [0,1])

# generate a dictionary with X hamiltonian terms
H = hamiltonian.generate_uncoupled_hamiltonian_X(QN)

# create a function outputting the hamiltonian as a function of E and B
Hfunc = hamiltonian.generate_uncoupled_hamiltonian_X_function(H)
```
All functions generating hamiltonians only require a list or array of TlF states. Generating the hamiltonian only for certain hyperfine sublevels is hence also straightforward. The function `calculate_uncoupled_hamiltonian_X` calculates the hamiltonians from scratch, whereas `generate_uncoupled_hamiltonian_X` pulls the non-zero elements from an sqlite database.

To convert a hamiltonian from one basis to another transformation matrices can be generated or calculated
(`generate_transform_matrix` pulls non-zero matrix elements from an sqlite database, `calculate_transform_matrix` does the full element wise calculation):
```Python
from centrex_tlf import states, hamiltonian

# generate the hyperfine sublevels in J=0 and J=1
QN = states.generate_uncoupled_states_ground(Js = [0,1])
# generate the coupled hyperfine sublevels in J=0 and J=1
QNc = states.generate_coupled_states_ground(Js = [0,1])

# generate a dictionary with X hamiltonian terms
H = hamiltonian.generate_uncoupled_hamiltonian_X(QN)
Hfunc = hamiltonian.generate_uncoupled_hamiltonian_X_function(H)
H0 = Hfunc(E = [0,0,0], B = [0,0,1e-3])

# generate the transformation matrix
transform = hamiltonian.generate_transform_matrix(QN, QNc)

# calculate the transformed matrix
H0c = transform.conj().T@H0@transform
```
This is mostly used for optical bloch simulations where the coupled states representation is more convenient.

## Stark Shift Example
To calculate the energy levels as a function of the electric field the following code can be used, which calculates all energies up to `J=6` but only plots the `|J=2, mJ=0>` hyperfine levels. These are the states focussed by the electrostatic quadrupole lens in the CeNTREX experiment.
![Quadrupole Lens States](quadrupole_lens_states.png)
```Python
import numpy as np
import matplotlib.pyplot as plt

from centrex_tlf import states, hamiltonian

# generate states up to J=6
QN = states.generate_uncoupled_states_ground(Js=np.arange(7))

# generate the X hamiltonian terms
H = hamiltonian.generate_uncoupled_hamiltonian_X(QN)

# create a function outputting the hamiltonian as a function of E and B
Hfunc = hamiltonian.generate_uncoupled_hamiltonian_X_function(H)

# V/cm
Ez = np.linspace(0, 50e3, 101)

# generate the Hamiltonian for (almost) zero field, add a small field to make states
# non-degenerate
Hi = Hfunc(E=[0, 0, 1e-3], B=[0, 0, 1e-3])
E, V = np.linalg.eigh(Hi)

# get the true superposition-states of the system
QN_states = hamiltonian.matrix_to_states(V, QN)

# original eigenvectors used in tracking states as energies change order
V_track = V.copy()

# indices of the J=2, mJ=0 states focused by the lens
indices_J2_mJ0 = [
    idx
    for idx, s in enumerate(QN_states)
    if s.largest.J == 2 and s.largest.mJ == 0
]

indices_J012 = [
    idx for idx, s in enumerate(QN_states) if s.largest.J in [0, 1, 2]
]

# empty array for storing energies
energy = np.empty([Ez.size, len(QN)], dtype=np.complex128)

# iterate over the electric field values
for idx, Ei in enumerate(Ez):
    Hi = Hfunc(E=[0, 0, Ei], B=[0, 0, 1e-3])
    E, V = np.linalg.eigh(Hi)

    # sort indices to keep the state order the same
    indices = np.argmax(np.abs(V_track.conj().T @ V), axis=1)
    energy[idx, :] = E[indices]
    V_track[:, :] = V[:, indices]

# plot the J=2, mJ=0 Stark curves
fig, ax = plt.subplots(figsize=(12, 8))
ax.plot(
    Ez,
    (energy.real[:, indices_J2_mJ0] - energy.real[:, indices_J2_mJ0][0, 0])
    / (2 * np.pi * 1e9),
)
ax.set_xlabel("E [V/cm]")
ax.set_ylabel("Energy [GHz]")
ax.set_title("|J=2, mJ=0> Stark Curve")
ax.grid(True)
plt.show()
```

## Transition components versus electric field

`transitions.build_optical_field_grid` tracks the X and B levels adiabatically from zero
field (`hamiltonian.track_levels`) and stores the frequency and dressed E1 coupling of every
X→B component on an adaptive grid of electric fields (along z), interpolated with PCHIP.
For repeated scans, `grid.components` builds interpolators only for the requested line
and parity filter. It caches up to 16 such selections per grid. `grid.at` still returns
every component.

```python
import numpy as np
from centrex_tlf import transitions
from centrex_tlf.couplings import polarization_X

grid = transitions.build_optical_field_grid(J_ground_max=2, E_max_V_cm=300.0)
table = grid.at(171.6)                     # pandas DataFrame, one row per component
for c in grid.components(transitions.R2_F1_7o2_F3, 171.6):
    print(c.lower, c.upper, c.q, c.frequency_Hz / 1e12, c.strength)
weights = grid.strength(polarization_X, 171.6)   # |eps_q|^2 |d_q|^2 per component
grid.save("r_lines.npz")                   # TransitionFieldGrid.load refuses stale files
```

Frequencies are absolute (Hz), with the zero-field R(2) F1'=7/2 F'=3 line at
`constants.X_B_REFERENCE_FREQUENCY_HZ`. Strengths are hints for identifying lines; real
intensities need the optical Bloch equations.

# `couplings`
Code for generating the CeNTREX TlF couplings. 
Includes code for generating branching ratios, electric dipole coupling elements and coupling fields

## Generating branching ratios
The code below generates branching ratios from `|J'=1, F1'=1/2, mF=0>` to all states in the `J=1` manifold.
```Python
from centrex_tlf import states, couplings

excited_state = states.CoupledBasisState(
    J=1, F1=1 / 2, F=1, mF=0, I1=1 / 2, I2=1 / 2, Omega=1, P=1
)
qn_select = states.QuantumSelector(J=1)
ground_states = [1*s for s in states.generate_coupled_states_X(qn_select)]
br = couplings.calculate_br(1 * excited_state, ground_states)
```

## Generating couplings
The code below generates the coupling fields for the `J=1` manifold to the `J'=1, F1'=1/2, F'=1` manifold. The returned value is a dataclass `CouplingFields` containing the following fields:  
* `ground_main`
* `excited_main`
* `main_coupling`: the electric dipole coupling between `ground_main` and `excited_main`
* `ground_states`: list of all ground states
* `excited_states`: list of all excited states
* `fields`: a list of `CouplingField` dataclasses with the following fields:  
  * `polarization`: polarization vector
  * `field`: coupling field in the `ground_states` + `excited_states` basis

```Python
from centrex_tlf import states, couplings

qn_select = states.QuantumSelector(J=1)
ground_states = states.generate_coupled_states_X(qn_select)

qn_select = states.QuantumSelector(J=1, F1=1 / 2, F=1, P=1, Ω=1)
excited_states = states.generate_coupled_states_B(qn_select)

# the generate_coupling_field_* functions requires lists as inputs, not np.ndarrays
QN = list(1 * np.append(ground_states, excited_states))
ground_states = [1*s for s in  ground_states]
excited_states = [1*s for s in excited_states]

H_rot = np.eye(len(QN), dtype=complex) * np.arange(len(QN))
V_ref = np.eye(len(QN))
pol_vecs = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])]
normalize_pol = True

coupling = couplings.generate_coupling_field_automatic(
    ground_states_approx = ground_states, 
    excited_states_approx = excited_states, 
    QN_basis = QN,
    H_rot = H_rot, 
    QN = QN, 
    V_ref = V_ref, 
    pol_vecs = pol_vecs, 
    normalize_pol = normalize_pol
)
```
