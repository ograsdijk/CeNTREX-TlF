# OBE method-selection screen

Single-trajectory screens and multicore batches (normally 32 rows; RC and the dense N=32 recovery use 8), one BLAS thread per worker. Timings are warm public API calls including output reconstruction. Fixture construction (including any source builder preparation), common plan preparation and validation costs are recorded separately. Three or more interleaved repetitions; ranges are observed minima and maxima.

CUDA is deferred while the GPU is busy. CPU switched fixtures use boundary-aligned intervals with frozen gates; EOM/envelopes retain absolute time. Fixed-step dt is halved until convergence and accuracy both pass. Screens alone do not establish full-transit application performance.

## Model size and sparsity

Structural counts below come from the saved screening manifests. Hamiltonian density is nnz/N²; it is not Liouvillian density. Expanded RHS edges are generated evaluation terms, which need not be unique nonzeros of an assembled Liouvillian. Reachability counts complex-coordinate dependency support and is conservative for real packing; it is not a measured reduced solver dimension. No magnitude cutoff or new simulation is applied here.

| Model | Levels N | Density coordinates N² | H nonzeros | H density | Expanded RHS edges | Decay edges | Reachable coordinates | Runtime coefficients |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cu1 | 26 | 676 | 153 | 22.63% | 4063 | 104 | 488 | 3 |
| r0 | 10 | 100 | 15 | 15.00% | 154 | 14 | 14 | 2 |
| r2_eom | 40 | 1600 | 377 | 23.56% | 15294 | 238 | 1446 | 2 |
| r2_static | 40 | 1600 | 377 | 23.56% | 15294 | 238 | 1446 | 2 |
| rc | 70 | 4900 | 846 | 17.27% | 92562 | 199 | 4360 | 8 |
| state_cleanup_1 | 26 | 676 | 211 | 31.21% | 8690 | 141 | 488 | 3 |
| synthetic_dense_all_to_all_n16 | 16 | 256 | 256 | 100.00% | 4230 | 15 | 256 | 0 |
| synthetic_dense_all_to_all_n32 | 32 | 1024 | 1024 | 100.00% | 33294 | 31 | 1024 | 0 |
| synthetic_dense_all_to_all_n8 | 8 | 64 | 64 | 100.00% | 546 | 7 | 64 | 0 |
| synthetic_sparse_chain_n16 | 16 | 256 | 256 | 100.00% | 660 | 15 | 256 | 0 |
| synthetic_sparse_chain_n32 | 32 | 1024 | 1024 | 100.00% | 2604 | 31 | 1024 | 0 |
| synthetic_sparse_chain_n8 | 8 | 64 | 64 | 100.00% | 168 | 7 | 64 | 0 |

## Workload and time dependence

Durations, batch sizes, outputs and worker counts below describe measured calls, not model construction. A range/list means multiple tested settings. Full-duration variants use the corresponding base model; their time envelopes and parameter graphs are recorded in their own manifests. Grid and split-batch confirmations use the corresponding screening model.

| Fixture / stage | Duration µs | Trajectories per call | Outputs | Workers |
|---|---:|---|---|---|
| cu1 | 1 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| cu1_full | 271.739 | 12 | full_density_history | 8 |
| r0 | 10 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| r0_full | 10 | 4 | endpoint_populations, full_density_history | 1, 8 |
| r0_grid | 10 | 8 | full_density_history | 1, 4, 8 |
| r0_split_batch | 10 | 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| r2_eom | 1 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| r2_eom_full | 108.696 | 4 | full_density_history | 8 |
| r2_static | 1 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| r2_static_full | 108.696 | 4 | endpoint_populations, full_density_history | 1, 8 |
| r2_static_grid | 1 | 8 | full_density_history | 1, 4, 8 |
| r2_static_split_batch | 1 | 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| rc | 1 | 1, 8 | endpoint_populations, full_density_history | 1, 4, 8 |
| rc_full | 200 | 4 | full_density_history | 8 |
| rc_gaussian_full | 200 | 4 | full_density_history | 8 |
| state_cleanup_1 | 1 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| state_cleanup_1_full | 271.739 | 12 | full_density_history | 8 |
| synthetic_dense_all_to_all_n16 | 50 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| synthetic_dense_all_to_all_n32 | 50 | 1, 8 | endpoint_populations, full_density_history | 1, 4, 8 |
| synthetic_dense_all_to_all_n8 | 50 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| synthetic_sparse_chain_n16 | 50 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| synthetic_sparse_chain_n32 | 50 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |
| synthetic_sparse_chain_n8 | 50 | 1, 32 | endpoint_populations, full_density_history | 1, 4, 8 |

Static models: R(0), R(2) without EOM, and the synthetic chain/all-to-all models. R(2) EOM adds phase modulation. RC combines optical and microwave drives with EOM and switching; constant-amplitude RC still has time dependence. RC Gaussian adds one optical Rabi-amplitude Gaussian centered at 100.125 µs with σ = 50 µs over the 200 µs transit; it is not a multipass Gaussian profile. CU1 and state cleanup use switched polarization and multipass time-dependent drives; their fields and initial-state definitions differ.

To transfer these results to another system, compare N², Hamiltonian connectivity, RHS term count, coefficient/time-dependence cost, drive frequencies, duration, requested output and batch size together. Static dense factorization can be reused only for an unchanged generator and compatible initial support. Sparse density alone does not establish a winning RHS or SIMD kernel. The matched solver tables, multicore results and full-duration results below provide separate evidence; full-duration RC retains packed finalists and has no expanded-sparse baseline. Accepted/rejected-step comparisons and aggregate multiprocess peak memory are not available for this suite.

## Measured methods

| Fixture | Solver / RHS / route | Accuracy | Median ms | Range ms |
|---|---|---|---:|---:|
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 13.390 | 13.168-14.174 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 13.472 | 13.427-13.700 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 13.524 | 13.466-13.748 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 13.583 | 13.427-13.663 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 13.610 | 13.367-14.048 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 13.693 | 13.337-19.048 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 14.967 | 14.858-15.056 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 14.991 | 14.851-15.060 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 14.992 | 14.894-15.008 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 15.036 | 14.894-15.237 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 15.056 | 15.004-15.198 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 15.067 | 15.061-17.923 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 15.073 | 15.003-15.399 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 15.082 | 15.044-15.242 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 15.313 | 15.082-17.702 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 16.092 | 15.180-16.630 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 16.234 | 14.957-20.099 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 16.496 | 16.460-18.537 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 16.647 | 14.938-17.749 |
| cu1 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 16.930 | 16.748-17.087 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 17.023 | 16.966-17.374 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 17.294 | 17.210-17.392 |
| cu1 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 17.632 | 17.409-17.804 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 17.876 | 17.874-18.133 |
| cu1 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 18.295 | 17.655-18.458 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 18.407 | 18.212-21.449 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 18.441 | 18.161-18.541 |
| cu1 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 18.630 | 18.594-19.546 |
| cu1 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 19.172 | 19.048-20.651 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 19.258 | 19.052-19.331 |
| cu1 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 19.333 | 19.151-19.502 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 19.462 | 19.381-20.836 |
| cu1 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 19.684 | 19.607-19.760 |
| cu1 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 19.813 | 19.761-20.653 |
| cu1 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 19.887 | 19.866-19.926 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 20.218 | 19.975-22.952 |
| cu1 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 20.249 | 19.955-21.172 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 20.558 | 19.087-22.491 |
| cu1 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 20.618 | 20.507-21.081 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 20.709 | 20.096-25.640 |
| cu1 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 21.108 | 20.340-26.625 |
| cu1 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 23.752 | 20.824-31.007 |
| cu1 | tsit5 / structured / single / cpu | pass | 26.468 | 26.356-26.815 |
| cu1 | dopri5 / structured / single / cpu | pass | 29.872 | 29.671-30.337 |
| cu1 | dopri5 / structured / single / cpu | pass | 31.188 | 30.397-31.935 |
| cu1 | tsit5 / structured_upper / single / cpu | pass | 31.800 | 31.398-33.156 |
| cu1 | dopri5 / structured_upper / single / cpu | pass | 35.169 | 34.602-35.256 |
| cu1 | dopri5 / structured_upper / single / cpu | pass | 41.087 | 36.024-42.648 |
| cu1 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 43.249 | 42.960-43.795 |
| cu1 | tsit5 / expanded_sparse / single / cpu | pass | 43.770 | 43.456-44.730 |
| cu1 | tsit5 / expanded_sparse / single / cpu | pass | 43.864 | 43.671-44.319 |
| cu1 | tsit5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 43.940 | 43.640-44.511 |
| cu1 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 44.184 | 44.004-49.682 |
| cu1 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 49.420 | 48.802-53.238 |
| cu1 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 49.475 | 49.343-51.182 |
| cu1 | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 49.479 | 49.182-60.092 |
| cu1 | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 49.661 | 49.541-50.013 |
| cu1 | dopri5 / expanded_sparse / single / cpu | pass | 49.665 | 49.501-50.987 |
| cu1 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 50.471 | 49.081-57.334 |
| cu1 | dopri5 / expanded_sparse / single / cpu | pass | 50.483 | 49.998-64.828 |
| cu1 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 53.157 | 50.298-58.583 |
| cu1 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 77.392 | 76.481-77.579 |
| cu1 | fixed_rk4 / expanded_sparse / single / cpu | pass | 100.524 | 98.500-104.697 |
| cu1 | scipy_rk45 / expanded_sparse / single / cpu | pass | 144.552 | 143.163-144.830 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 259.729 | 259.649-274.219 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 267.085 | 254.345-271.387 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 496.337 | 495.390-505.769 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 508.234 | 496.219-516.666 |
| cu1 | scipy_bdf / expanded_sparse / single / cpu | pass | 594.407 | 592.406-601.664 |
| cu1 | scipy_radau / expanded_sparse / single / cpu | pass | 690.983 | 677.798-699.789 |
| cu1 | fixed_rk2 / expanded_sparse / single / cpu | pass | 802.989 | 800.525-804.121 |
| cu1 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 1028.234 | 987.960-1036.540 |
| cu1 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 1034.967 | 1003.024-1041.248 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 1099.202 | 1098.723-1101.416 |
| cu1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 1115.368 | 1082.264-1136.816 |
| cu1 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 1927.789 | 1910.605-1997.846 |
| cu1 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 1960.220 | 1878.587-1996.242 |
| cu1 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 4245.069 | 4210.499-4247.040 |
| cu1 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 4307.372 | 4219.388-4316.312 |
| cu1 | python_rk45 / expanded_sparse / single / cpu | pass | 4667.300 | 4667.005-4667.880 |
| cu1 | tsit5 / reference / single / cpu | pass | 13257.167 | 12935.122-13265.467 |
| cu1 | dopri5 / reference / single / cpu | pass | 15143.345 | 14600.896-15270.730 |
| cu1 | dopri5 / reference / single / cpu | pass | 15228.823 | 15168.758-15571.622 |
| cu1_full | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 8774.789 | 8732.500-8796.731 |
| cu1_full | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 9867.086 | 9706.991-9892.747 |
| cu1_full | tsit5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 30577.706 | 30304.630-30928.923 |
| cu1_full | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 34779.640 | 34295.067-35292.814 |
| r0 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 0.394 | 0.389-0.519 |
| r0 | tsit5 / expanded_sparse / single / cpu | pass | 0.406 | 0.390-0.417 |
| r0 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 0.412 | 0.398-0.788 |
| r0 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 0.415 | 0.400-0.459 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 0.420 | 0.411-0.436 |
| r0 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 0.421 | 0.408-0.511 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 0.426 | 0.418-0.449 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 0.428 | 0.416-0.450 |
| r0 | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 0.437 | 0.402-0.499 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 0.454 | 0.437-0.548 |
| r0 | dopri5 / expanded_sparse / single / cpu | pass | 0.462 | 0.405-0.497 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 0.476 | 0.467-0.528 |
| r0 | tsit5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 0.476 | 0.472-0.545 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 0.482 | 0.426-0.530 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 0.485 | 0.457-0.509 |
| r0 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 0.495 | 0.473-0.544 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 0.496 | 0.419-0.504 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 0.501 | 0.438-0.527 |
| r0 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 0.506 | 0.493-0.568 |
| r0 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 0.507 | 0.470-0.533 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 0.511 | 0.439-0.524 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 0.523 | 0.453-0.637 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 0.527 | 0.527-0.529 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 0.529 | 0.502-0.598 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 0.539 | 0.507-0.566 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 0.542 | 0.479-0.586 |
| r0 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 0.543 | 0.469-0.562 |
| r0 | tsit5 / structured_upper / single / cpu | pass | 0.545 | 0.529-0.628 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 0.555 | 0.551-0.603 |
| r0 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 0.556 | 0.330-0.591 |
| r0 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 0.561 | 0.511-0.589 |
| r0 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 0.563 | 0.328-0.595 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 0.569 | 0.556-0.616 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 0.577 | 0.558-0.586 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 0.580 | 0.514-0.623 |
| r0 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 0.580 | 0.500-0.587 |
| r0 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 0.582 | 0.489-0.927 |
| r0 | tsit5 / expanded_sparse / single / cpu | pass | 0.587 | 0.556-0.634 |
| r0 | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 0.588 | 0.581-0.625 |
| r0 | dopri5 / structured_upper / single / cpu | pass | 0.591 | 0.567-0.643 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 0.596 | 0.523-0.896 |
| r0 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 0.596 | 0.548-0.600 |
| r0 | dopri5 / expanded_sparse / single / cpu | pass | 0.606 | 0.316-0.614 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 0.621 | 0.343-0.670 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 0.628 | 0.617-0.642 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 0.642 | 0.633-0.649 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 0.654 | 0.337-0.718 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 0.654 | 0.636-0.666 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 0.656 | 0.342-0.669 |
| r0 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 0.701 | 0.446-0.729 |
| r0 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 0.718 | 0.456-0.777 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 0.723 | 0.392-0.746 |
| r0 | tsit5 / structured / single / cpu | pass | 0.732 | 0.708-0.821 |
| r0 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 0.738 | 0.422-0.801 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 0.753 | 0.392-0.755 |
| r0 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 0.764 | 0.424-0.782 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 0.775 | 0.676-0.858 |
| r0 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 0.785 | 0.735-0.792 |
| r0 | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 0.820 | 0.533-0.874 |
| r0 | dopri5 / structured / single / cpu | pass | 0.872 | 0.865-0.899 |
| r0 | dopri5 / structured_upper / single / cpu | pass | 0.967 | 0.914-1.003 |
| r0 | dopri5 / structured / single / cpu | pass | 1.131 | 0.675-1.229 |
| r0 | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 2.554 | 2.541-2.582 |
| r0 | fixed_rk4 / expanded_sparse / single / cpu | pass | 2.797 | 1.447-2.840 |
| r0 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 3.328 | 3.137-3.677 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 3.604 | 3.385-3.710 |
| r0 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 4.085 | 2.194-4.247 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 4.381 | 4.172-5.188 |
| r0 | dense_eig / expanded_sparse / single / cpu | pass | 4.741 | 3.311-4.778 |
| r0 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 4.975 | 4.018-5.486 |
| r0 | dense_eig / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 5.237 | 4.766-5.302 |
| r0 | dense_eig / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 5.457 | 5.087-5.880 |
| r0 | scipy_rk45 / expanded_sparse / single / cpu | pass | 7.473 | 4.892-7.541 |
| r0 | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 8.709 | 8.510-11.313 |
| r0 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 10.175 | 9.930-10.475 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 10.535 | 10.450-11.608 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 10.929 | 10.417-18.497 |
| r0 | dense_eig / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 11.611 | 11.422-13.732 |
| r0 | dense_eig / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 12.013 | 11.565-12.426 |
| r0 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 12.025 | 10.197-13.559 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 12.330 | 11.153-13.042 |
| r0 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 12.881 | 12.458-12.919 |
| r0 | tsit5 / reference / single / cpu | pass | 14.837 | 14.731-15.021 |
| r0 | dopri5 / reference / single / cpu | pass | 16.612 | 16.545-16.671 |
| r0 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 17.721 | 17.528-25.652 |
| r0 | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 17.965 | 17.921-20.886 |
| r0 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 18.035 | 17.998-18.826 |
| r0 | fixed_rk2 / expanded_sparse / single / cpu | pass | 18.649 | 18.396-20.007 |
| r0 | dopri5 / reference / single / cpu | pass | 25.068 | 16.550-26.274 |
| r0 | scipy_bdf / expanded_sparse / single / cpu | pass | 28.876 | 28.299-29.082 |
| r0 | scipy_radau / expanded_sparse / single / cpu | pass | 46.376 | 46.307-46.488 |
| r0 | python_rk45 / expanded_sparse / single / cpu | pass | 161.768 | 137.889-165.962 |
| r0_full | dense_eig / expanded_sparse / propagator / cpu reduce=True / endpoint_populations | pass | 0.158 | 0.105-0.158 |
| r0_full | dense_eig / expanded_sparse / propagator / cpu reduce=False / endpoint_populations | pass | 0.209 | 0.207-0.226 |
| r0_full | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=8 / endpoint_populations | pass | 0.488 | 0.414-0.598 |
| r0_full | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 0.580 | 0.538-0.666 |
| r0_full | tsit5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=8 / endpoint_populations | pass | 0.665 | 0.507-0.840 |
| r0_full | tsit5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 0.696 | 0.522-0.717 |
| r0_full | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 0.881 | 0.865-0.910 |
| r0_full | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=8 / full_density_history | pass | 1.044 | 0.976-1.130 |
| r0_full | tsit5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 1.113 | 0.996-1.158 |
| r0_full | tsit5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=8 / full_density_history | pass | 1.229 | 1.098-1.539 |
| r0_full | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 1.309 | 1.220-1.373 |
| r0_full | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 2.263 | 2.138-2.616 |
| r0_full | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 2.498 | 2.474-3.348 |
| r0_full | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 3.526 | 3.207-3.751 |
| r0_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=8 / full_density_history | pass | 1.738 | 1.614-2.430 |
| r0_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=8 / full_density_history | pass | 1.832 | 1.599-2.114 |
| r0_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=8 / full_density_history | pass | 1.961 | 1.945-2.085 |
| r0_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=4 / full_density_history | pass | 2.078 | 1.807-2.607 |
| r0_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=4 / full_density_history | pass | 2.183 | 1.848-2.229 |
| r0_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=4 / full_density_history | pass | 2.360 | 1.919-2.448 |
| r0_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=4 / full_density_history | pass | 2.406 | 2.032-2.522 |
| r0_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=8 / full_density_history | pass | 2.454 | 1.941-2.493 |
| r0_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=1 / full_density_history | pass | 3.918 | 3.906-4.341 |
| r0_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=1 / full_density_history | pass | 4.001 | 3.999-4.321 |
| r0_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=1 / full_density_history | pass | 4.156 | 4.111-4.474 |
| r0_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=1 / full_density_history | pass | 4.265 | 4.254-4.268 |
| r0_grid | dense_eig / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=1 / full_density_history | pass | 11.061 | 10.913-11.368 |
| r0_grid | dense_eig / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=4 / full_density_history | pass | 4100.321 | 4031.447-4130.257 |
| r0_grid | dense_eig / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=8 / full_density_history | pass | 4125.572 | 4062.215-4250.832 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=8 / endpoint_populations | pass | 2.378 | 2.221-2.699 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=8 / endpoint_populations | pass | 2.491 | 2.391-2.518 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=4 / endpoint_populations | pass | 3.142 | 3.061-3.459 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=4 / endpoint_populations | pass | 3.172 | 3.012-3.391 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=8 / full_density_history | pass | 3.866 | 3.858-4.093 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=8 / full_density_history | pass | 4.095 | 3.494-4.123 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=4 / full_density_history | pass | 4.657 | 4.549-5.265 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=4 / full_density_history | pass | 4.877 | 4.579-4.878 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=1 / endpoint_populations | pass | 10.138 | 10.064-10.307 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=1 / endpoint_populations | pass | 10.613 | 10.164-10.825 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=1 / full_density_history | pass | 12.516 | 12.415-20.629 |
| r0_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=1 / full_density_history | pass | 12.518 | 12.253-12.772 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 20.432 | 19.889-21.483 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 21.143 | 20.721-21.274 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 21.188 | 21.118-21.600 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 21.363 | 21.237-21.474 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 21.488 | 21.141-21.553 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 22.000 | 20.941-25.050 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 23.833 | 22.669-25.654 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 23.904 | 22.657-24.116 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 23.929 | 23.811-24.056 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 24.145 | 23.836-28.289 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 24.177 | 23.657-24.913 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 24.445 | 23.265-24.546 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 24.571 | 23.782-24.959 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 24.673 | 22.165-35.378 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 24.860 | 24.795-26.448 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 25.118 | 24.015-35.096 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 25.339 | 24.527-25.371 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 26.001 | 24.214-37.912 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 30.927 | 30.663-31.216 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 31.062 | 31.042-32.431 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 31.499 | 30.925-32.458 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 31.865 | 31.839-32.241 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 32.535 | 32.468-33.719 |
| r2_eom | tsit5 / structured / single / cpu | pass | 33.732 | 33.039-34.371 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 34.016 | 33.313-34.157 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 34.381 | 33.282-35.801 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 34.626 | 34.584-38.163 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 34.866 | 34.312-35.111 |
| r2_eom | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 35.135 | 34.252-35.200 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 35.352 | 35.137-35.855 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 35.719 | 35.474-35.733 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 36.237 | 36.156-36.246 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 36.380 | 35.766-36.392 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 36.768 | 35.722-38.865 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 37.438 | 37.170-39.259 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 38.029 | 37.304-52.391 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 38.329 | 38.318-39.500 |
| r2_eom | dopri5 / structured / single / cpu | pass | 38.423 | 38.048-38.708 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 38.773 | 38.153-39.028 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 38.796 | 38.192-38.982 |
| r2_eom | dopri5 / structured / single / cpu | pass | 38.894 | 38.305-39.871 |
| r2_eom | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 39.149 | 39.054-39.419 |
| r2_eom | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 39.342 | 39.081-43.351 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 39.724 | 37.988-40.202 |
| r2_eom | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 47.160 | 35.426-51.198 |
| r2_eom | tsit5 / structured_upper / single / cpu | pass | 51.148 | 51.107-54.497 |
| r2_eom | dopri5 / structured_upper / single / cpu | pass | 58.166 | 57.784-61.428 |
| r2_eom | dopri5 / structured_upper / single / cpu | pass | 63.216 | 58.088-82.200 |
| r2_eom | tsit5 / expanded_sparse / single / cpu | pass | 85.285 | 85.105-86.618 |
| r2_eom | tsit5 / expanded_sparse / single / cpu | pass | 85.336 | 84.612-85.606 |
| r2_eom | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 85.526 | 85.497-88.340 |
| r2_eom | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 85.748 | 84.281-86.346 |
| r2_eom | tsit5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 85.755 | 85.362-85.806 |
| r2_eom | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 97.593 | 96.866-128.139 |
| r2_eom | dopri5 / expanded_sparse / single / cpu | pass | 97.672 | 97.385-101.116 |
| r2_eom | dopri5 / expanded_sparse / single / cpu | pass | 97.684 | 96.359-102.129 |
| r2_eom | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 99.017 | 96.900-99.656 |
| r2_eom | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 99.433 | 96.851-100.475 |
| r2_eom | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 100.199 | 96.830-100.502 |
| r2_eom | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 111.209 | 96.719-116.383 |
| r2_eom | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 115.369 | 99.230-133.115 |
| r2_eom | scipy_rk45 / expanded_sparse / single / cpu | pass | 121.868 | 119.715-122.489 |
| r2_eom | fixed_dopri5 / expanded_sparse / single / cpu | pass | 139.728 | 136.943-140.456 |
| r2_eom | fixed_rk4 / expanded_sparse / single / cpu | pass | 359.333 | 354.465-363.909 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 469.074 | 451.940-472.794 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 590.786 | 573.300-608.592 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 858.992 | 850.086-884.384 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 984.938 | 982.229-1012.639 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 1881.800 | 1842.439-1889.656 |
| r2_eom | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 2009.773 | 1986.775-2255.759 |
| r2_eom | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 2517.722 | 2466.313-2585.340 |
| r2_eom | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 2712.131 | 2571.540-2761.278 |
| r2_eom | fixed_rk2 / expanded_sparse / single / cpu | pass | 2907.792 | 2863.669-2911.178 |
| r2_eom | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 4686.766 | 4638.176-4691.167 |
| r2_eom | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 4884.586 | 4807.078-4897.178 |
| r2_eom | scipy_radau / expanded_sparse / single / cpu | pass | 5275.349 | 5262.527-5277.488 |
| r2_eom | python_rk45 / expanded_sparse / single / cpu | pass | 5683.169 | 5598.139-6005.373 |
| r2_eom | scipy_bdf / expanded_sparse / single / cpu | pass | 6456.165 | 6452.114-6494.433 |
| r2_eom | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 9928.295 | 9787.302-10395.325 |
| r2_eom | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 9995.966 | 9735.223-10224.818 |
| r2_eom | dopri5 / reference / single / cpu | pass | 68225.070 | 65851.254-68379.521 |
| r2_eom_full | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 2252.806 | 2184.988-2273.429 |
| r2_eom_full | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 2694.367 | 2477.671-2872.636 |
| r2_eom_full | tsit5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 9578.821 | 9573.095-9830.119 |
| r2_eom_full | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 11474.179 | 11412.971-11623.612 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 19.219 | 19.151-19.270 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 19.456 | 19.186-19.630 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 19.477 | 18.939-19.752 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 19.828 | 19.823-19.941 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 19.890 | 19.540-20.175 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 20.463 | 19.671-21.173 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 20.975 | 20.854-21.139 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 21.205 | 20.836-21.677 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 21.529 | 21.366-36.695 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 21.693 | 21.183-21.837 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 21.698 | 21.300-21.823 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 21.868 | 20.758-22.478 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 22.040 | 21.496-23.435 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 22.048 | 21.403-34.406 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 22.519 | 22.292-22.593 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 23.426 | 22.102-24.069 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 23.490 | 21.768-29.138 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 23.501 | 22.847-23.772 |
| r2_static | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 28.122 | 28.068-28.491 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 28.305 | 28.079-28.335 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 28.627 | 28.613-28.634 |
| r2_static | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 28.945 | 28.855-29.002 |
| r2_static | tsit5 / structured / single / cpu | pass | 29.825 | 29.772-30.026 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 29.891 | 29.763-30.065 |
| r2_static | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 30.344 | 30.126-31.148 |
| r2_static | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 30.849 | 30.730-31.359 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 30.932 | 30.804-30.959 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 30.944 | 30.809-30.957 |
| r2_static | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 31.315 | 31.243-31.865 |
| r2_static | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 31.523 | 31.471-32.167 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 32.400 | 32.123-32.517 |
| r2_static | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 32.492 | 31.710-34.290 |
| r2_static | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 32.546 | 32.371-32.854 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 32.702 | 30.929-33.877 |
| r2_static | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 33.356 | 32.619-33.394 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 33.424 | 32.003-36.061 |
| r2_static | dopri5 / structured / single / cpu | pass | 33.478 | 33.187-34.024 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 33.503 | 33.425-34.341 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 33.516 | 33.346-34.090 |
| r2_static | dopri5 / structured / single / cpu | pass | 33.832 | 33.282-42.943 |
| r2_static | tsit5 / expanded_sparse / single / cpu | pass | 33.873 | 33.800-34.630 |
| r2_static | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 33.895 | 33.828-33.960 |
| r2_static | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 34.050 | 34.017-34.430 |
| r2_static | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 34.156 | 33.909-34.243 |
| r2_static | tsit5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 34.267 | 34.115-34.299 |
| r2_static | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 34.270 | 33.934-34.645 |
| r2_static | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 34.316 | 34.099-35.438 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 34.649 | 34.382-35.325 |
| r2_static | tsit5 / expanded_sparse / single / cpu | pass | 34.778 | 33.988-34.961 |
| r2_static | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 35.176 | 34.795-45.612 |
| r2_static | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 35.550 | 35.084-35.859 |
| r2_static | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 38.229 | 38.196-41.847 |
| r2_static | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 38.309 | 38.227-39.278 |
| r2_static | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 38.440 | 37.992-39.494 |
| r2_static | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 38.498 | 38.245-39.697 |
| r2_static | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 38.786 | 38.719-39.889 |
| r2_static | dopri5 / expanded_sparse / single / cpu | pass | 38.799 | 38.718-39.107 |
| r2_static | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 39.001 | 35.146-46.537 |
| r2_static | dopri5 / expanded_sparse / single / cpu | pass | 39.507 | 38.457-46.584 |
| r2_static | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 40.756 | 38.364-50.237 |
| r2_static | tsit5 / structured_upper / single / cpu | pass | 46.400 | 46.391-46.490 |
| r2_static | dopri5 / structured_upper / single / cpu | pass | 52.726 | 52.580-53.176 |
| r2_static | dopri5 / structured_upper / single / cpu | pass | 52.788 | 52.374-103.962 |
| r2_static | fixed_dopri5 / expanded_sparse / single / cpu | pass | 56.646 | 55.841-59.273 |
| r2_static | scipy_rk45 / expanded_sparse / single / cpu | pass | 74.029 | 73.390-87.985 |
| r2_static | fixed_rk4 / expanded_sparse / single / cpu | pass | 76.568 | 73.234-77.377 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 436.047 | 391.764-440.765 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 575.730 | 512.526-575.743 |
| r2_static | dense_eig / expanded_sparse / single / cpu | pass | 702.749 | 690.932-725.226 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 805.572 | 760.436-809.448 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 924.587 | 922.394-951.753 |
| r2_static | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 934.137 | 893.914-938.767 |
| r2_static | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 1026.808 | 995.891-1099.095 |
| r2_static | fixed_rk2 / expanded_sparse / single / cpu | pass | 1165.785 | 1127.710-1291.746 |
| r2_static | dense_eig / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 1272.228 | 1261.576-1276.492 |
| r2_static | dense_eig / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 1486.191 | 1450.870-1492.263 |
| r2_static | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 1599.825 | 1583.139-1647.630 |
| r2_static | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 1756.777 | 1747.381-1810.859 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 1765.975 | 1708.852-1777.051 |
| r2_static | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 1869.757 | 1830.421-2215.782 |
| r2_static | dense_eig / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 2285.490 | 2280.794-2291.044 |
| r2_static | dense_eig / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 2575.180 | 2570.688-2594.632 |
| r2_static | scipy_radau / expanded_sparse / single / cpu | pass | 3479.021 | 3449.706-4256.816 |
| r2_static | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 3674.692 | 3656.802-3901.919 |
| r2_static | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 3867.101 | 3806.642-3939.112 |
| r2_static | python_rk45 / expanded_sparse / single / cpu | pass | 5254.147 | 5241.195-5364.089 |
| r2_static | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 5412.268 | 5331.791-5702.287 |
| r2_static | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 5913.215 | 5880.750-5918.364 |
| r2_static | scipy_bdf / expanded_sparse / single / cpu | pass | 6176.954 | 6153.907-6671.392 |
| r2_static | tsit5 / reference / single / cpu | pass | 50564.479 | 50564.148-50893.653 |
| r2_static | dopri5 / reference / single / cpu | pass | 57542.547 | 57498.197-57568.671 |
| r2_static | dopri5 / reference / single / cpu | pass | 64851.071 | 61629.018-65111.355 |
| r2_static_full | dense_eig / expanded_sparse / propagator / cpu reduce=True / endpoint_populations | pass | 4.650 | 4.550-7.580 |
| r2_static_full | dense_eig / expanded_sparse / propagator / cpu reduce=False / endpoint_populations | pass | 5.777 | 5.687-6.084 |
| r2_static_full | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 74.293 | 70.269-75.460 |
| r2_static_full | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 86.724 | 80.088-86.805 |
| r2_static_full | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 659.719 | 659.534-673.575 |
| r2_static_full | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 748.288 | 724.214-762.066 |
| r2_static_full | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 1092.889 | 1044.786-1754.366 |
| r2_static_full | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 1123.366 | 978.346-1651.437 |
| r2_static_full | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 1362.774 | 1052.014-1701.017 |
| r2_static_full | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} threads=8 / endpoint_populations | pass | 1587.719 | 983.518-1691.514 |
| r2_static_full | tsit5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 1843.940 | 1806.876-3109.088 |
| r2_static_full | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 2062.721 | 1919.710-3229.637 |
| r2_static_full | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 2802.614 | 1944.892-3272.731 |
| r2_static_full | tsit5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 2839.180 | 1785.527-3041.860 |
| r2_static_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=8 / full_density_history | pass | 125.791 | 96.609-126.714 |
| r2_static_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=8 / full_density_history | pass | 126.277 | 116.161-132.890 |
| r2_static_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=8 / full_density_history | pass | 133.708 | 109.768-137.299 |
| r2_static_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=8 / full_density_history | pass | 138.791 | 132.896-148.449 |
| r2_static_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=4 / full_density_history | pass | 170.921 | 168.154-177.092 |
| r2_static_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=4 / full_density_history | pass | 180.088 | 175.452-282.631 |
| r2_static_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=4 / full_density_history | pass | 191.954 | 188.371-204.266 |
| r2_static_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=4 / full_density_history | pass | 200.610 | 194.762-228.367 |
| r2_static_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=1 / full_density_history | pass | 632.721 | 631.459-639.799 |
| r2_static_grid | tsit5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=1 / full_density_history | pass | 633.060 | 631.124-800.362 |
| r2_static_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": false} threads=1 / full_density_history | pass | 707.734 | 706.527-709.335 |
| r2_static_grid | dopri5 / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=1 / full_density_history | pass | 710.955 | 710.353-711.065 |
| r2_static_grid | dense_eig / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=8 / full_density_history | pass | 6435.065 | 6418.544-6582.480 |
| r2_static_grid | dense_eig / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=4 / full_density_history | pass | 6531.462 | 6398.796-7101.817 |
| r2_static_grid | dense_eig / expanded_sparse / grid / cpu {"use_split_input_rhs": true} threads=1 / full_density_history | pass | 7561.048 | 7511.377-7667.814 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=8 / endpoint_populations | pass | 606.365 | 586.536-612.548 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=8 / endpoint_populations | pass | 646.964 | 594.830-651.419 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=8 / full_density_history | pass | 652.069 | 628.069-655.443 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=8 / full_density_history | pass | 654.535 | 642.238-662.646 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=4 / endpoint_populations | pass | 975.879 | 959.010-983.495 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=4 / full_density_history | pass | 1019.224 | 978.567-1054.421 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=4 / endpoint_populations | pass | 1023.851 | 999.519-1077.231 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=4 / full_density_history | pass | 1070.007 | 1035.396-1070.190 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=1 / endpoint_populations | pass | 3585.583 | 3572.708-3604.502 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=1 / endpoint_populations | pass | 3613.034 | 3566.838-3632.884 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": true} threads=1 / full_density_history | pass | 3655.079 | 3605.200-3655.659 |
| r2_static_split_batch | dopri5 / expanded_sparse / batch / cpu {"use_split_input_rhs": false} threads=1 / full_density_history | pass | 3684.891 | 3618.384-3738.701 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 263.246 | 260.668-264.523 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 269.623 | 258.874-394.539 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 272.423 | 265.800-273.250 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 278.505 | 277.751-283.020 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 280.724 | 277.688-378.223 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 284.960 | 256.388-285.427 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 286.799 | 279.643-287.050 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 288.599 | 287.424-291.308 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 292.216 | 288.448-454.466 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 299.960 | 288.645-303.671 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 301.253 | 289.992-305.491 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 301.305 | 253.313-306.333 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 308.448 | 293.975-324.603 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 315.072 | 308.658-323.509 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 324.629 | 286.301-377.858 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 343.098 | 306.384-367.209 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 376.348 | 302.721-419.037 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 380.095 | 299.134-410.909 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 388.540 | 383.147-401.937 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 413.785 | 396.199-509.945 |
| rc | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 415.801 | 411.654-515.074 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 435.315 | 432.140-450.076 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 436.677 | 431.280-572.802 |
| rc | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 444.101 | 437.148-545.428 |
| rc | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 444.231 | 395.632-533.067 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 444.434 | 395.041-523.022 |
| rc | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 451.972 | 444.161-471.919 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 452.916 | 452.349-578.873 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 453.292 | 447.451-464.123 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 454.313 | 434.145-524.541 |
| rc | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 476.173 | 463.440-480.281 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 479.879 | 472.338-482.025 |
| rc | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 483.993 | 476.892-487.840 |
| rc | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 484.997 | 477.961-494.768 |
| rc | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 487.796 | 484.774-598.461 |
| rc | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 490.328 | 448.928-493.960 |
| rc | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 493.722 | 430.423-541.133 |
| rc | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 496.197 | 491.742-506.719 |
| rc | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 497.513 | 487.218-498.470 |
| rc | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 501.493 | 500.139-649.827 |
| rc | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 510.379 | 507.794-519.855 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 550.247 | 549.116-569.021 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 580.301 | 579.897-604.833 |
| rc | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 589.960 | 534.279-623.882 |
| rc | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 602.514 | 455.342-633.238 |
| rc | dopri5 / structured / single / cpu | pass | 624.939 | 612.270-628.703 |
| rc | tsit5 / structured / single / cpu | pass | 667.355 | 547.221-695.036 |
| rc | dopri5 / structured / single / cpu | pass | 732.175 | 696.871-736.377 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 751.176 | 537.624-814.133 |
| rc | dopri5 / structured_upper / single / cpu | pass | 888.279 | 872.565-933.454 |
| rc | dopri5 / structured_upper / single / cpu | pass | 904.350 | 884.830-1055.891 |
| rc | tsit5 / structured_upper / single / cpu | pass | 1131.208 | 808.178-1176.978 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 1657.399 | 1656.095-2083.570 |
| rc | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 1698.917 | 1671.632-1717.412 |
| rc | tsit5 / expanded_sparse / single / cpu | pass | 1894.272 | 1884.319-1902.186 |
| rc | tsit5 / expanded_sparse / single / cpu | pass | 1927.277 | 1887.522-2527.217 |
| rc | tsit5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 2007.164 | 1922.475-2329.468 |
| rc | dopri5 / expanded_sparse / single / cpu | pass | 2167.568 | 2133.686-2174.112 |
| rc | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 2172.961 | 2151.198-2231.862 |
| rc | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 2186.393 | 2147.364-2199.132 |
| rc | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 2198.200 | 2195.808-2666.947 |
| rc | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 2207.546 | 2193.386-2661.826 |
| rc | dopri5 / expanded_sparse / single / cpu | pass | 2306.701 | 2188.966-2331.223 |
| rc | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 2365.674 | 2328.778-2433.033 |
| rc | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 2495.283 | 1938.095-2575.477 |
| rc | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 2546.778 | 2060.858-2573.713 |
| rc | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 2784.524 | 2707.143-3909.768 |
| rc | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 2825.757 | 2795.010-2977.357 |
| rc | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 3985.772 | 2716.958-4067.391 |
| rc | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 4554.654 | 4309.811-6491.545 |
| rc | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 5747.197 | 4390.999-5996.405 |
| rc | fixed_dopri5 / expanded_sparse / single / cpu | pass | 6030.066 | 6018.652-6135.849 |
| rc | fixed_rk4 / expanded_sparse / single / cpu | pass | 8063.931 | 7989.069-8364.840 |
| rc | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 14717.098 | 14391.971-17174.626 |
| rc | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 14910.275 | 14301.460-16437.059 |
| rc_full | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 37991.478 | 37053.106-38622.622 |
| rc_full | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 39118.606 | 38477.675-39160.242 |
| rc_gaussian_full | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 23539.669 | 23314.817-32512.995 |
| rc_gaussian_full | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 24522.077 | 24193.091-25224.557 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 9.143 | 9.130-15.777 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 9.208 | 9.171-14.445 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 9.235 | 9.181-15.032 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 9.393 | 9.244-16.047 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 9.910 | 9.802-12.051 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 10.014 | 9.929-16.173 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 10.355 | 10.169-10.639 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 10.437 | 10.278-10.584 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 10.845 | 10.171-17.264 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 10.993 | 10.093-17.187 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 11.752 | 11.677-15.200 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 11.759 | 11.622-19.151 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 11.826 | 11.791-17.384 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 12.244 | 12.153-17.419 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 12.384 | 11.944-12.503 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 12.535 | 12.424-20.383 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 12.855 | 12.716-13.530 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 12.935 | 12.524-20.931 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 13.108 | 9.088-15.529 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 13.118 | 12.354-18.418 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 13.266 | 13.257-17.862 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 13.284 | 13.176-20.928 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 13.374 | 9.665-15.963 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 13.520 | 13.056-18.522 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 13.692 | 13.580-15.210 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 14.384 | 11.919-18.280 |
| state_cleanup_1 | dopri5 / structured / single / cpu | pass | 14.543 | 14.454-19.434 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 14.633 | 10.527-17.282 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 14.722 | 9.396-15.465 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 14.841 | 12.746-15.178 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 14.943 | 9.954-17.458 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 15.774 | 10.272-17.811 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 15.904 | 10.034-16.532 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 16.084 | 10.333-16.765 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 16.230 | 12.343-17.589 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 17.032 | 13.570-18.785 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 17.495 | 11.288-18.017 |
| state_cleanup_1 | tsit5 / structured / single / cpu | pass | 18.339 | 14.029-18.901 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 18.670 | 12.811-20.199 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 18.763 | 12.199-18.766 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 19.274 | 13.771-19.864 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 19.771 | 13.270-20.084 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 19.992 | 13.071-21.661 |
| state_cleanup_1 | dopri5 / structured_upper / single / cpu | pass | 20.357 | 20.285-35.428 |
| state_cleanup_1 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 20.382 | 13.072-21.472 |
| state_cleanup_1 | dopri5 / structured / single / cpu | pass | 20.717 | 14.682-21.209 |
| state_cleanup_1 | tsit5 / structured_upper / single / cpu | pass | 31.308 | 18.534-32.126 |
| state_cleanup_1 | tsit5 / expanded_sparse / single / cpu | pass | 39.969 | 39.765-44.168 |
| state_cleanup_1 | dopri5 / structured_upper / single / cpu | pass | 40.033 | 20.697-41.015 |
| state_cleanup_1 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 40.376 | 40.090-68.596 |
| state_cleanup_1 | tsit5 / expanded_sparse / single / cpu | pass | 40.390 | 40.148-45.584 |
| state_cleanup_1 | tsit5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 40.552 | 40.512-71.630 |
| state_cleanup_1 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 45.277 | 45.233-75.840 |
| state_cleanup_1 | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 45.913 | 44.340-64.870 |
| state_cleanup_1 | dopri5 / expanded_sparse / single / cpu {"shared_coefficient_dag": false} | pass | 46.430 | 44.314-77.091 |
| state_cleanup_1 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 47.116 | 44.555-60.920 |
| state_cleanup_1 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 48.521 | 46.009-71.218 |
| state_cleanup_1 | dopri5 / expanded_sparse / single / cpu | pass | 50.431 | 46.294-56.473 |
| state_cleanup_1 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 66.598 | 39.911-71.733 |
| state_cleanup_1 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 74.315 | 45.968-79.938 |
| state_cleanup_1 | dopri5 / expanded_sparse / single / cpu | pass | 74.721 | 48.424-74.729 |
| state_cleanup_1 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 76.739 | 76.672-108.796 |
| state_cleanup_1 | scipy_rk45 / expanded_sparse / single / cpu | pass | 96.972 | 95.578-99.442 |
| state_cleanup_1 | fixed_rk4 / expanded_sparse / single / cpu | pass | 124.328 | 116.943-126.886 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 250.156 | 249.819-261.083 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 271.899 | 247.662-272.295 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 483.343 | 479.123-501.812 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 490.711 | 488.165-498.449 |
| state_cleanup_1 | scipy_bdf / expanded_sparse / single / cpu | pass | 768.407 | 717.932-888.521 |
| state_cleanup_1 | fixed_rk2 / expanded_sparse / single / cpu | pass | 818.617 | 809.617-971.372 |
| state_cleanup_1 | scipy_radau / expanded_sparse / single / cpu | pass | 845.312 | 658.798-890.535 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 1060.883 | 1052.434-1076.211 |
| state_cleanup_1 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 1064.995 | 1055.559-1066.647 |
| state_cleanup_1 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 1571.371 | 1561.996-1612.812 |
| state_cleanup_1 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 1597.364 | 1547.208-1615.532 |
| state_cleanup_1 | python_rk45 / expanded_sparse / single / cpu | pass | 2257.516 | 2250.782-3193.763 |
| state_cleanup_1 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 2930.455 | 2923.520-2938.700 |
| state_cleanup_1 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 2943.096 | 2915.287-3001.241 |
| state_cleanup_1 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 6125.850 | 6039.601-6174.628 |
| state_cleanup_1 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 6207.072 | 6059.323-6341.093 |
| state_cleanup_1 | tsit5 / reference / single / cpu | pass | 8326.110 | 8243.724-11350.043 |
| state_cleanup_1 | dopri5 / reference / single / cpu | pass | 10676.600 | 9719.237-10854.556 |
| state_cleanup_1 | dopri5 / reference / single / cpu | pass | 11743.359 | 9085.995-12129.609 |
| state_cleanup_1_full | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 16078.051 | 15875.416-16148.288 |
| state_cleanup_1_full | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} threads=8 / full_density_history | pass | 17849.661 | 17579.485-24475.364 |
| state_cleanup_1_full | tsit5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 86950.701 | 81606.194-91848.897 |
| state_cleanup_1_full | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 93178.779 | 92109.021-115619.774 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 0.370 | 0.364-0.423 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 0.375 | 0.332-0.433 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / single / cpu | pass | 17.951 | 17.922-18.636 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 20.015 | 19.535-20.107 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 20.167 | 19.564-20.634 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 20.507 | 19.552-22.734 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 21.226 | 20.477-21.863 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 21.457 | 20.950-21.718 |
| synthetic_dense_all_to_all_n16 | dense_eig / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 22.378 | 21.942-24.803 |
| synthetic_dense_all_to_all_n16 | tsit5 / structured / single / cpu | pass | 25.254 | 24.865-25.357 |
| synthetic_dense_all_to_all_n16 | dopri5 / structured / single / cpu | pass | 27.862 | 27.794-27.944 |
| synthetic_dense_all_to_all_n16 | dopri5 / structured / single / cpu | pass | 28.613 | 28.397-29.381 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 35.148 | 34.943-35.597 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 35.184 | 34.061-35.281 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 35.304 | 35.012-37.801 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 35.551 | 35.250-36.048 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 36.550 | 36.542-38.369 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 37.451 | 37.112-38.520 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 38.784 | 38.617-39.383 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 39.064 | 38.707-39.408 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 39.110 | 38.675-40.726 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 39.493 | 38.593-42.266 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 39.778 | 38.806-40.181 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 39.928 | 39.476-42.472 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 40.061 | 39.918-40.108 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 40.245 | 39.415-40.517 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 43.301 | 42.142-43.872 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 43.369 | 42.970-44.099 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 43.371 | 41.323-45.028 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 43.501 | 43.394-43.876 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 43.753 | 43.650-44.088 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 43.878 | 43.350-44.384 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 44.124 | 44.028-44.840 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 45.065 | 45.040-50.342 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 45.114 | 44.705-45.230 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 45.191 | 44.245-45.426 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 46.367 | 45.835-46.534 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 47.602 | 47.035-47.641 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 48.212 | 43.942-52.438 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 48.448 | 47.719-53.918 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 48.726 | 48.679-61.907 |
| synthetic_dense_all_to_all_n16 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 48.773 | 48.761-48.821 |
| synthetic_dense_all_to_all_n16 | tsit5 / expanded_sparse / single / cpu | pass | 48.831 | 48.638-49.401 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 49.109 | 48.741-50.703 |
| synthetic_dense_all_to_all_n16 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 49.119 | 48.794-51.435 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 49.354 | 48.985-49.456 |
| synthetic_dense_all_to_all_n16 | tsit5 / expanded_sparse / single / cpu | pass | 49.420 | 49.285-49.432 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 49.749 | 49.672-49.914 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 49.885 | 49.260-53.962 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 50.242 | 49.344-50.743 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 50.662 | 50.079-51.109 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 50.699 | 50.508-50.976 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 50.746 | 50.570-50.862 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 51.108 | 50.780-53.450 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 51.318 | 51.153-51.793 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 51.784 | 51.555-52.754 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 53.701 | 50.787-54.455 |
| synthetic_dense_all_to_all_n16 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 54.617 | 51.910-76.409 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 55.085 | 55.051-55.439 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 55.439 | 55.147-56.054 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / single / cpu | pass | 55.449 | 55.140-55.517 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 56.171 | 55.817-56.400 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 56.580 | 56.290-62.321 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / single / cpu | pass | 56.856 | 55.405-57.558 |
| synthetic_dense_all_to_all_n16 | tsit5 / structured_upper / single / cpu | pass | 71.218 | 71.178-72.132 |
| synthetic_dense_all_to_all_n16 | dopri5 / structured_upper / single / cpu | pass | 80.950 | 80.622-81.014 |
| synthetic_dense_all_to_all_n16 | dopri5 / structured_upper / single / cpu | pass | 86.240 | 81.005-107.647 |
| synthetic_dense_all_to_all_n16 | scipy_rk45 / expanded_sparse / single / cpu | pass | 144.905 | 136.386-169.802 |
| synthetic_dense_all_to_all_n16 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 162.568 | 160.925-162.764 |
| synthetic_dense_all_to_all_n16 | fixed_rk4 / expanded_sparse / single / cpu | pass | 219.194 | 212.475-273.041 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 478.148 | 470.613-492.195 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 480.418 | 470.207-485.977 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 693.689 | 681.259-718.699 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 712.654 | 683.958-715.362 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 896.611 | 887.985-899.590 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 899.587 | 894.218-910.672 |
| synthetic_dense_all_to_all_n16 | scipy_bdf / expanded_sparse / single / cpu | pass | 1282.612 | 1277.857-1646.698 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 1310.006 | 1302.089-1322.477 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 1310.997 | 1304.971-1319.290 |
| synthetic_dense_all_to_all_n16 | tsit5 / reference / single / cpu | pass | 1499.314 | 1493.114-1529.875 |
| synthetic_dense_all_to_all_n16 | dopri5 / reference / single / cpu | pass | 1717.352 | 1708.726-1720.335 |
| synthetic_dense_all_to_all_n16 | dopri5 / reference / single / cpu | pass | 1761.343 | 1745.735-1784.364 |
| synthetic_dense_all_to_all_n16 | scipy_radau / expanded_sparse / single / cpu | pass | 1859.900 | 1597.960-1931.145 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 2111.973 | 1994.195-2159.225 |
| synthetic_dense_all_to_all_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 2329.760 | 2060.036-2656.624 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 3198.512 | 3196.082-3199.260 |
| synthetic_dense_all_to_all_n16 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 3392.312 | 3242.221-3460.075 |
| synthetic_dense_all_to_all_n16 | python_rk45 / expanded_sparse / single / cpu | pass | 4941.042 | 4908.689-5952.840 |
| synthetic_dense_all_to_all_n16 | fixed_rk2 / expanded_sparse / single / cpu | pass | 7676.926 | 6904.960-7815.236 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 1.781 | 1.272-2.013 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 1.819 | 1.768-1.947 |
| synthetic_dense_all_to_all_n32 | dopri5 / structured / single / cpu | pass | 207.783 | 206.512-216.580 |
| synthetic_dense_all_to_all_n32 | tsit5 / structured / single / cpu | pass | 238.372 | 233.369-272.393 |
| synthetic_dense_all_to_all_n32 | dopri5 / structured / single / cpu | pass | 301.553 | 291.945-306.278 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 383.380 | 371.525-383.527 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 388.666 | 353.575-392.227 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 390.166 | 366.643-412.756 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 395.551 | 369.676-428.226 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 448.274 | 384.839-463.348 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 451.109 | 385.547-621.354 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 482.590 | 404.985-520.266 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 517.867 | 483.806-521.788 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 542.443 | 542.435-548.224 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 546.550 | 542.458-549.936 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 548.170 | 547.089-550.273 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 549.011 | 544.606-555.123 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 550.033 | 453.788-573.131 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 550.156 | 544.841-552.093 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 552.339 | 551.468-556.230 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 560.546 | 503.492-580.277 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 562.308 | 561.679-576.821 |
| synthetic_dense_all_to_all_n32 | dense_eig / expanded_sparse / single / cpu | pass | 563.900 | 552.215-594.092 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 565.780 | 537.680-573.395 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 569.697 | 562.687-576.276 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 575.644 | 555.612-586.358 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 578.578 | 564.539-638.391 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 578.931 | 555.592-589.909 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 591.642 | 561.218-600.968 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 598.359 | 558.989-650.700 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 608.250 | 544.549-660.441 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 613.533 | 606.813-637.894 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 614.525 | 612.561-617.155 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 618.435 | 588.984-641.416 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 623.403 | 621.406-636.892 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 629.414 | 622.394-744.689 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 646.281 | 595.724-660.492 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 650.008 | 617.208-669.425 |
| synthetic_dense_all_to_all_n32 | tsit5 / expanded_sparse / single / cpu | pass | 689.400 | 685.233-700.467 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 702.677 | 618.433-862.921 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 727.892 | 708.280-830.113 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / single / cpu | pass | 772.672 | 763.267-774.122 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 774.158 | 687.421-808.054 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 779.069 | 774.908-899.198 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 780.990 | 771.752-809.469 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 782.068 | 752.824-786.052 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 799.208 | 758.183-816.220 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 816.969 | 682.261-927.029 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 830.685 | 812.866-886.165 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 851.670 | 823.928-891.368 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 857.531 | 815.402-893.672 |
| synthetic_dense_all_to_all_n32 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 894.818 | 859.912-959.866 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 906.497 | 854.843-914.000 |
| synthetic_dense_all_to_all_n32 | tsit5 / expanded_sparse / single / cpu | pass | 910.669 | 686.723-952.270 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 912.192 | 861.880-950.537 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 929.855 | 859.727-937.569 |
| synthetic_dense_all_to_all_n32 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 944.528 | 909.702-959.343 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 955.197 | 950.309-957.357 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 966.785 | 904.682-986.407 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 978.924 | 925.255-1006.423 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 990.664 | 895.494-1019.432 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 994.580 | 920.977-996.587 |
| synthetic_dense_all_to_all_n32 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 1010.265 | 921.635-1011.612 |
| synthetic_dense_all_to_all_n32 | scipy_rk45 / expanded_sparse / single / cpu | pass | 1021.843 | 1003.383-1351.325 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / single / cpu | pass | 1067.872 | 1025.842-1085.677 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 1088.569 | 1027.104-1096.726 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 1090.059 | 1031.238-1098.357 |
| synthetic_dense_all_to_all_n32 | dopri5 / structured_upper / single / cpu | pass | 1112.107 | 1099.942-1167.825 |
| synthetic_dense_all_to_all_n32 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 1310.258 | 1305.241-1315.825 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 1454.401 | 1446.211-1461.977 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 1472.717 | 1427.460-1485.373 |
| synthetic_dense_all_to_all_n32 | tsit5 / structured_upper / single / cpu | pass | 1769.152 | 1697.132-1795.297 |
| synthetic_dense_all_to_all_n32 | dopri5 / structured_upper / single / cpu | pass | 2070.106 | 2031.494-2169.384 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 2184.530 | 2169.005-2663.994 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 2190.386 | 2160.858-2354.245 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 3369.963 | 3354.894-3628.346 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 3380.799 | 3318.386-3390.833 |
| synthetic_dense_all_to_all_n32 | fixed_rk4 / expanded_sparse / single / cpu | pass | 3465.981 | 3464.018-3589.611 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 4530.201 | 4447.074-4691.053 |
| synthetic_dense_all_to_all_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 4586.639 | 4456.386-4598.951 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 10656.429 | 10631.055-10670.778 |
| synthetic_dense_all_to_all_n32 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 10669.183 | 10649.976-10677.219 |
| synthetic_dense_all_to_all_n32 | scipy_radau / expanded_sparse / single / cpu | pass | 18196.541 | 17933.971-20352.202 |
| synthetic_dense_all_to_all_n32 | scipy_bdf / expanded_sparse / single / cpu | pass | 55146.067 | 54918.105-56532.520 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 0.246 | 0.221-0.249 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 0.257 | 0.225-0.269 |
| synthetic_dense_all_to_all_n8 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 3.918 | 3.879-3.926 |
| synthetic_dense_all_to_all_n8 | tsit5 / expanded_sparse / single / cpu | pass | 3.963 | 3.916-4.059 |
| synthetic_dense_all_to_all_n8 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 3.973 | 3.928-3.992 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / single / cpu | pass | 4.011 | 3.715-5.371 |
| synthetic_dense_all_to_all_n8 | tsit5 / expanded_sparse / single / cpu | pass | 4.060 | 3.926-4.081 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 4.187 | 4.173-4.527 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 4.204 | 3.947-4.710 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 4.225 | 4.017-4.245 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 4.252 | 4.223-4.256 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 4.257 | 4.235-4.646 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 4.282 | 4.137-4.375 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 4.326 | 4.280-4.470 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 4.339 | 4.281-4.952 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 4.362 | 4.358-4.409 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 4.381 | 4.363-4.479 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 4.387 | 4.290-5.658 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 4.401 | 4.390-4.528 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 4.412 | 4.385-4.470 |
| synthetic_dense_all_to_all_n8 | tsit5 / structured / single / cpu | pass | 4.412 | 4.412-4.492 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / single / cpu | pass | 4.436 | 4.417-4.632 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 4.470 | 4.093-4.597 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 4.477 | 4.461-4.537 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 4.491 | 4.242-5.452 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 4.502 | 4.492-4.537 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 4.514 | 4.428-6.067 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 4.517 | 4.487-4.623 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 4.576 | 4.553-4.859 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 4.589 | 4.579-5.087 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 4.635 | 4.540-4.641 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 4.684 | 4.649-4.743 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 4.702 | 4.478-7.580 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / single / cpu | pass | 4.734 | 4.605-5.896 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 4.753 | 4.747-4.876 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 4.837 | 4.775-5.142 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 4.854 | 4.776-4.928 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 4.863 | 4.849-4.917 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 4.890 | 3.960-5.516 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 4.893 | 4.462-7.072 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 4.962 | 4.543-4.971 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 4.966 | 4.620-5.160 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 4.967 | 4.772-5.164 |
| synthetic_dense_all_to_all_n8 | dopri5 / structured / single / cpu | pass | 4.980 | 4.973-5.001 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 4.992 | 4.943-5.002 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 5.045 | 4.703-5.352 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 5.048 | 4.993-5.054 |
| synthetic_dense_all_to_all_n8 | dopri5 / structured / single / cpu | pass | 5.055 | 5.015-5.553 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 5.057 | 5.017-8.541 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 5.091 | 5.067-5.384 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 5.101 | 5.095-5.118 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 5.120 | 4.864-6.400 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 5.151 | 5.095-5.756 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 5.163 | 5.118-5.247 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 5.184 | 5.170-5.215 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 5.199 | 4.941-7.131 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 5.200 | 5.009-5.402 |
| synthetic_dense_all_to_all_n8 | dense_eig / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 5.204 | 5.032-5.774 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 5.232 | 5.178-5.554 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 5.260 | 5.250-5.268 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 5.264 | 4.860-8.595 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 5.311 | 5.285-6.378 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 5.509 | 4.953-5.574 |
| synthetic_dense_all_to_all_n8 | tsit5 / structured_upper / single / cpu | pass | 6.321 | 6.284-6.370 |
| synthetic_dense_all_to_all_n8 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 6.702 | 4.958-8.568 |
| synthetic_dense_all_to_all_n8 | dopri5 / structured_upper / single / cpu | pass | 7.187 | 7.101-7.210 |
| synthetic_dense_all_to_all_n8 | dopri5 / structured_upper / single / cpu | pass | 7.219 | 7.161-7.306 |
| synthetic_dense_all_to_all_n8 | fixed_rk4 / expanded_sparse / single / cpu | pass | 14.534 | 14.332-14.772 |
| synthetic_dense_all_to_all_n8 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 25.076 | 22.871-31.213 |
| synthetic_dense_all_to_all_n8 | scipy_rk45 / expanded_sparse / single / cpu | pass | 48.038 | 47.974-53.740 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 52.277 | 51.141-55.393 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 52.933 | 50.110-52.993 |
| synthetic_dense_all_to_all_n8 | tsit5 / reference / single / cpu | pass | 55.277 | 55.027-55.870 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 56.331 | 52.300-57.926 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 60.279 | 56.780-60.574 |
| synthetic_dense_all_to_all_n8 | dopri5 / reference / single / cpu | pass | 64.843 | 63.909-66.999 |
| synthetic_dense_all_to_all_n8 | dopri5 / reference / single / cpu | pass | 64.859 | 63.864-65.043 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 103.465 | 97.283-103.593 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 104.208 | 101.190-109.143 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 111.957 | 104.521-113.889 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 113.438 | 107.977-114.388 |
| synthetic_dense_all_to_all_n8 | scipy_bdf / expanded_sparse / single / cpu | pass | 185.851 | 185.422-197.567 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 220.774 | 217.524-224.144 |
| synthetic_dense_all_to_all_n8 | fixed_rk2 / expanded_sparse / single / cpu | pass | 235.555 | 228.630-245.914 |
| synthetic_dense_all_to_all_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 252.606 | 228.547-338.879 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 253.647 | 245.202-276.575 |
| synthetic_dense_all_to_all_n8 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 260.541 | 258.001-286.325 |
| synthetic_dense_all_to_all_n8 | scipy_radau / expanded_sparse / single / cpu | pass | 352.819 | 349.933-366.072 |
| synthetic_dense_all_to_all_n8 | python_rk45 / expanded_sparse / single / cpu | pass | 764.123 | 743.148-784.973 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 0.311 | 0.233-0.316 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 0.328 | 0.305-0.333 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 11.518 | 11.479-19.129 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 11.573 | 11.331-20.467 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 11.676 | 11.257-17.809 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 11.842 | 11.338-11.914 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 12.353 | 12.347-12.422 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 12.568 | 12.474-13.171 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 12.592 | 12.563-12.836 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 12.653 | 12.599-12.971 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 12.666 | 12.474-18.236 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 12.729 | 12.331-13.571 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 13.179 | 12.596-19.536 |
| synthetic_sparse_chain_n16 | tsit5 / expanded_sparse / single / cpu | pass | 14.270 | 14.247-14.307 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 14.359 | 13.075-23.091 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / single / cpu | pass | 14.465 | 14.461-14.561 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 14.687 | 14.448-26.186 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 14.896 | 11.171-20.187 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 14.978 | 11.367-21.172 |
| synthetic_sparse_chain_n16 | tsit5 / expanded_sparse / single / cpu | pass | 15.112 | 14.693-23.317 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 15.601 | 14.531-25.292 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 15.834 | 13.326-22.140 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 15.836 | 15.322-25.023 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 15.906 | 15.322-21.841 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 16.045 | 15.199-25.051 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 16.099 | 16.032-16.532 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 16.122 | 16.076-16.129 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / single / cpu | pass | 16.136 | 16.044-19.327 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / single / cpu | pass | 16.153 | 16.135-25.342 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 16.221 | 16.201-16.341 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 16.369 | 16.239-16.598 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 16.431 | 13.532-23.131 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 16.851 | 16.363-25.566 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 16.892 | 16.824-17.104 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 17.108 | 17.023-17.194 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 17.356 | 16.572-28.777 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 17.406 | 17.305-17.581 |
| synthetic_sparse_chain_n16 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 17.631 | 15.092-21.382 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 17.639 | 17.370-20.376 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 17.963 | 17.764-21.873 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 18.024 | 17.564-22.832 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 18.064 | 17.962-18.669 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 18.232 | 18.044-18.933 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 18.315 | 18.230-31.291 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 18.409 | 17.487-30.564 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 18.430 | 12.408-20.728 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 18.990 | 16.426-28.095 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 19.619 | 16.191-24.815 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 20.254 | 17.748-27.697 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 20.661 | 17.986-27.342 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 20.826 | 19.905-21.444 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 20.957 | 16.555-27.769 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 20.958 | 16.865-21.340 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 20.959 | 16.894-21.847 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 21.033 | 18.191-22.621 |
| synthetic_sparse_chain_n16 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 21.203 | 14.529-22.865 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 22.296 | 20.459-32.341 |
| synthetic_sparse_chain_n16 | dense_eig / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 22.824 | 18.927-24.318 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 23.073 | 17.679-31.852 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 23.624 | 21.392-28.057 |
| synthetic_sparse_chain_n16 | tsit5 / structured / single / cpu | pass | 25.289 | 24.613-38.912 |
| synthetic_sparse_chain_n16 | tsit5 / structured_upper / single / cpu | pass | 25.696 | 24.827-33.002 |
| synthetic_sparse_chain_n16 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 25.790 | 17.018-25.963 |
| synthetic_sparse_chain_n16 | dopri5 / structured_upper / single / cpu | pass | 26.021 | 25.674-26.035 |
| synthetic_sparse_chain_n16 | dopri5 / structured / single / cpu | pass | 27.784 | 27.649-35.033 |
| synthetic_sparse_chain_n16 | dopri5 / structured / single / cpu | pass | 29.945 | 29.102-41.452 |
| synthetic_sparse_chain_n16 | dopri5 / structured_upper / single / cpu | pass | 31.988 | 30.560-35.621 |
| synthetic_sparse_chain_n16 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 42.954 | 42.881-43.052 |
| synthetic_sparse_chain_n16 | fixed_rk4 / expanded_sparse / single / cpu | pass | 55.930 | 55.916-66.556 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 68.081 | 64.745-86.835 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 77.836 | 68.048-78.424 |
| synthetic_sparse_chain_n16 | scipy_rk45 / expanded_sparse / single / cpu | pass | 103.952 | 102.404-118.646 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 106.784 | 95.015-119.244 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 115.124 | 107.422-125.012 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 134.062 | 132.560-136.101 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 135.924 | 135.881-136.838 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 174.578 | 170.549-178.195 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 180.302 | 169.427-181.131 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 325.614 | 300.985-402.334 |
| synthetic_sparse_chain_n16 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 392.536 | 352.967-405.924 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 429.219 | 416.687-581.536 |
| synthetic_sparse_chain_n16 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 513.535 | 411.529-559.153 |
| synthetic_sparse_chain_n16 | scipy_radau / expanded_sparse / single / cpu | pass | 1004.209 | 1000.249-1005.321 |
| synthetic_sparse_chain_n16 | scipy_bdf / expanded_sparse / single / cpu | pass | 1359.566 | 1344.151-1374.471 |
| synthetic_sparse_chain_n16 | tsit5 / reference / single / cpu | pass | 1584.588 | 1561.689-2413.865 |
| synthetic_sparse_chain_n16 | dopri5 / reference / single / cpu | pass | 1745.963 | 1724.936-1772.445 |
| synthetic_sparse_chain_n16 | dopri5 / reference / single / cpu | pass | 1756.074 | 1753.921-2440.386 |
| synthetic_sparse_chain_n16 | fixed_rk2 / expanded_sparse / single / cpu | pass | 3652.480 | 3560.408-3922.818 |
| synthetic_sparse_chain_n16 | python_rk45 / expanded_sparse / single / cpu | pass | 4897.630 | 4864.283-4904.105 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 1.775 | 1.381-2.110 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 1.789 | 1.661-1.793 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 67.562 | 67.037-69.335 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 67.816 | 67.595-69.123 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 68.104 | 67.567-68.925 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 68.531 | 68.409-70.705 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 69.654 | 69.527-77.433 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 71.766 | 70.239-75.236 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 91.797 | 91.051-92.679 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 97.647 | 96.435-97.724 |
| synthetic_sparse_chain_n32 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 99.560 | 99.483-100.719 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 99.968 | 99.482-105.301 |
| synthetic_sparse_chain_n32 | tsit5 / expanded_sparse / single / cpu | pass | 100.611 | 100.083-101.026 |
| synthetic_sparse_chain_n32 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 101.842 | 100.672-104.443 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 102.851 | 98.125-106.012 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 104.351 | 103.174-110.295 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 104.679 | 104.579-110.526 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 104.737 | 102.516-105.270 |
| synthetic_sparse_chain_n32 | tsit5 / expanded_sparse / single / cpu | pass | 108.034 | 107.401-113.158 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 110.576 | 110.049-110.852 |
| synthetic_sparse_chain_n32 | tsit5 / structured_upper / single / cpu | pass | 149.037 | 148.176-150.420 |
| synthetic_sparse_chain_n32 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 174.334 | 173.020-185.426 |
| synthetic_sparse_chain_n32 | tsit5 / structured / single / cpu | pass | 181.682 | 180.506-182.341 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 191.835 | 191.477-191.924 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 192.502 | 190.924-192.766 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 193.282 | 186.479-198.476 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 193.746 | 184.011-195.183 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 194.912 | 194.882-206.252 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 195.524 | 195.140-219.526 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 195.710 | 192.662-211.224 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 196.554 | 194.834-211.138 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 198.895 | 198.666-199.967 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 199.800 | 192.956-279.301 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 202.009 | 193.850-209.948 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 202.768 | 195.044-283.678 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 259.140 | 257.292-259.696 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 264.943 | 259.996-388.997 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 277.812 | 277.063-286.082 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 280.603 | 271.268-288.754 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 283.377 | 282.560-291.006 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 283.867 | 283.075-285.443 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 284.000 | 281.644-288.555 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 285.134 | 284.139-291.750 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 285.491 | 283.083-300.176 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / single / cpu | pass | 286.777 | 285.459-298.998 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 287.141 | 278.358-297.756 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 294.731 | 294.253-303.827 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / single / cpu | pass | 297.258 | 292.046-356.981 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 297.568 | 296.980-307.141 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 297.838 | 293.455-301.195 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 299.886 | 291.893-320.949 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 301.114 | 299.426-308.696 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 307.883 | 299.399-320.762 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 308.285 | 294.874-358.477 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 313.462 | 310.814-313.954 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 317.374 | 316.060-332.726 |
| synthetic_sparse_chain_n32 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 320.703 | 280.893-376.049 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 380.340 | 375.524-446.965 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 390.709 | 387.532-394.688 |
| synthetic_sparse_chain_n32 | dopri5 / structured_upper / single / cpu | pass | 428.024 | 422.386-526.681 |
| synthetic_sparse_chain_n32 | dopri5 / structured_upper / single / cpu | pass | 428.667 | 420.996-445.952 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / single / cpu | pass | 438.336 | 438.324-444.482 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 449.631 | 441.617-487.530 |
| synthetic_sparse_chain_n32 | fixed_rk4 / expanded_sparse / single / cpu | pass | 453.485 | 450.763-499.144 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 457.414 | 456.014-483.650 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 481.338 | 451.984-491.492 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 482.470 | 465.742-489.170 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 486.911 | 453.621-497.334 |
| synthetic_sparse_chain_n32 | dense_eig / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 487.718 | 470.101-488.725 |
| synthetic_sparse_chain_n32 | dopri5 / structured / single / cpu | pass | 513.737 | 508.796-514.976 |
| synthetic_sparse_chain_n32 | dopri5 / structured / single / cpu | pass | 526.721 | 526.668-541.361 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 573.657 | 541.043-581.154 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 666.567 | 580.543-674.756 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 714.290 | 708.062-739.976 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 730.030 | 724.861-761.870 |
| synthetic_sparse_chain_n32 | scipy_rk45 / expanded_sparse / single / cpu | pass | 805.198 | 801.330-822.094 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 1072.572 | 1070.139-1086.696 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 1085.975 | 1083.924-1099.864 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 1638.878 | 1544.326-1959.419 |
| synthetic_sparse_chain_n32 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 1699.088 | 1575.779-2186.718 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 2756.979 | 2738.157-3190.254 |
| synthetic_sparse_chain_n32 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 2940.912 | 2796.734-3100.024 |
| synthetic_sparse_chain_n32 | scipy_radau / expanded_sparse / single / cpu | pass | 5486.609 | 5460.744-5580.801 |
| synthetic_sparse_chain_n32 | scipy_bdf / expanded_sparse / single / cpu | pass | 14737.900 | 13359.322-15294.751 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / propagator / cpu reduce=True | pass | 0.174 | 0.167-0.177 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / propagator / cpu reduce=False | pass | 0.182 | 0.126-0.189 |
| synthetic_sparse_chain_n8 | tsit5 / expanded_sparse / single / cpu | pass | 1.935 | 1.933-2.006 |
| synthetic_sparse_chain_n8 | tsit5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 2.016 | 2.016-2.022 |
| synthetic_sparse_chain_n8 | tsit5 / expanded_sparse / single / cpu | pass | 2.018 | 2.016-2.544 |
| synthetic_sparse_chain_n8 | tsit5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 2.019 | 2.013-2.031 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 2.188 | 2.179-2.205 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 2.188 | 2.186-2.196 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / single / cpu | pass | 2.195 | 2.176-2.202 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / single / cpu | pass | 2.243 | 2.241-2.323 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / single / cpu {"use_split_input_rhs": false} | pass | 2.253 | 2.246-2.268 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 2.271 | 2.261-2.282 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / single / cpu {"prepared_hamiltonian_assembly": false} | pass | 2.281 | 2.253-2.286 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 2.291 | 2.263-2.548 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 2.301 | 2.300-2.343 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 2.301 | 2.269-2.370 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 2.324 | 2.292-2.485 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 2.360 | 2.326-2.430 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 2.509 | 2.496-2.663 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 2.510 | 2.500-2.631 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 2.539 | 2.521-2.683 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2_fma", "use_split_input_rhs": false} | pass | 2.549 | 2.544-3.086 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu | pass | 2.555 | 2.545-2.617 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 2.571 | 2.567-2.576 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx2", "use_split_input_rhs": false} | pass | 2.573 | 2.562-2.604 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 2.576 | 2.569-2.610 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "auto", "use_split_input_rhs": false} | pass | 2.582 | 2.548-2.618 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 2.609 | 2.551-2.646 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 2.611 | 2.602-2.626 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512", "use_split_input_rhs": false} | pass | 2.652 | 2.634-2.717 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 2.656 | 2.636-2.704 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "avx512_fma", "use_split_input_rhs": false} | pass | 2.683 | 2.511-2.700 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 2.685 | 2.675-2.748 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 2.738 | 2.735-2.777 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 2.819 | 2.814-2.990 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 2.838 | 2.836-2.889 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense / single / cpu | pass | 2.863 | 2.818-2.879 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 2.893 | 2.858-3.191 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_single_unpack / single / cpu | pass | 2.976 | 2.816-4.596 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 2.989 | 2.964-3.152 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 2.991 | 2.956-3.006 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 3.005 | 2.928-4.470 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_single_unpack / single / cpu | pass | 3.022 | 3.001-3.066 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 3.024 | 3.008-3.052 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag / single / cpu | pass | 3.050 | 3.039-3.059 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa_single_unpack / single / cpu {"cpu_kernel": "original", "use_split_input_rhs": false} | pass | 3.074 | 3.062-3.085 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 3.113 | 3.109-4.094 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 3.137 | 3.112-3.169 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_soa_single_unpack / single / cpu | pass | 3.154 | 3.151-3.169 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense / single / cpu | pass | 3.189 | 3.165-3.268 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 3.215 | 3.204-3.237 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_diag_soa / single / cpu | pass | 3.263 | 3.238-3.294 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 3.302 | 3.299-4.418 |
| synthetic_sparse_chain_n8 | dopri5 / experimental_structured_sparse_dense_soa / single / cpu | pass | 3.401 | 3.357-3.502 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / single / cpu | pass | 3.426 | 3.351-3.457 |
| synthetic_sparse_chain_n8 | tsit5 / structured_upper / single / cpu | pass | 3.607 | 3.551-3.722 |
| synthetic_sparse_chain_n8 | dopri5 / structured_upper / single / cpu | pass | 4.106 | 3.955-4.106 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 4.117 | 4.073-4.318 |
| synthetic_sparse_chain_n8 | dopri5 / structured_upper / single / cpu | pass | 4.146 | 4.028-4.176 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 4.197 | 3.728-4.326 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 4.245 | 4.012-4.540 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 4.323 | 4.176-4.613 |
| synthetic_sparse_chain_n8 | tsit5 / structured / single / cpu | pass | 4.414 | 4.384-4.423 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 4.488 | 3.937-4.976 |
| synthetic_sparse_chain_n8 | dense_eig / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 4.737 | 4.579-5.028 |
| synthetic_sparse_chain_n8 | dopri5 / structured / single / cpu | pass | 4.985 | 4.871-4.993 |
| synthetic_sparse_chain_n8 | dopri5 / structured / single / cpu | pass | 4.993 | 4.957-5.151 |
| synthetic_sparse_chain_n8 | fixed_rk4 / expanded_sparse / single / cpu | pass | 6.588 | 6.556-6.678 |
| synthetic_sparse_chain_n8 | fixed_dopri5 / expanded_sparse / single / cpu | pass | 10.023 | 9.963-10.116 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / batch / cpu threads=8 / endpoint_populations | pass | 16.767 | 15.683-18.677 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / endpoint_populations | pass | 17.970 | 16.251-19.799 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=8 / full_density_history | pass | 18.732 | 17.526-19.234 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / batch / cpu threads=8 / full_density_history | pass | 19.160 | 17.881-20.031 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / batch / cpu threads=4 / endpoint_populations | pass | 31.380 | 26.584-31.439 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / batch / cpu threads=4 / full_density_history | pass | 31.701 | 31.565-31.762 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / endpoint_populations | pass | 32.096 | 30.396-32.788 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=4 / full_density_history | pass | 32.853 | 32.526-32.881 |
| synthetic_sparse_chain_n8 | scipy_rk45 / expanded_sparse / single / cpu | pass | 45.404 | 45.125-48.720 |
| synthetic_sparse_chain_n8 | tsit5 / reference / single / cpu | pass | 55.422 | 54.941-61.305 |
| synthetic_sparse_chain_n8 | dopri5 / reference / single / cpu | pass | 64.262 | 63.674-64.429 |
| synthetic_sparse_chain_n8 | dopri5 / reference / single / cpu | pass | 64.983 | 63.956-67.646 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / endpoint_populations | pass | 67.007 | 66.230-68.054 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / batch / cpu threads=1 / full_density_history | pass | 68.007 | 65.935-77.565 |
| synthetic_sparse_chain_n8 | tsit5 / experimental_structured_sparse_dense_diag_soa_single_unpack / batch / cpu threads=1 / full_density_history | pass | 71.854 | 67.609-82.101 |
| synthetic_sparse_chain_n8 | dopri5 / expanded_sparse / batch / cpu threads=1 / endpoint_populations | pass | 72.572 | 65.989-75.286 |
| synthetic_sparse_chain_n8 | scipy_bdf / expanded_sparse / single / cpu | pass | 172.979 | 167.772-176.785 |
| synthetic_sparse_chain_n8 | fixed_rk2 / expanded_sparse / single / cpu | pass | 206.508 | 203.983-207.792 |
| synthetic_sparse_chain_n8 | scipy_radau / expanded_sparse / single / cpu | pass | 336.851 | 336.393-359.022 |
| synthetic_sparse_chain_n8 | python_rk45 / expanded_sparse / single / cpu | pass | 774.832 | 764.933-781.337 |

## Skips

- cu1: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- cu1: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- cu1: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- cu1: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- cu1: scipy_rk45 {'solver': 'scipy_rk45', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: The given array is not contiguous
- cu1: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- cu1: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- cu1: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- cu1: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- cu1: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'propagator', 'reduce': False, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- cu1: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'propagator', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- cu1: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- cu1: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- cu1: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- cu1: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r0: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r0: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r0: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r0: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r0: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False, 'dt_s': 1e-09, 'abstol': 1e-10, 'reltol': 1e-08, 'resolved_cpu_kernel': 'avx2_fma'}: Not applicable: use_split_input_rhs changes only expanded_sparse. Original measurement retained in split_input_applicability_audit.json; excluded from rankings.
- r0: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False, 'dt_s': 1e-09, 'abstol': 1e-10, 'reltol': 1e-08, 'resolved_cpu_kernel': 'avx2_fma'}: Not applicable: use_split_input_rhs changes only expanded_sparse. Original measurement retained in split_input_applicability_audit.json; excluded from rankings.
- r0: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False, 'dt_s': 1e-09, 'abstol': 1e-10, 'reltol': 1e-08, 'resolved_cpu_kernel': 'avx2_fma'}: Not applicable: use_split_input_rhs changes only expanded_sparse. Original measurement retained in split_input_applicability_audit.json; excluded from rankings.
- r0: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r0: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r0: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r0: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_eom: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 63.268 s; density snapshots retained in r2_eom.dopri5.reference.probe.npz
- r2_eom: tsit5 {'solver': 'tsit5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 55.605 s; density snapshots retained in r2_eom.tsit5.reference.probe.npz
- r2_eom: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_eom: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_eom: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_eom: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_eom: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- r2_eom: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- r2_eom: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- r2_eom: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- r2_eom: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'propagator', 'reduce': False, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- r2_eom: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'propagator', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- r2_eom: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_eom: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_eom: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_eom: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_static: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_static: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_static: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_static: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_static: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False, 'dt_s': 1e-09, 'abstol': 1e-10, 'reltol': 1e-08, 'resolved_cpu_kernel': 'avx2_fma'}: Not applicable: use_split_input_rhs changes only expanded_sparse. Original measurement retained in split_input_applicability_audit.json; excluded from rankings.
- r2_static: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False, 'dt_s': 1e-09, 'abstol': 1e-10, 'reltol': 1e-08, 'resolved_cpu_kernel': 'avx2_fma'}: Not applicable: use_split_input_rhs changes only expanded_sparse. Original measurement retained in split_input_applicability_audit.json; excluded from rankings.
- r2_static: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False, 'dt_s': 1e-09, 'abstol': 1e-10, 'reltol': 1e-08, 'resolved_cpu_kernel': 'avx2_fma'}: Not applicable: use_split_input_rhs changes only expanded_sparse. Original measurement retained in split_input_applicability_audit.json; excluded from rankings.
- r2_static: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_static: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_static: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- r2_static: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- rc: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: tsit5 {'solver': 'tsit5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- rc: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- rc: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- rc: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- rc: fixed_rk2 {'solver': 'fixed_rk2', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': True, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: scipy_rk45 {'solver': 'scipy_rk45', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: scipy_bdf {'solver': 'scipy_bdf', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: scipy_radau {'solver': 'scipy_radau', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: python_rk45 {'solver': 'python_rk45', 'execution_mode': 'expanded_sparse', 'backend': 'python', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- rc: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Staged design: dense-reference/Python/SciPy and fixed_rk2 routes are screened on the six controlled fixtures, R(0), and 40-level R(2); the >=64-level application screen retains native sparse/structured candidates
- rc: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- rc: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- rc: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'propagator', 'reduce': False, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- rc: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'propagator', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- rc: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- rc: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- rc: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- rc: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- state_cleanup_1: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- state_cleanup_1: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- state_cleanup_1: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- state_cleanup_1: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- state_cleanup_1: scipy_rk45 {'solver': 'scipy_rk45', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: The given array is not contiguous
- state_cleanup_1: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- state_cleanup_1: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- state_cleanup_1: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- state_cleanup_1: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- state_cleanup_1: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'propagator', 'reduce': False, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- state_cleanup_1: dense_eig {'solver': 'dense_eig', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'propagator', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}}: ValueError: Not applicable: dense_eig requires a time-independent generator
- state_cleanup_1: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- state_cleanup_1: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- state_cleanup_1: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- state_cleanup_1: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n16: tsit5 {'solver': 'tsit5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n16: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n16: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n16: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n16: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n16: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n16: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n16: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n16: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 46.679 s; density snapshots retained in synthetic_dense_all_to_all_n32.dopri5.reference.probe.npz
- synthetic_dense_all_to_all_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n32: tsit5 {'solver': 'tsit5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 43.640 s; density snapshots retained in synthetic_dense_all_to_all_n32.tsit5.reference.probe.npz
- synthetic_dense_all_to_all_n32: tsit5 {'solver': 'tsit5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n32: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n32: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n32: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n32: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n32: fixed_rk2 {'solver': 'fixed_rk2', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': True, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU runtime screen exceeded 120 seconds; isolated worker tree stopped
- synthetic_dense_all_to_all_n32: python_rk45 {'solver': 'python_rk45', 'execution_mode': 'expanded_sparse', 'backend': 'python', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 37.395 s; density snapshots retained in synthetic_dense_all_to_all_n32.python_rk45.expanded_sparse.probe.npz
- synthetic_dense_all_to_all_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 49.347 s; density snapshots retained in synthetic_dense_all_to_all_n32.dopri5.reference.probe.npz
- synthetic_dense_all_to_all_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n32: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n32: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n32: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n32: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n8: tsit5 {'solver': 'tsit5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n8: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n8: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n8: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n8: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_dense_all_to_all_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_dense_all_to_all_n8: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n8: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n8: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_dense_all_to_all_n8: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n16: tsit5 {'solver': 'tsit5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n16: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n16: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n16: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n16: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n16: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n16: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n16: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n16: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n16: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 46.333 s; density snapshots retained in synthetic_sparse_chain_n32.dopri5.reference.probe.npz
- synthetic_sparse_chain_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n32: tsit5 {'solver': 'tsit5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 41.201 s; density snapshots retained in synthetic_sparse_chain_n32.tsit5.reference.probe.npz
- synthetic_sparse_chain_n32: tsit5 {'solver': 'tsit5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n32: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n32: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n32: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n32: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n32: fixed_rk2 {'solver': 'fixed_rk2', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': True, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: Isolated runtime screen failed with exit code 1: ValueError: Stopped at x=0.00004882812500064134. Need more than 5000000 steps.
- synthetic_sparse_chain_n32: python_rk45 {'solver': 'python_rk45', 'execution_mode': 'expanded_sparse', 'backend': 'python', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 35.987 s; density snapshots retained in synthetic_sparse_chain_n32.python_rk45.expanded_sparse.probe.npz
- synthetic_sparse_chain_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'runtime_screen_budget_seconds': 120.0}: RuntimeError: CPU screening budget 120 s for 5 solves: isolated validation took 52.391 s; density snapshots retained in synthetic_sparse_chain_n32.dopri5.reference.probe.npz
- synthetic_sparse_chain_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n32: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n32: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n32: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n32: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n32: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n8: tsit5 {'solver': 'tsit5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n8: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n8: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n8: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n8: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'expanded_sparse', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'shared_coefficient_dag': False}: ValueError: Not applicable: static numeric Hamiltonian has no coefficient DAG
- synthetic_sparse_chain_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'reference', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n8: dopri5 {'solver': 'dopri5', 'execution_mode': 'structured_upper', 'backend': 'rust', 'route': 'single', 'reduce': True, 'fixed_step': False, 'evolution_device': 'cpu', 'cuda_options': {}, 'use_split_input_rhs': False}: ValueError: Not applicable: use_split_input_rhs changes only the expanded_sparse RHS
- synthetic_sparse_chain_n8: fixed_tsit5 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n8: fixed_ck54 {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n8: periodic_lindblad_propagator {}: Deferred by user: CPU benchmarks only; GPU is busy.
- synthetic_sparse_chain_n8: dense_eig_cuda {}: Deferred by user: CPU benchmarks only; GPU is busy.
