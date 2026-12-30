"""Tests for the transition field grid (`centrex_tlf.transitions.field_grid`).

The grid is small on purpose (ground J <= 2, 0 to 50 V/cm). Exact references
come from independent paths through the package: dense diagonalization of the
whole manifold, `calculate_transition_level_structure`, and
`generate_ED_ME_mixed_state` on explicitly built dressed states.
"""

import json

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigvalsh

from centrex_tlf import transitions
from centrex_tlf.constants import X_B_REFERENCE_FREQUENCY_HZ
from centrex_tlf.couplings import polarization_X, polarization_Z
from centrex_tlf.hamiltonian import (
    FieldMatrices,
    LevelParent,
    field_matrices_B,
    field_matrices_X,
    generate_ED_ME_mixed_state,
    track_levels,
)
from centrex_tlf.states import CoupledState, ElectronicState, QuantumSelector
from centrex_tlf.transitions import (
    TransitionFieldGrid,
    build_optical_field_grid,
    spherical_components,
)
from centrex_tlf.transitions.field_grid import _UNIT_POLARIZATION, _select_stored_fields
from centrex_tlf.utils.plotting import calculate_transition_level_structure

E_MAX = 50.0
FREQ_TOL_HZ = 1e5


@pytest.fixture(scope="module")
def grid():
    return build_optical_field_grid(2, E_MAX)


def _between_stored(grid, n=4):
    """Fields halfway between stored points, picking the widest intervals."""
    E = grid.E_fields
    widths = np.diff(E)
    order = np.argsort(widths)[::-1][:n]
    return [float(E[i] + 0.37 * widths[i]) for i in sorted(order)]


def _parity(p):
    return (-1) ** p.J if p.P is None else p.P


def test_manifolds_and_selection_rule(grid):
    assert grid.parameters["lower"] == ["X", 0, 4]
    assert grid.parameters["upper"] == ["B", 1, 5]
    assert max(p.J for p in grid.lower_parents) <= 2
    for k in range(grid.n_components):
        lo = grid.lower_parents[grid.component_lower[k]]
        up = grid.upper_parents[grid.component_upper[k]]
        # E along z: Delta m = q is exact
        assert up.mF - lo.mF == grid.component_q[k]
        assert abs(up.J - lo.J) <= 2


@pytest.mark.parametrize("which", ["lower", "upper"])
def test_energies_between_stored_points_match_full_diagonalization(grid, which):
    matrices = field_matrices_X(0, 4) if which == "lower" else field_matrices_B(1, 5)
    parents = grid.lower_parents if which == "lower" else grid.upper_parents
    for E in _between_stored(grid):
        exact = track_levels(matrices, [E])
        # per-block tracking reproduces the whole spectrum of the dense matrix
        dense = eigvalsh(matrices.H0 + E * matrices.HSz)
        np.testing.assert_allclose(np.sort(exact.energies_Hz[0]), dense, rtol=0, atol=1.0)
        interp = grid.level_energies(E)[0 if which == "lower" else 1]
        want = np.array([exact.energies_Hz[0, exact.index(p)] for p in parents])
        assert np.max(np.abs(interp - want)) < FREQ_TOL_HZ / 2, E


def test_component_frequencies_between_stored_points(grid):
    lower = field_matrices_X(0, 4)
    upper = field_matrices_B(1, 5)
    for E in _between_stored(grid, n=2):
        tl = track_levels(lower, [E])
        tu = track_levels(upper, [E])
        el = np.array([tl.energies_Hz[0, tl.index(p)] for p in grid.lower_parents])
        eu = np.array([tu.energies_Hz[0, tu.index(p)] for p in grid.upper_parents])
        exact = grid.frequency_origin_Hz + eu[grid.component_upper] - el[grid.component_lower]
        got = grid.at(E)["frequency_Hz"].to_numpy()
        assert np.max(np.abs(got - exact)) < FREQ_TOL_HZ


def test_labels_and_energies_match_level_structure(grid):
    E = 40.0
    tr = transitions.P2_F1_3o2_F1
    structure = calculate_transition_level_structure(tr, E=E)
    e_lower, e_upper = grid.level_energies(E)
    lower_index = {p.key: i for i, p in enumerate(grid.lower_parents)}
    upper_index = {p.key: i for i, p in enumerate(grid.upper_parents)}

    for lv in structure.ground:
        key = (2, lv.F1, lv.F, lv.mF)
        assert e_lower[lower_index[key]] / 1e6 == pytest.approx(lv.energy_MHz, abs=0.05)
    for lv in structure.excited:
        key = (1, lv.F1, lv.F, lv.mF, lv.P)
        # the structure uses B J=1..3 and the grid J=1..5; both are converged
        assert e_upper[upper_index[key]] / 1e6 == pytest.approx(lv.energy_MHz, abs=0.05)

    comps = grid.components(tr, E)
    assert comps and all(c.label == tr for c in comps)
    assert {(c.upper.J, c.upper.F1, c.upper.F) for c in comps} == {(1, 1.5, 1)}
    assert all(c.lower.J == 2 for c in comps)
    assert {c.upper.P for c in comps} == {-1, +1}


def _dressed_state(tracked, level):
    vec = tracked.vector(level, 0)
    basis = tracked.matrices.basis
    return CoupledState([(complex(a), basis[i]) for i, a in enumerate(vec) if abs(a) > 1e-14])


def test_dressed_coupling_matches_mixed_state_matrix_element(grid):
    k_field = int(np.argmin(np.abs(grid.E_fields - 25.0)))
    E = float(grid.E_fields[k_field])  # a stored field: no interpolation involved
    tl = track_levels(field_matrices_X(0, 4), [E])
    tu = track_levels(field_matrices_B(1, 5), [E])

    strongest = int(np.argmax(grid.strengths[k_field]))
    mixing_only = [
        k
        for k in range(grid.n_components)
        if _parity(grid.lower_parents[grid.component_lower[k]])
        == _parity(grid.upper_parents[grid.component_upper[k]])
    ]
    mixing = max(mixing_only, key=lambda k: grid.strengths[k_field, k])
    for k in (strongest, mixing):
        lo = grid.lower_parents[grid.component_lower[k]]
        up = grid.upper_parents[grid.component_upper[k]]
        q = int(grid.component_q[k])
        ground = _dressed_state(tl, tl.index(lo))
        excited = _dressed_state(tu, tu.index(up))
        me = generate_ED_ME_mixed_state(
            excited, ground, pol_vec=_UNIT_POLARIZATION[q], normalize_pol=False
        )
        assert abs(me) ** 2 == pytest.approx(grid.strengths[k_field, k], rel=1e-6, abs=1e-12)
    assert grid.strengths[k_field, mixing] > 1e-3 * grid.strengths[k_field, strongest]


def test_forbidden_couplings_vanish_at_zero_field_and_appear_with_mixing(grid):
    assert grid.E_fields[0] == 0.0 and grid.E_fields[-1] == E_MAX
    s0, s50 = grid.strengths[0], grid.strengths[-1]
    smax = grid.strengths.max()
    lower = [grid.lower_parents[i] for i in grid.component_lower]
    upper = [grid.upper_parents[i] for i in grid.component_upper]
    forbidden = np.array(
        [
            _parity(lo) == _parity(up) or abs(lo.F - up.F) > 1
            for lo, up in zip(lower, upper, strict=True)
        ]
    )
    assert forbidden.any()
    assert np.max(s0[forbidden]) < 1e-12 * smax

    # Known mixing-only pair (Delta F = 2): X J=2 F=3 mF=-1 -> B J'=1 F1'=3/2 F'=1 mF'=0
    (k,) = [
        k
        for k in range(grid.n_components)
        if lower[k].key == (2, 2.5, 3, -1) and upper[k].key == (1, 1.5, 1, 0, -1)
    ]
    assert grid.component_q[k] == 1
    assert s0[k] < 1e-12 * smax
    assert s50[k] > 1e-4 * smax
    assert grid.labels[k] == transitions.P2_F1_3o2_F1


def test_reference_line_at_zero_field(grid):
    comps = [
        c
        for c in grid.components(transitions.R2_F1_7o2_F3, 0.0)
        if transitions.R2_F1_7o2_F3.P_excited == c.upper.P
    ]
    f = np.array([c.frequency_Hz for c in comps])
    w = np.array([c.strength for c in comps])
    centroid = np.sum(w * f) / np.sum(w)
    assert centroid == pytest.approx(X_B_REFERENCE_FREQUENCY_HZ, abs=1.0)
    assert centroid / 1e12 == pytest.approx(1103.435082708, abs=1e-9)
    # the hyperfine components of the line sit within about a MHz of it
    assert np.max(np.abs(f - centroid)) < 2e6


def test_strength_weighting(grid):
    E = 30.0
    base = grid.at(E)["strength"].to_numpy()
    q = grid.component_q
    # pi light only drives q = 0, with unit weight
    s_z = grid.strength(polarization_Z, E)
    np.testing.assert_allclose(s_z, np.where(q == 0, base, 0.0))
    # x light: |eps_+-1|^2 = 1/2
    s_x = grid.strength(polarization_X, E)
    np.testing.assert_allclose(s_x, np.where(q != 0, base / 2, 0.0))
    assert spherical_components(polarization_X)[0] == 0
    # population mapping by key; unnamed levels get zero weight
    s_j2 = grid.strength(polarization_Z, E, ground_population={(2, 2.5, 3, 0): 0.5})
    lower = [grid.lower_parents[i].key for i in grid.component_lower]
    mask = np.array([key == (2, 2.5, 3, 0) for key in lower])
    np.testing.assert_allclose(s_j2, np.where(mask, 0.5 * s_z, 0.0))


def test_flags_are_well_formed(grid):
    for flag in grid.flags:
        assert flag.reason in {"purity", "strength", "min_spacing"}
        assert 0.0 <= flag.E_low < flag.E_high <= E_MAX


def test_save_load_round_trip_and_refusals(grid, tmp_path):
    path = grid.save(tmp_path / "grid.npz")
    loaded = TransitionFieldGrid.load(path, expected={"J_ground_max": 2})
    assert loaded.labels == grid.labels
    assert loaded.lower_parents == grid.lower_parents
    assert loaded.upper_parents == grid.upper_parents
    assert loaded.flags == grid.flags
    for E in (0.0, 17.3, E_MAX):
        a, b = grid.at(E), loaded.at(E)
        assert a.equals(b)
    c = loaded.components(transitions.R2_F1_7o2_F3, 10.0)
    assert c and isinstance(c[0].label, transitions.OpticalTransition)

    with pytest.raises(ValueError, match="J_ground_max"):
        TransitionFieldGrid.load(path, expected={"J_ground_max": 3})

    # a file written by another package version is stale
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    meta = json.loads(str(arrays["meta"]))
    meta["package_version"] = "0.0.0"
    arrays["meta"] = np.asarray(json.dumps(meta))
    stale = tmp_path / "stale.npz"
    np.savez_compressed(stale, **arrays)
    with pytest.raises(ValueError, match="rebuild"):
        TransitionFieldGrid.load(stale)


def test_out_of_range_field_raises(grid):
    with pytest.raises(ValueError):
        grid.at(E_MAX + 1.0)


def test_core_is_generic_same_manifold_x_to_x():
    """X -> X with the q=0 Stark operator: a microwave-like use of the core."""
    X = field_matrices_X(0, 2)
    D0 = X.HSz / np.max(np.abs(X.HSz))
    g = TransitionFieldGrid.build(
        X,
        X,
        {0: D0},
        E_max_V_cm=20.0,
        frequency_origin_Hz=0.0,
        pair_filter=lambda lo, up, q: up.J == lo.J + 1,
        frequency_tol_Hz=1e3,
        kind="microwave-test",
    )
    assert g.parameters["same_manifold"] is True
    assert set(g.component_q.tolist()) == {0}
    lower = [g.lower_parents[i] for i in g.component_lower]
    upper = [g.upper_parents[i] for i in g.component_upper]
    assert all(up.J == lo.J + 1 and up.mF == lo.mF for lo, up in zip(lower, upper, strict=False))
    assert {lo.J for lo in lower} == {0, 1}

    E = 7.7
    tracked = track_levels(X, [E])
    exact = np.array(
        [
            tracked.energies_Hz[0, tracked.index(up)] - tracked.energies_Hz[0, tracked.index(lo)]
            for lo, up in zip(lower, upper, strict=False)
        ]
    )
    got = g.at(E)["frequency_Hz"].to_numpy()
    assert np.max(np.abs(got - exact)) < 1e3
    # J=0 -> J=1 near 2 B_rot ~ 13.3 GHz
    j01 = got[[lo.J == 0 for lo in lower]]
    assert np.all((j01 > 13.2e9) & (j01 < 13.5e9))


# ---- code-review regression tests -------------------------------------------
def test_refinement_checks_every_fine_point_not_only_midpoints():
    """A feature between interval midpoints (fine index 6) must still be stored."""
    n_fine, stride = 33, 8  # first-pass midpoints are at 4, 12, 20, 28
    E_fine = np.linspace(0.0, 32.0, n_fine)
    flat = np.zeros((n_fine, 1))
    strengths = np.ones((n_fine, 1))
    strengths[6] = 2.0
    index = np.array([0])
    stored, _ = _select_stored_fields(
        E_fine,
        flat,
        flat,
        strengths,
        index,
        index,
        stride=stride,
        frequency_tol_Hz=1e5,
        strength_rtol=0.02,
        strength_floor=1e-2,
    )
    assert 6 in stored
    interp = PchipInterpolator(E_fine[stored], strengths[stored], axis=0)(E_fine)
    relative_error = np.abs(interp - strengths) / np.maximum(strengths, 1e-2)
    assert np.max(relative_error) <= 0.02


def test_frequency_tolerance_holds_at_every_fine_field(grid):
    fine = np.linspace(0.0, E_MAX, int(E_MAX / grid.parameters["min_spacing_V_cm"]) + 1)
    lower = track_levels(field_matrices_X(0, 4), fine)
    upper = track_levels(field_matrices_B(1, 5), fine)
    el = lower.energies_Hz[:, [lower.index(p) for p in grid.lower_parents]]
    eu = upper.energies_Hz[:, [upper.index(p) for p in grid.upper_parents]]
    exact = eu[:, grid.component_upper] - el[:, grid.component_lower]
    x, cl, cu = grid.E_fields, grid.component_lower, grid.component_upper
    got = (
        PchipInterpolator(x, grid.upper_energies_Hz, axis=0)(fine)[:, cu]
        - PchipInterpolator(x, grid.lower_energies_Hz, axis=0)(fine)[:, cl]
    )
    assert np.max(np.abs(got - exact)) <= FREQ_TOL_HZ


@pytest.fixture(scope="module")
def x_to_x():
    X = field_matrices_X(0, 1)
    return X, {0: X.HSz / np.max(np.abs(X.HSz))}


def test_default_labels_survive_save_load(x_to_x, tmp_path):
    X, operators = x_to_x
    g = TransitionFieldGrid.build(
        X, X, operators, E_max_V_cm=10.0, pair_filter=lambda lo, up, q: up.J == lo.J + 1
    )
    loaded = TransitionFieldGrid.load(g.save(tmp_path / "x.npz"))
    assert loaded.labels == g.labels
    assert len(loaded.components(g.labels[0], 5.0)) == len(g.components(g.labels[0], 5.0)) > 0


def test_custom_labels_match_by_name_after_load_and_fail_loudly(x_to_x, tmp_path):
    X, operators = x_to_x

    def label(lo, up):
        return f"{lo.J}->{up.J}"

    g = TransitionFieldGrid.build(
        X,
        X,
        operators,
        E_max_V_cm=10.0,
        pair_filter=lambda lo, up, q: up.J == lo.J + 1,
        pair_label=label,
    )
    loaded = TransitionFieldGrid.load(g.save(tmp_path / "custom.npz"))
    assert len(loaded.components("0->1", 5.0)) == len(g.components("0->1", 5.0)) > 0
    with pytest.raises(LookupError):
        loaded.components("missing", 5.0)
    assert g.components("missing", 5.0) == []


def test_parity_allowed_separates_the_two_upper_parities(grid):
    line = transitions.P2_F1_3o2_F1
    table = grid.at(40.0)
    rows = table[table["label"] == line.name]
    assert set(rows["parity_allowed"]) == {True, False}
    assert (rows["parity_allowed"] == (rows["P'"] == line.P_excited)).all()
    allowed = grid.components(line, 40.0, parity_allowed=True)
    partner = grid.components(line, 40.0, parity_allowed=False)
    assert allowed and partner
    assert {c.upper.P for c in allowed} == {line.P_excited}
    assert {c.upper.P for c in partner} == {-line.P_excited}
    assert all(c.parity_allowed for c in allowed)
    assert len(allowed) + len(partner) == len(grid.components(line, 40.0))


def test_load_refuses_changed_physics_even_with_unknown_version(grid, tmp_path):
    path = grid.save(tmp_path / "grid.npz")
    assert TransitionFieldGrid.load(path).n_components == grid.n_components
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["physics_fingerprint"] = arrays["physics_fingerprint"] * (1 + 1e-6)
    changed = tmp_path / "changed.npz"
    np.savez_compressed(changed, **arrays)
    with pytest.raises(ValueError, match="rebuild"):
        TransitionFieldGrid.load(changed)


def test_low_J_grid_uses_the_same_reference_origin(grid):
    low = build_optical_field_grid(0, E_MAX)
    assert max(p.J for p in low.lower_parents) == 0
    assert low.frequency_origin_Hz == pytest.approx(grid.frequency_origin_Hz, abs=1e-3)
    line = transitions.OpticalTransition(transitions.OpticalTransitionType.R, 0, 1.5, 1)
    f_low = min(c.frequency_Hz for c in low.components(line, 0.0, parity_allowed=True))
    f_ref = min(c.frequency_Hz for c in grid.components(line, 0.0, parity_allowed=True))
    assert f_low == pytest.approx(f_ref, abs=1e6)


def test_level_parent_has_no_mixed_ordering_and_keeps_states_distinct():
    x = LevelParent(ElectronicState.X, 1, 1.5, 1, 0)
    b = LevelParent(ElectronicState.B, 1, 1.5, 1, 0, -1)
    assert x != b
    assert x.parity == -1 and b.parity == -1
    with pytest.raises(TypeError):
        x < b  # noqa: B015
    assert x != LevelParent(ElectronicState.B, 1, 1.5, 1, 0)


def test_tracking_keeps_complex_eigenvectors_with_real_h0():
    X = field_matrices_X(0, 1)
    mF0 = [i for i, state in enumerate(X.basis) if int(state.mF) == 0]
    i, j = mF0[0], mF0[1]
    HSz = X.HSz.astype(np.complex128)
    HSz[i, j] += 1j * 1e6
    HSz[j, i] -= 1j * 1e6
    complex_matrices = FieldMatrices(X.electronic_state, X.basis, X.H0, HSz, X.HZz, X.Jmin, X.Jmax)
    tracked = track_levels(complex_matrices, [20.0], mF=[0])
    vectors = tracked.block(0).vectors[0]
    assert np.iscomplexobj(vectors) and np.any(np.abs(vectors.imag) > 1e-6)
    H = (X.H0 + 20.0 * HSz)[np.ix_(mF0, mF0)]
    residual = H @ vectors - vectors @ np.diag(
        tracked.energies_Hz[0, tracked.block(0).level_indices]
    )
    assert np.max(np.abs(residual)) < 1e-2


def test_modified_constants_reach_matrices_grid_parameters_and_load(grid, tmp_path):
    """B_constants passed to the grid build the same matrices as field_matrices_B,
    move the J'=3 doublets as the Hamiltonian says, are recorded, and are checked
    on load; library-valued constants leave the grid unchanged."""
    import dataclasses

    from centrex_tlf.constants import BConstants, XConstants

    newB = dataclasses.replace(BConstants(), q=1.830e6)
    assert not np.array_equal(field_matrices_B(1, 3).H0, field_matrices_B(1, 3, newB).H0)
    np.testing.assert_array_equal(
        field_matrices_B(1, 3).H0, field_matrices_B(1, 3, BConstants()).H0
    )
    np.testing.assert_array_equal(
        field_matrices_X(0, 2).H0, field_matrices_X(0, 2, XConstants()).H0
    )

    modified = build_optical_field_grid(2, E_MAX, B_constants=newB)
    assert modified.parameters["B_constants"] == {"q": 1.830e6}
    assert "B_constants" not in grid.parameters

    def doublet(g, F1, F):
        d = g.at(0.0)
        d = d[(d["J"] == 2) & (d["J'"] == 3) & (d["F1'"] == F1) & (d["F'"] == F)]
        return (
            d[d["P'"] == 1]["frequency_Hz"].mean() - d[d["P'"] == -1]["frequency_Hz"].mean()
        ) / 1e6

    # Independent reference: zero-field B-state eigenvalues of the same matrices.
    def reference(constants, F1, F):
        m = field_matrices_B(1, 5, constants)
        out = {}
        for parity in (1, -1):
            # Restrict to one conserved block before diagonalizing. Otherwise
            # the eigensolver can choose arbitrary mixtures of degenerate mF.
            block = QuantumSelector(F=F, mF=0, P=parity).get_indices(m.basis)
            parent = QuantumSelector(J=3, F1=F1, F=F, mF=0, P=parity).get_indices(m.basis).item()
            parent_row = np.flatnonzero(block == parent).item()
            w, v = np.linalg.eigh(m.H0[np.ix_(block, block)])
            out[parity] = w[np.argmax(np.abs(v[parent_row, :]))] / 1e6
        return out[1] - out[-1]

    for constants, g in ((BConstants(), grid), (newB, modified)):
        assert doublet(g, 3.5, 4) == pytest.approx(reference(constants, 3.5, 4), abs=0.1)
    assert doublet(modified, 3.5, 4) - doublet(grid, 3.5, 4) == pytest.approx(5.75, abs=0.1)

    path = modified.save(tmp_path / "modified.npz")
    loaded = TransitionFieldGrid.load(path, expected={"B_constants": {"q": 1.830e6}})
    assert loaded.parameters["B_constants"] == {"q": 1.830e6}
    with pytest.raises(ValueError, match="B_constants"):
        TransitionFieldGrid.load(path, expected={"B_constants": {"q": 2.0e6}})

    with pytest.raises(TypeError):
        build_optical_field_grid(2, E_MAX, B_constants=XConstants())


def test_repeated_component_queries_preserve_order_and_full_line(grid):
    line = grid.labels[0]
    indices = [i for i, label in enumerate(grid.labels) if label == line]
    for field in (25.0, 40.0, 50.0):
        complete = grid.components(line, field)
        assert [item.q for item in complete] == list(grid.component_q[indices])
        for parity in (False, True):
            assert grid.components(line, field, parity_allowed=parity) == [
                item for item in complete if item.parity_allowed == parity
            ]
        assert grid.components(line, field) == complete
    assert grid.components("missing line", 40.0) == []


def test_selective_interpolation_matches_full_grid(grid):
    for e in [0., 3.14, 21.89, 50.]:
        all_values = grid._values(e)
        for line in [transitions.P2_F1_3o2_F1, transitions.Q1_F1_3o2_F2]:
            for parity in [None, True, False]:
                actual = grid.components(line, e, parity_allowed=parity)
                indices = [i for i, label in enumerate(grid.labels)
                           if label == line and (parity is None or grid.parity_allowed[i] == parity)]
                for name, values in all_values.items():
                    np.testing.assert_array_equal([getattr(c, name) for c in actual], values[indices])
    assert len(grid._line_interp) <= 16
