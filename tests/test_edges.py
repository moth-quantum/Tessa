"""Readout-free edge extraction (tessa.edges): address-only measurements."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, partial_trace

from tessa.core.encode import _append_ops, _multiplexer_coeffs, _multiplexer_ops
from tessa.edges import (
    KINDS,
    LAPLACIAN_4,
    LAPLACIAN_8,
    SOBEL_X,
    SOBEL_Y,
    AngleScaler,
    EdgeFeatureExtractor,
    address_chains,
    address_density_matrices,
    edge_circuits,
    edges_from_counts,
    extract_edges,
    gradient_magnitude,
    laplacian,
    orientation,
    patch_blocks,
    roberts,
    saliency,
    sobel,
)

ALL_DIAGONAL = ("XZ", "YZ", "ZX", "ZY", "XX", "YY", "XY", "YX")


def _true(img):
    return {
        "h": np.diff(img, axis=1),
        "v": np.diff(img, axis=0),
        "d": img[1:, 1:] - img[:-1, :-1],
        "a": img[1:, :-1] - img[:-1, 1:],
    }


def _correlate(img, k):
    rows, cols = img.shape
    out = np.zeros((rows - 2, cols - 2))
    for dr in range(3):
        for dc in range(3):
            out += k[dr, dc] * img[dr : rows - 2 + dr, dc : cols - 2 + dc]
    return out


@pytest.fixture
def img():
    return np.random.default_rng(0).random((6, 7))


@pytest.mark.parametrize("kind", KINDS)
def test_closed_form_matches_circuit(kind):
    """The closed-form address matrix is the cell circuit's, data qubit traced out."""
    theta = np.pi * np.random.default_rng(1).random(4)
    qc = QuantumCircuit(3)
    qc.h([1, 2])
    gate = "ry" if kind == "amplitude" else "rz"
    _append_ops(qc, _multiplexer_ops(_multiplexer_coeffs(theta, 0), (1, 2), 0, gate))
    rho = partial_trace(DensityMatrix(qc), [0]).data
    np.testing.assert_allclose(
        rho, address_density_matrices(theta[None], kind)[0], atol=1e-12
    )


@pytest.mark.parametrize(
    ("kind", "settings"),
    [("amplitude", None), ("phase", None), ("phase", ALL_DIAGONAL)],
)
def test_exact_recovers_all_eight_neighbour_pairs(img, kind, settings):
    m = extract_edges(img, kind=kind, settings=settings, value_range=(0, 1))
    for k, t in _true(img).items():
        expected = t if m.signed else np.abs(t)
        np.testing.assert_allclose(getattr(m, k), expected, atol=1e-12)
    assert m.diagonals_measured == (kind == "amplitude" or settings is not None)


def test_units_follow_value_range(img):
    m = extract_edges(10 * img + 3, kind="phase", value_range=(3, 13))
    np.testing.assert_allclose(m.h, 10 * _true(img)["h"], atol=1e-10)


def test_sobel_and_laplacian_are_exact(img):
    m = extract_edges(img, kind="phase", value_range=(0, 1))
    gx, gy = sobel(m)
    np.testing.assert_allclose(gx, _correlate(img, SOBEL_X), atol=1e-12)
    np.testing.assert_allclose(gy, _correlate(img, SOBEL_Y), atol=1e-12)
    np.testing.assert_allclose(laplacian(m), _correlate(img, LAPLACIAN_8), atol=1e-12)
    np.testing.assert_allclose(laplacian(m, 4), _correlate(img, LAPLACIAN_4), atol=1e-12)


def test_amplitude_refuses_signed_operators(img):
    m = extract_edges(img, kind="amplitude")
    with pytest.raises(ValueError, match="signed"):
        sobel(m)


def test_diagonals_resolve_orientation():
    """45 and 135 degree ramps have equal horizontal/vertical pair maps; only the
    diagonal coherences tell them apart."""
    r, c = np.mgrid[0:6, 0:6]
    up = (r + c) / 10.0  # gradient along (1, 1)
    down = (r - c + 5) / 10.0  # gradient along (-1, 1)
    for kind in KINDS:
        mu = extract_edges(up, kind=kind, value_range=(0, 1))
        md = extract_edges(down, kind=kind, value_range=(0, 1))
        np.testing.assert_allclose(np.abs(mu.h), np.abs(md.h), atol=1e-12)
        np.testing.assert_allclose(np.abs(mu.v), np.abs(md.v), atol=1e-12)
        np.testing.assert_allclose(orientation(mu), np.pi / 4, atol=1e-9)
        np.testing.assert_allclose(orientation(md), -np.pi / 4, atol=1e-9)
        np.testing.assert_allclose(gradient_magnitude(mu), np.sqrt(2) / 10, atol=1e-9)
    no_diag = extract_edges(up, kind="amplitude", settings=("XZ", "ZX"))
    assert np.isnan(no_diag.d).all()
    with pytest.raises(ValueError, match="diagonal"):
        orientation(no_diag)
    with pytest.raises(ValueError, match="diagonal"):
        roberts(no_diag)


def test_tilings():
    assert len(patch_blocks((6, 7), "all")) == 5 * 6
    half = extract_edges(np.random.default_rng(2).random((6, 7)), tilings="half")
    assert np.isnan(half.d).any() and np.isfinite(half.d).any()


def test_shot_noise_is_linear_for_phase(img):
    """Phase kind: error ~ 1/sqrt(N) everywhere; amplitude: worst at small edges."""
    t = _true(img)
    ph = extract_edges(img, kind="phase", value_range=(0, 1), shots=4096, seed=1)
    am = extract_edges(img, kind="amplitude", value_range=(0, 1), shots=4096, seed=1)
    assert np.nanmax(np.abs(ph.h - t["h"])) < 0.05
    assert np.nanmax(np.abs(am.h - np.abs(t["h"]))) < 0.2
    assert np.nanmean(np.abs(ph.h - t["h"])) < np.nanmean(np.abs(am.h - np.abs(t["h"])))


def test_circuits_measure_address_qubits_only(img):
    chains = [(1, 0, 6), (3, 2, 8), (5, 4, 10)]
    circuits, plan = edge_circuits(img, chains, kind="phase")
    data = {d for _, d, _ in chains}
    for qc in circuits:
        measured = {
            qc.find_bit(i.qubits[0]).index
            for i in qc.data
            if i.operation.name == "measure"
        }
        assert measured and not measured & data
    assert plan.n_circuits == 4 * int(np.ceil(len(plan.blocks) / len(chains)))


def test_counts_roundtrip_matches_closed_form(img):
    """Counts built from exact probabilities decode to the exact maps."""
    from qiskit.quantum_info import Statevector

    small = img[:3, :3]
    chains = [(1, 0, 2), (4, 3, 5), (7, 6, 8), (10, 9, 11)]
    for kind in KINDS:
        circuits, plan = edge_circuits(small, chains, kind=kind, value_range=(0, 1))
        counts = []
        for qc in circuits:
            bare = qc.remove_final_measurements(inplace=False)
            probs = Statevector(bare).probabilities_dict(
                qargs=[q for a, _, b in chains[: qc.num_clbits // 2] for q in (a, b)]
            )
            counts.append({k: round(v * 1e9) for k, v in probs.items()})
        got = edges_from_counts(counts, plan)
        exact = extract_edges(small, kind=kind, value_range=(0, 1))
        for k in "hvda":
            np.testing.assert_allclose(getattr(got, k), getattr(exact, k), atol=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_sampler_path(kind):
    from tessa import aer_sampler, graph_from_coupling, square_lattice_edges

    edges, n = square_lattice_edges(3, 6)
    sampler = aer_sampler(graph_from_coupling(edges, n), seed=3)
    image = np.random.default_rng(0).random((4, 5))
    m = extract_edges(image, kind=kind, sampler=sampler, shots=8192, value_range=(0, 1))
    exact = extract_edges(image, kind=kind, value_range=(0, 1))
    for k in "hvda":
        assert np.nanmax(np.abs(getattr(m, k) - getattr(exact, k))) < 0.15


def test_address_chains_are_disjoint():
    from tessa import square_lattice_edges

    edges, _ = square_lattice_edges(5, 5)
    chains = address_chains(edges)
    used = [q for ch in chains for q in ch]
    assert len(used) == len(set(used)) and len(chains) >= 6
    adj = {tuple(sorted(e)) for e in edges}
    for a, d, b in chains:
        assert tuple(sorted((a, d))) in adj and tuple(sorted((d, b))) in adj


def test_saliency_sparse(img):
    s = saliency(extract_edges(img), keep=0.25)
    assert s.max() == pytest.approx(1.0)
    assert (s > 0).mean() <= 0.35


def test_feature_extractor_and_fourier_locking_inputs():
    rng = np.random.default_rng(3)
    images = rng.random((5, 8, 8))
    fx = EdgeFeatureExtractor(
        kind="phase", features=("magnitude", "orientation", "sobel"), grid=(2, 2)
    )
    X = fx.transform(images)
    assert X.shape == (5, 16) and len(fx.feature_names()) == 16
    pqc_in = AngleScaler().fit_transform(fx.__class__(grid=(2, 2)).transform(images))
    assert pqc_in.shape == (5, 4)
    assert pqc_in.min() >= -np.pi and pqc_in.max() <= np.pi
    noisy = EdgeFeatureExtractor(shots=256, seed=0).transform(images)
    assert np.isfinite(noisy).all()
