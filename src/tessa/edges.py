"""Readout-free edge extraction: edges from address-qubit coherences alone.

The coherence edge map of the paper (App. "What do the coherences mean?") comes
from the *address* register, not from decoding pixels. A cell with address
register in uniform superposition and values ``theta_x`` at address configurations
``x`` leaves the addresses, once the data qubit is traced out, in

    rho_xy = <psi_x | psi_y> / 2**m,

so every off-diagonal element of the address density matrix compares two of the
cell's values. Measuring only the address qubits, in a handful of Pauli settings,
gives those comparisons directly: gradients without reconstructing the image.

This module turns that into an image first layer.

**Cells.** Each ``2x2`` pixel patch is one degree-two cell, a three-qubit chain
``a - d - b`` (address, data, address) on the device's own couplers. Address
``a`` (bit 0) selects the column, address ``b`` (bit 1) the row, so the patch
pixel ``(dr, dc)`` sits at configuration ``x = dc + 2 dr``. The six off-diagonal
elements of the cell's ``4x4`` address matrix are the six pixel pairs of the
patch: two horizontal (``x ^ 1``), two vertical (``x ^ 2``) and the two diagonals
(``x ^ 3``, the elements that need a two-address correlator). The diagonals are
what turn the horizontal/vertical pair map of the paper's Fig. 9 into a full
8-neighbourhood, from which Sobel, Laplacian, Roberts and the structure tensor
(gradient orientation) follow. Patches are taken at every top-left pixel
(``tilings="all"``, every pixel pair of the image is measured) or on two
staggered tilings (``"half"``, half the blocks and half the diagonals).

**Two kinds of cell.**

``"amplitude"``
    Tessa's own single-mode cell, a uniformly controlled ``RY``: ``rho_xy =
    cos((theta_x - theta_y) / 2) / 4`` is real, so the address register reveals
    ``|Delta|`` but not its sign. Settings ``XX, YY, XZ, ZX`` (four, no extra
    two-qubit gates) give all six pairs. Supports magnitude, Roberts, structure
    tensor and orientation; not Sobel or Laplacian, which need signs.
``"phase"``
    The same multiplexer with ``RZ`` on a data qubit left in ``|0>``: pure phase
    kickback, ``rho_xy = exp(i (theta_y - theta_x) / 2) / 4``. The address state
    stays pure, the coherence has unit modulus whatever the values, and
    ``arg rho_xy`` is the *signed* difference, linear in it near zero (the
    amplitude kind's ``1 - K`` is quadratic there). Settings ``XZ, YZ, ZX, ZY``
    give the four axial pairs; in a pure state the diagonals follow exactly from
    them, or are measured directly by adding ``XX, YY, XY, YX``. Supports every
    operator, including exact 3x3 Sobel and 8-neighbour Laplacian.

The data qubit is never measured. Circuits run on any sampler from
:mod:`tessa.backends` (or an IBM one); without a sampler the address statistics
are computed in closed form, optionally with multinomial shot noise, which is
fast enough for feature extraction over a dataset.

**Downstream.** :class:`EdgeFeatureExtractor` pools the maps into a fixed-length
vector for a classical or quantum classifier; :class:`AngleScaler` maps such a
vector onto ``[-pi, pi]``, the input range of the data re-uploading classifiers
of the Fourier Locking study (4 inputs, ``RX(w * x + b)``)::

    fx = EdgeFeatureExtractor(kind="phase", features=("magnitude",), grid=(2, 2))
    X = fx.transform(images)                      # (n, 4)
    X_pqc = AngleScaler().fit(X_train).transform(X)   # (n, 4) in [-pi, pi]
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import zip_longest

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .core.encode import _append_ops, _multiplexer_coeffs, _multiplexer_ops

__all__ = [
    "DEFAULT_SETTINGS",
    "KINDS",
    "AngleScaler",
    "EdgeFeatureExtractor",
    "EdgeMaps",
    "EdgePlan",
    "address_chains",
    "address_density_matrices",
    "edge_circuits",
    "edges_from_counts",
    "extract_edges",
    "gradient_magnitude",
    "laplacian",
    "orientation",
    "patch_blocks",
    "pool",
    "roberts",
    "saliency",
    "sobel",
    "stencil",
    "structure_tensor",
]

KINDS = ("amplitude", "phase")
#: Measurement settings per kind: character 0 is the basis of address ``a``
#: (bit 0, columns), character 1 that of address ``b`` (bit 1, rows).
DEFAULT_SETTINGS = {
    "amplitude": ("XX", "YY", "XZ", "ZX"),
    "phase": ("XZ", "YZ", "ZX", "ZY"),
}
_DIAGONAL_SETTINGS = ("XX", "YY", "XY", "YX")

# The six pixel pairs of a 2x2 patch, as (name, from config, to config); the
# difference reported is value(to) - value(from). x = dc + 2 dr.
_PAIRS = (
    ("h0", 0, 1),  # (0,0) -> (0,1)
    ("h1", 2, 3),  # (1,0) -> (1,1)
    ("v0", 0, 2),  # (0,0) -> (1,0)
    ("v1", 1, 3),  # (0,1) -> (1,1)
    ("d", 0, 3),  # (0,0) -> (1,1), main diagonal
    ("a", 1, 2),  # (0,1) -> (1,0), anti-diagonal: I(r+1, c) - I(r, c+1)
)

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.diag([1.0, -1.0]).astype(complex),
}
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
#: Rotation applied before a Z measurement to measure in each basis.
_BASIS_U = {
    "Z": np.eye(2, dtype=complex),
    "X": _H,
    "Y": _H @ np.diag([1, -1j]),  # S^dagger, then H
}


def _check_kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")
    return kind


def _check_settings(settings: Iterable[str]) -> tuple[str, ...]:
    out = tuple(s.upper() for s in settings)
    for s in out:
        if len(s) != 2 or any(c not in "XYZ" for c in s):
            raise ValueError(f"a setting is two characters from X, Y, Z; got {s!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"repeated setting in {out}")
    return out


# ----------------------------------------------------------------------
# Geometry: 2x2 patches
# ----------------------------------------------------------------------
def patch_blocks(shape: tuple[int, int], tilings: str | Sequence = "all") -> np.ndarray:
    """Top-left pixels ``(r0, c0)`` of the 2x2 patches, shape ``(n_blocks, 2)``.

    ``tilings``: ``"all"`` (every top-left pixel; the union of the four staggered
    tilings, so every horizontal, vertical and diagonal pixel pair is covered),
    ``"half"`` (the tilings at offsets ``(0, 0)`` and ``(1, 1)``), or an explicit
    list of ``(row_offset, col_offset)`` offsets in ``{0, 1}``.
    """
    rows, cols = shape
    if rows < 2 or cols < 2:
        raise ValueError(f"need an image of at least 2x2 pixels, got {shape}")
    if isinstance(tilings, str):
        offsets = {
            "all": ((0, 0), (0, 1), (1, 0), (1, 1)),
            "half": ((0, 0), (1, 1)),
        }.get(tilings)
        if offsets is None:
            raise ValueError(f"unknown tilings {tilings!r}; use 'all', 'half' or offsets")
    else:
        offsets = tuple((int(r), int(c)) for r, c in tilings)
    blocks = [
        (r0, c0)
        for orow, ocol in offsets
        for r0 in range(orow, rows - 1, 2)
        for c0 in range(ocol, cols - 1, 2)
    ]
    return np.array(sorted(set(blocks)), dtype=int).reshape(-1, 2)


def _patches(image: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """``(n_blocks, 4)`` patch values in configuration order ``x = dc + 2 dr``."""
    r, c = blocks[:, 0], blocks[:, 1]
    return np.stack(
        [image[r, c], image[r, c + 1], image[r + 1, c], image[r + 1, c + 1]], 1
    )


def _normalise(image, value_range) -> tuple[np.ndarray, tuple[float, float]]:
    img = np.asarray(image, dtype=float)
    if img.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {img.shape}")
    lo, hi = value_range if value_range is not None else (img.min(), img.max())
    lo, hi = float(lo), float(hi)
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0), (lo, hi)


def _check_span(kind: str, span: float) -> float:
    span = float(span)
    limit = np.pi if kind == "amplitude" else 2 * np.pi
    if not 0 < span <= limit:
        raise ValueError(
            f"span must lie in (0, {limit:.4f}] for kind {kind!r} (beyond it the "
            f"coherence no longer fixes the difference uniquely); got {span}"
        )
    return span


# ----------------------------------------------------------------------
# Address statistics: closed form, and from counts
# ----------------------------------------------------------------------
def address_density_matrices(theta: np.ndarray, kind: str) -> np.ndarray:
    """Exact ``(n, 4, 4)`` address density matrices of cells with angles ``theta``
    ``(n, 4)`` (data qubit traced out). Matrix index ``x = bit_a + 2 bit_b``."""
    _check_kind(kind)
    theta = np.asarray(theta, dtype=float)
    diff = theta[:, :, None] - theta[:, None, :]  # theta_x - theta_y
    if kind == "amplitude":
        return np.cos(diff / 2).astype(complex) / 4
    return np.exp(-0.5j * diff) / 4


def _setting_unitary(setting: str) -> np.ndarray:
    # Matrix index x = bit_a + 2 bit_b, so b is the high (left) Kronecker factor.
    return np.kron(_BASIS_U[setting[1]], _BASIS_U[setting[0]])


def _outcome_probabilities(rho: np.ndarray, settings: Sequence[str]) -> np.ndarray:
    """``(n, n_settings, 4)`` outcome probabilities, outcome ``o = bit_a + 2 bit_b``."""
    out = np.empty((rho.shape[0], len(settings), 4))
    for s, setting in enumerate(settings):
        u = _setting_unitary(setting)
        rotated = u @ rho @ u.conj().T
        out[:, s] = np.clip(np.real(np.einsum("nii->ni", rotated)), 0, None)
    return out / out.sum(-1, keepdims=True)


def _pauli_strings() -> list[str]:
    return [p + q for p in "IXYZ" for q in "IXYZ" if p + q != "II"]


def _measured_strings(settings: Sequence[str]) -> set[str]:
    out = set()
    for s in settings:
        for keep_a in (True, False):
            for keep_b in (True, False):
                if keep_a or keep_b:
                    out.add((s[0] if keep_a else "I") + (s[1] if keep_b else "I"))
    return out


def _density_from_outcomes(probs: np.ndarray, settings: Sequence[str]) -> np.ndarray:
    """Linear inversion: ``(n, 4, 4)`` address matrices from outcome frequencies.

    Each Pauli string's expectation is averaged over the settings that measure it;
    strings no setting measures are set to zero (exact for the amplitude kind's
    odd-``Y`` strings, which vanish since its matrix is real).
    """
    o = np.arange(4)
    sign = {"a": 1 - 2 * (o & 1), "b": 1 - 2 * (o >> 1)}
    n = probs.shape[0]
    rho = np.tile(np.eye(4, dtype=complex) / 4, (n, 1, 1))
    for string in _pauli_strings():
        vals = []
        for s, setting in enumerate(settings):
            if all(p == "I" or p == m for p, m in zip(string, setting, strict=True)):
                eig = np.ones(4)
                if string[0] != "I":
                    eig = eig * sign["a"]
                if string[1] != "I":
                    eig = eig * sign["b"]
                vals.append(probs[:, s] @ eig)
        if vals:
            expectation = np.mean(vals, axis=0)
            pauli = np.kron(_PAULI[string[1]], _PAULI[string[0]])
            rho += expectation[:, None, None] * pauli / 4
    return rho


def _pair_available(flip: int, kind: str, measured: set[str]) -> bool:
    """Whether the settings fix ``rho_{x, x ^ flip}`` (its real part, for amplitude)."""
    choices = [("XY" if (flip >> q) & 1 else "IZ") for q in (0, 1)]
    needed = [p + q for p in choices[0] for q in choices[1]]
    if kind == "amplitude":
        needed = [s for s in needed if s.count("Y") % 2 == 0]
    return all(s in measured for s in needed)


# ----------------------------------------------------------------------
# Edge maps
# ----------------------------------------------------------------------
@dataclass
class EdgeMaps:
    """Pixel-pair differences of an image, measured from address coherences.

    ``h`` ``(R, C-1)``: ``I[r, c+1] - I[r, c]``; ``v`` ``(R-1, C)``:
    ``I[r+1, c] - I[r, c]``; ``d`` ``(R-1, C-1)``: ``I[r+1, c+1] - I[r, c]``;
    ``a`` ``(R-1, C-1)``: ``I[r+1, c] - I[r, c+1]``. In the image's own units.
    Signed for the phase kind, ``|.|`` for the amplitude kind (``signed``). NaN
    where no measured block covers the pair. ``coherence`` holds the same maps as
    the measured coherence: ``K = 4 Re rho`` (the paper's ``K``, edge strength
    ``1 - K``) for amplitude, the visibility ``|4 rho|`` for phase (1 when
    noiseless; lower under noise or shot noise).
    """

    h: np.ndarray
    v: np.ndarray
    d: np.ndarray
    a: np.ndarray
    kind: str
    signed: bool
    shape: tuple[int, int]
    coherence: dict[str, np.ndarray] = field(default_factory=dict)
    #: Whether the diagonals were measured (True) or, for the phase kind,
    #: composed from the axial pairs of the same block (False).
    diagonals_measured: bool = True

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"h": self.h, "v": self.v, "d": self.d, "a": self.a}


def _assemble(
    shape, blocks, diffs: dict[str, np.ndarray], coh: dict[str, np.ndarray]
) -> tuple[dict, dict]:
    """Average per-block pair estimates into the four direction maps."""
    rows, cols = shape
    sizes = {"h": (rows, cols - 1), "v": (rows - 1, cols), "d": (rows - 1, cols - 1)}
    sizes["a"] = sizes["d"]
    r0, c0 = blocks[:, 0], blocks[:, 1]
    where = {
        "h0": ("h", r0, c0),
        "h1": ("h", r0 + 1, c0),
        "v0": ("v", r0, c0),
        "v1": ("v", r0, c0 + 1),
        "d": ("d", r0, c0),
        "a": ("a", r0, c0),
    }
    out, out_coh = {}, {}
    for name, (target, rr, cc) in where.items():
        if target not in out:
            for store in (out, out_coh):
                store[target] = [np.zeros(sizes[target]), np.zeros(sizes[target])]
        for store, src in ((out, diffs), (out_coh, coh)):
            vals = src[name]
            ok = np.isfinite(vals)
            np.add.at(store[target][0], (rr[ok], cc[ok]), vals[ok])
            np.add.at(store[target][1], (rr[ok], cc[ok]), 1)
    with np.errstate(invalid="ignore"):
        maps = {k: s / n for k, (s, n) in out.items()}
        cmaps = {k: s / n for k, (s, n) in out_coh.items()}
    for k in maps:
        maps[k][out[k][1] == 0] = np.nan
        cmaps[k][out_coh[k][1] == 0] = np.nan
    return maps, cmaps


def _maps_from_density(rho, blocks, shape, kind, settings, span, value_range) -> EdgeMaps:
    measured = _measured_strings(settings)
    scale = (value_range[1] - value_range[0]) / span
    diffs, coh = {}, {}
    for name, x, y in _PAIRS:
        z = 4 * rho[:, x, y]
        if not _pair_available(x ^ y, kind, measured):
            diffs[name] = coh[name] = np.full(len(blocks), np.nan)
            continue
        if kind == "amplitude":
            k = np.real(z)
            coh[name] = k
            diffs[name] = 2 * np.arccos(np.clip(k, -1, 1)) * scale
        else:
            coh[name] = np.abs(z)
            diffs[name] = 2 * np.angle(z) * scale
    diagonals_measured = np.isfinite(diffs["d"]).any() or len(blocks) == 0
    if kind == "phase" and not diagonals_measured:
        # Pure address state: the diagonal phases are sums of the axial ones.
        h0, h1, v0, v1 = (diffs[k] for k in ("h0", "h1", "v0", "v1"))
        diffs["d"] = ((h0 + v1) + (v0 + h1)) / 2
        diffs["a"] = ((v0 - h0) + (v1 - h1)) / 2
        coh["d"] = coh["a"] = np.full(len(blocks), np.nan)
    maps, cmaps = _assemble(shape, blocks, diffs, coh)
    return EdgeMaps(
        **maps,
        kind=kind,
        signed=kind == "phase",
        shape=tuple(shape),
        coherence=cmaps,
        diagonals_measured=bool(diagonals_measured),
    )


def extract_edges(
    image,
    *,
    kind: str = "phase",
    sampler=None,
    shots: int | None = None,
    settings: Sequence[str] | None = None,
    tilings: str | Sequence = "all",
    value_range=None,
    span: float = np.pi,
    seed: int | None = None,
    chains: Sequence[tuple[int, int, int]] | None = None,
    optimization_level: int = 1,
) -> EdgeMaps:
    """Edge maps of ``image`` from address-qubit measurements only.

    Without ``sampler`` the address statistics are exact (``shots=None``) or
    multinomially sampled (``shots`` per block and setting, generator ``seed``).
    With a ``sampler`` the cells are laid on disjoint ``a - d - b`` chains of its
    device (:func:`address_chains`, or pass ``chains``), run ``shots`` times
    (default 4096) per circuit and estimated from the counts.

    ``value_range`` ``(lo, hi)`` maps onto angles ``[0, span]`` (default: the
    image's own min/max; pass a fixed range when images must share a scale);
    differences come back in the image's units. ``settings`` default to
    :data:`DEFAULT_SETTINGS` for ``kind``; for the phase kind add
    ``"XX", "YY", "XY", "YX"`` to measure the diagonals instead of composing them.
    """
    kind = _check_kind(kind)
    span = _check_span(kind, span)
    settings = _check_settings(settings or DEFAULT_SETTINGS[kind])
    x01, rng_ = _normalise(image, value_range)
    blocks = patch_blocks(x01.shape, tilings)
    if sampler is None:
        theta = span * _patches(x01, blocks)
        rho = address_density_matrices(theta, kind)
        if shots is not None:
            probs = _outcome_probabilities(rho, settings)
            gen = np.random.default_rng(seed)
            probs = gen.multinomial(int(shots), probs) / int(shots)
            rho = _density_from_outcomes(probs, settings)
        return _maps_from_density(rho, blocks, x01.shape, kind, settings, span, rng_)

    from .codec import _run

    if chains is None:
        chains = address_chains(sampler)
    circuits, plan = edge_circuits(
        image,
        chains,
        kind=kind,
        settings=settings,
        tilings=tilings,
        value_range=rng_,
        span=span,
    )
    layout = list(range(circuits[0].num_qubits))
    counts = _run(
        sampler,
        [(qc, layout, ()) for qc in circuits],
        shots or 4096,
        optimization_level,
    )
    return edges_from_counts(counts, plan)


# ----------------------------------------------------------------------
# Circuits for a device
# ----------------------------------------------------------------------
def address_chains(
    sampler_or_edges, n_qubits: int | None = None, errors: dict | None = None
) -> list[tuple[int, int, int]]:
    """Disjoint ``(a, d, b)`` qubit chains on a coupling graph: one cell each.

    ``sampler_or_edges`` is a sampler, a backend, or an edge list. Greedy: data
    qubits in order of the summed error of their two best couplers (``errors``
    maps an edge ``(p, q)`` to its error; without it, qubit order), each taking
    its two best unused neighbours. Chains share no qubit, so their cells run in
    one circuit without touching each other.
    """
    if isinstance(sampler_or_edges, list | tuple | set):
        edges = [tuple(e) for e in sampler_or_edges]
    else:
        from .backends.base import device_of

        device = device_of(sampler_or_edges)
        edges = [tuple(e) for e in device.coupling_map.get_edges()]
        n_qubits = n_qubits or device.num_qubits
    adj: dict[int, set[int]] = {}
    for p, q in edges:
        if p == q:
            continue
        adj.setdefault(p, set()).add(q)
        adj.setdefault(q, set()).add(p)

    def err(p, q) -> float:
        if not errors:
            return 0.0
        return float(errors.get((p, q), errors.get((q, p), 1.0)))

    def best_two(d, used):
        nb = sorted((q for q in adj[d] if q not in used), key=lambda q: (err(d, q), q))
        return nb[:2]

    order = sorted(adj, key=lambda d: (sum(err(d, q) for q in best_two(d, set())), d))
    used: set[int] = set()
    chains = []
    for d in order:
        if d in used:
            continue
        nb = best_two(d, used | {d})
        if len(nb) < 2:
            continue
        a, b = nb
        chains.append((a, d, b))
        used.update((a, d, b))
    return chains


@dataclass(frozen=True)
class EdgePlan:
    """What :func:`edges_from_counts` needs to read the counts of :func:`edge_circuits`.

    ``circuits[i]`` measures ``setting_of[i]`` on the blocks ``batches[i]``
    (indices into ``blocks``); the ``k``-th block of a batch writes address ``a``
    to clbit ``2k`` and ``b`` to clbit ``2k + 1``.
    """

    shape: tuple[int, int]
    kind: str
    settings: tuple[str, ...]
    span: float
    value_range: tuple[float, float]
    blocks: np.ndarray
    setting_of: tuple[str, ...]
    batches: tuple[tuple[int, ...], ...]
    chains: tuple[tuple[int, int, int], ...]

    @property
    def n_circuits(self) -> int:
        return len(self.batches)


def _rotate_and_measure(qc: QuantumCircuit, qubit: int, basis: str, clbit) -> None:
    if basis == "X":
        qc.h(qubit)
    elif basis == "Y":
        qc.sdg(qubit)
        qc.h(qubit)
    qc.measure(qubit, clbit)


def edge_circuits(
    image,
    chains: Sequence[tuple[int, int, int]],
    *,
    kind: str = "phase",
    settings: Sequence[str] | None = None,
    tilings: str | Sequence = "all",
    value_range=None,
    span: float = np.pi,
    n_qubits: int | None = None,
) -> tuple[list[QuantumCircuit], EdgePlan]:
    """Address-only measurement circuits for ``image`` on the given cell chains.

    One circuit per setting and batch of ``len(chains)`` blocks; each block is a
    Tessa multiplexer (``RY`` for amplitude, ``RZ`` on ``|0>`` for phase) on its
    chain's data qubit, controlled by its two address qubits, followed by the
    setting's basis change and a measurement **of the two address qubits only**.
    Qubit indices are the device's own: run with the identity layout. Returns the
    circuits and the :class:`EdgePlan` to decode their counts.
    """
    kind = _check_kind(kind)
    span = _check_span(kind, span)
    settings = _check_settings(settings or DEFAULT_SETTINGS[kind])
    chains = tuple(tuple(int(q) for q in ch) for ch in chains)
    if not chains:
        raise ValueError("no a-d-b chains to place cells on")
    x01, rng_ = _normalise(image, value_range)
    blocks = patch_blocks(x01.shape, tilings)
    theta = span * _patches(x01, blocks)
    width = n_qubits or 1 + max(q for ch in chains for q in ch)
    gate = "ry" if kind == "amplitude" else "rz"

    circuits, setting_of, batches = [], [], []
    for start in range(0, len(blocks), len(chains)):
        batch = tuple(range(start, min(start + len(chains), len(blocks))))
        for setting in settings:
            qc = QuantumCircuit(QuantumRegister(width, "q"))
            creg = ClassicalRegister(2 * len(batch), "meas")
            qc.add_register(creg)
            ops = []
            for k, blk in enumerate(batch):
                a, d, b = chains[k]
                qc.h([a, b])
                coeffs = _multiplexer_coeffs(theta[blk], 0.0)
                ops.append(_multiplexer_ops(coeffs, (a, b), d, gate))
            for layer in zip_longest(*ops):  # interleave the cells gate by gate
                _append_ops(qc, [op for op in layer if op is not None])
            for k, _ in enumerate(batch):
                a, _, b = chains[k]
                _rotate_and_measure(qc, a, setting[0], creg[2 * k])
                _rotate_and_measure(qc, b, setting[1], creg[2 * k + 1])
            circuits.append(qc)
            setting_of.append(setting)
            batches.append(batch)
    plan = EdgePlan(
        shape=x01.shape,
        kind=kind,
        settings=settings,
        span=span,
        value_range=rng_,
        blocks=blocks,
        setting_of=tuple(setting_of),
        batches=tuple(batches),
        chains=chains,
    )
    return circuits, plan


def _bits(counts: dict[str, int], n_bits: int) -> tuple[np.ndarray, np.ndarray]:
    keys = [k.replace(" ", "") for k in counts]
    w = np.array(list(counts.values()), dtype=float)
    raw = np.frombuffer("".join(keys).encode(), np.uint8).reshape(len(keys), -1) - 48
    return raw[:, ::-1][:, :n_bits], w  # column i = clbit i


def edges_from_counts(counts: Sequence[dict[str, int]], plan: EdgePlan) -> EdgeMaps:
    """:class:`EdgeMaps` from the counts of the circuits of :func:`edge_circuits`
    (same order). Only address bits are read; nothing else was measured."""
    if len(counts) != plan.n_circuits:
        raise ValueError(f"expected {plan.n_circuits} count dicts, got {len(counts)}")
    s_index = {s: i for i, s in enumerate(plan.settings)}
    probs = np.full((len(plan.blocks), len(plan.settings), 4), np.nan)
    for c, setting, batch in zip(counts, plan.setting_of, plan.batches, strict=True):
        bits, w = _bits(c, 2 * len(batch))
        for k, blk in enumerate(batch):
            outcome = bits[:, 2 * k] + 2 * bits[:, 2 * k + 1]
            hist = np.bincount(outcome, weights=w, minlength=4)
            probs[blk, s_index[setting]] = hist / hist.sum()
    rho = _density_from_outcomes(probs, plan.settings)
    return _maps_from_density(
        rho,
        plan.blocks,
        plan.shape,
        plan.kind,
        plan.settings,
        plan.span,
        plan.value_range,
    )


# ----------------------------------------------------------------------
# Operators on the maps
# ----------------------------------------------------------------------
def _need_signed(maps: EdgeMaps, what: str) -> None:
    if not maps.signed:
        raise ValueError(
            f"{what} needs signed differences; the amplitude kind's coherences are "
            "real and give only |difference|. Extract with kind='phase', or use "
            "gradient_magnitude / roberts / structure_tensor / orientation."
        )


def _need_diagonals(maps: EdgeMaps, what: str) -> None:
    if not np.isfinite(maps.d).any():
        raise ValueError(
            f"{what} needs the diagonal pairs; measure them (amplitude: settings "
            "XX and YY) or use the phase kind"
        )


def structure_tensor(maps: EdgeMaps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(Jxx, Jyy, Jxy)`` per 2x2 patch, on the ``(R-1, C-1)`` grid of patch
    centres (``x`` to the right, ``y`` down): ``Jxx`` the mean squared horizontal
    difference, ``Jyy`` the vertical one, and ``Jxy = (d**2 - a**2) / 4``, which
    only the diagonals give (``d = gx + gy``, ``a = gy - gx``). Sign-free, so it
    works for both kinds."""
    jxx = (maps.h[:-1, :] ** 2 + maps.h[1:, :] ** 2) / 2
    jyy = (maps.v[:, :-1] ** 2 + maps.v[:, 1:] ** 2) / 2
    jxy = (maps.d**2 - maps.a**2) / 4
    return jxx, jyy, jxy


def gradient_magnitude(maps: EdgeMaps) -> np.ndarray:
    """Isotropic 8-neighbour gradient magnitude per 2x2 patch, ``(R-1, C-1)``.

    Averages the axial estimate ``Jxx + Jyy`` with the diagonal one
    ``(d**2 + a**2) / 2``; both equal ``|grad I|**2`` on a linear ramp. Falls back
    to the axial estimate where the diagonals are missing.
    """
    jxx, jyy, _ = structure_tensor(maps)
    axial = jxx + jyy
    diagonal = (maps.d**2 + maps.a**2) / 2
    both = np.where(np.isfinite(diagonal), (axial + diagonal) / 2, axial)
    return np.sqrt(both)


def orientation(maps: EdgeMaps) -> np.ndarray:
    """Gradient orientation in ``(-pi/2, pi/2]`` (mod pi; ``x`` right, ``y`` down)
    from the structure tensor. Needs the diagonals: without ``Jxy`` a 45 degree
    and a 135 degree edge look the same."""
    _need_diagonals(maps, "orientation")
    jxx, jyy, jxy = structure_tensor(maps)
    return 0.5 * np.arctan2(2 * jxy, jxx - jyy)


def roberts(maps: EdgeMaps) -> np.ndarray:
    """Roberts cross magnitude ``sqrt(d**2 + a**2)``, ``(R-1, C-1)``: the two
    diagonal pairs of each patch. Sign-free."""
    _need_diagonals(maps, "roberts")
    return np.sqrt(maps.d**2 + maps.a**2)


def stencil(maps: EdgeMaps, kernel) -> np.ndarray:
    """Apply a zero-sum 3x3 ``kernel`` (correlation, ``kernel[1 + dr, 1 + dc]``)
    on the interior ``(R-2, C-2)``, from the eight signed centre-to-neighbour
    differences: ``sum_n kernel_n (I_n - I_c)``. Needs the phase kind."""
    _need_signed(maps, "a 3x3 stencil")
    k = np.asarray(kernel, dtype=float)
    if k.shape != (3, 3):
        raise ValueError(f"kernel must be 3x3, got {k.shape}")
    if not np.isclose(k.sum(), 0):
        raise ValueError("kernel must sum to zero: differences carry no absolute level")
    h, v, d, a = maps.h, maps.v, maps.d, maps.a
    neighbour = {  # (dr, dc) -> I[r+dr, c+dc] - I[r, c] on the interior
        (0, 1): h[1:-1, 1:],
        (0, -1): -h[1:-1, :-1],
        (1, 0): v[1:, 1:-1],
        (-1, 0): -v[:-1, 1:-1],
        (1, 1): d[1:, 1:],
        (-1, -1): -d[:-1, :-1],
        (1, -1): a[1:, :-1],
        (-1, 1): -a[:-1, 1:],
    }
    out = np.zeros((maps.shape[0] - 2, maps.shape[1] - 2))
    for (dr, dc), diff in neighbour.items():
        w = k[1 + dr, 1 + dc]
        if w:
            out = out + w * diff
    return out


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
SOBEL_Y = SOBEL_X.T
LAPLACIAN_8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=float)
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)


def sobel(maps: EdgeMaps) -> tuple[np.ndarray, np.ndarray]:
    """``(Gx, Gy)``: the 3x3 Sobel responses on the interior, exact from the
    eight signed neighbour differences (the corners are the diagonal pairs)."""
    return stencil(maps, SOBEL_X), stencil(maps, SOBEL_Y)


def laplacian(maps: EdgeMaps, neighbours: int = 8) -> np.ndarray:
    """Discrete Laplacian on the interior: ``sum_n (I_n - I_c)`` over the 8 (or
    4) neighbours."""
    if neighbours not in (4, 8):
        raise ValueError("neighbours must be 4 or 8")
    return stencil(maps, LAPLACIAN_8 if neighbours == 8 else LAPLACIAN_4)


def saliency(maps: EdgeMaps, keep: float | None = None) -> np.ndarray:
    """Gradient magnitude scaled to ``[0, 1]``; with ``keep`` in ``(0, 1]``, only
    that top fraction of patches is kept and the rest set to 0 (a sparse map)."""
    g = gradient_magnitude(maps)
    top = np.nanmax(g) if np.isfinite(g).any() else 0.0
    s = np.nan_to_num(g / top if top > 0 else np.zeros_like(g))
    if keep is not None:
        if not 0 < keep <= 1:
            raise ValueError("keep must lie in (0, 1]")
        s = np.where(s >= np.quantile(s, 1 - keep), s, 0.0)
    return s


# ----------------------------------------------------------------------
# First layer for downstream models
# ----------------------------------------------------------------------
def pool(feature_map: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Mean of ``feature_map`` over a ``grid`` of near-equal cells (NaN ignored),
    flattened row-major."""
    out = []
    for rows in np.array_split(np.arange(feature_map.shape[0]), grid[0]):
        for cols in np.array_split(np.arange(feature_map.shape[1]), grid[1]):
            cell = feature_map[np.ix_(rows, cols)]
            out.append(np.nanmean(cell) if np.isfinite(cell).any() else 0.0)
    return np.asarray(out)


def _feature_maps(maps: EdgeMaps, name: str) -> list[np.ndarray]:
    if name == "magnitude":
        return [gradient_magnitude(maps)]
    if name == "roberts":
        return [roberts(maps)]
    if name == "orientation":
        # Doubled-angle unit vector weighted by magnitude: pools without wrap-around.
        phi, g = orientation(maps), gradient_magnitude(maps)
        return [g * np.cos(2 * phi), g * np.sin(2 * phi)]
    if name == "sobel":
        gx, gy = sobel(maps)
        return [np.hypot(gx, gy)]
    if name == "laplacian":
        return [np.abs(laplacian(maps))]
    raise ValueError(
        f"unknown feature {name!r}; choose from magnitude, roberts, orientation, "
        "sobel, laplacian"
    )


class EdgeFeatureExtractor:
    """Quantum-native first layer: image -> address-only edge maps -> pooled vector.

    ``features`` (each pooled on ``grid``): ``"magnitude"``, ``"roberts"``,
    ``"orientation"`` (two channels), and, for the phase kind, ``"sobel"`` and
    ``"laplacian"``. The remaining arguments go to :func:`extract_edges`;
    ``value_range`` defaults to ``(0, 1)`` so every image shares one scale.
    """

    def __init__(
        self,
        kind: str = "phase",
        features: Sequence[str] = ("magnitude",),
        grid: tuple[int, int] = (2, 2),
        *,
        value_range=(0.0, 1.0),
        shots: int | None = None,
        sampler=None,
        seed: int | None = None,
        **extract_kw,
    ) -> None:
        self.kind = _check_kind(kind)
        self.features = tuple(features)
        self.grid = tuple(grid)
        self.value_range = value_range
        self.shots = shots
        self.sampler = sampler
        self.rng = np.random.default_rng(seed)
        self.extract_kw = extract_kw

    def maps(self, image) -> EdgeMaps:
        seed = int(self.rng.integers(2**63)) if self.shots is not None else None
        return extract_edges(
            image,
            kind=self.kind,
            sampler=self.sampler,
            shots=self.shots,
            value_range=self.value_range,
            seed=seed,
            **self.extract_kw,
        )

    def feature_names(self) -> list[str]:
        names = []
        for f in self.features:
            channels = (
                ["orientation_cos", "orientation_sin"] if f == "orientation" else [f]
            )
            for ch in channels:
                names += [f"{ch}[{i}]" for i in range(self.grid[0] * self.grid[1])]
        return names

    def transform_one(self, image) -> np.ndarray:
        m = self.maps(image)
        return np.concatenate(
            [pool(fm, self.grid) for f in self.features for fm in _feature_maps(m, f)]
        )

    def transform(self, images) -> np.ndarray:
        """``(n_images, n_features)`` feature matrix."""
        return np.stack([self.transform_one(im) for im in images])

    __call__ = transform


class AngleScaler:
    """Per-column affine map of features onto ``[lo, hi]`` (default ``[-pi, pi]``,
    the input range of the Fourier Locking DRU classifiers), fitted on training
    data; values outside the fitted range are clipped."""

    def __init__(self, lo: float = -np.pi, hi: float = np.pi) -> None:
        self.lo, self.hi = float(lo), float(hi)
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None

    def fit(self, X) -> AngleScaler:
        X = np.asarray(X, dtype=float)
        self.min_, self.max_ = X.min(0), X.max(0)
        return self

    def transform(self, X) -> np.ndarray:
        if self.min_ is None:
            raise ValueError("call fit first")
        X = np.asarray(X, dtype=float)
        span = np.where(self.max_ > self.min_, self.max_ - self.min_, 1.0)
        u = np.clip((X - self.min_) / span, 0.0, 1.0)
        return self.lo + (self.hi - self.lo) * u

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)
