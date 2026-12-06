"""Readout-free first layer: encode -> measure address qubits -> edge features.

Three parts, all offline (no IBM account):

1. QCAT (28x28): Sobel, Laplacian, gradient magnitude and orientation measured from
   address-qubit coherences only (phase cells, finite shots), against the same
   operators computed classically on the pixels. Writes a figure.
2. Why the diagonals matter: stripes at 45 vs 135 degrees have identical
   horizontal and vertical pair maps. A nearest-centroid classifier on features
   without the diagonals is at chance; with them it separates the classes.
3. Fourier Locking as a consumer: the same task through the 4-qubit DRU-PQC of the
   Fourier Locking study (RX(w x + b) re-uploading + StronglyEntanglingLayers,
   Linear(4, 2) head), fed 4 edge features scaled to [-pi, pi]. Needs ``torch`` and
   ``pennylane``; skipped without them.

Usage, from the repository checkout::

    python examples/edge_first_layer.py [--out figures/edges] [--shots 1024]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from tessa import data_path, square_lattice_edges
from tessa.edges import (
    LAPLACIAN_8,
    SOBEL_X,
    SOBEL_Y,
    AngleScaler,
    EdgeFeatureExtractor,
    address_chains,
    edge_circuits,
    extract_edges,
    gradient_magnitude,
    laplacian,
    orientation,
    sobel,
)


def correlate3(img, k):
    rows, cols = img.shape
    out = np.zeros((rows - 2, cols - 2))
    for dr in range(3):
        for dc in range(3):
            out += k[dr, dc] * img[dr : rows - 2 + dr, dc : cols - 2 + dc]
    return out


def qcat_figure(shots: int, out: Path) -> None:
    img = np.asarray(Image.open(data_path("images/qcat/qcat28.png")).convert("L")) / 255.0
    m = extract_edges(img, kind="phase", shots=shots, value_range=(0, 1), seed=0)
    gx, gy = sobel(m)
    sob_q, sob_c = (
        np.hypot(gx, gy),
        np.hypot(correlate3(img, SOBEL_X), correlate3(img, SOBEL_Y)),
    )
    lap_q, lap_c = laplacian(m), correlate3(img, LAPLACIAN_8)
    amp = extract_edges(img, kind="amplitude", shots=shots, value_range=(0, 1), seed=0)
    exact = extract_edges(img, kind="phase", value_range=(0, 1))

    def stats(a, b):
        return np.abs(a - b).mean(), np.corrcoef(a.ravel(), b.ravel())[0, 1]

    lines = {
        "Sobel |G|": stats(sob_q, sob_c),
        "Laplacian": stats(lap_q, lap_c),
        "|grad| phase": stats(gradient_magnitude(m), gradient_magnitude(exact)),
        "|grad| amplitude": stats(gradient_magnitude(amp), gradient_magnitude(exact)),
    }
    print(f"QCAT 28x28, {shots} shots per block and setting (address qubits only):")
    for k, (mae, rho) in lines.items():
        print(f"  {k:18s} MAE {mae:.4f}  rho {rho:.3f}")

    # Hardware footprint on a 120-qubit square lattice (ibm_phoenix-sized).
    edges, _ = square_lattice_edges(10, 12)
    chains = address_chains(edges)
    circuits, plan = edge_circuits(img, chains, kind="phase")
    print(
        f"  on a 10x12 square lattice: {len(chains)} cells per circuit, "
        f"{len(plan.blocks)} patches, {plan.n_circuits} circuits "
        f"({len(plan.settings)} settings), {circuits[0].num_clbits} measured qubits "
        "per circuit, all of them address qubits"
    )

    panels = [
        ("input", img, "gray"),
        ("Sobel |G|, classical", sob_c, "magma"),
        ("Sobel |G|, address-only", sob_q, "magma"),
        ("Laplacian, classical", lap_c, "RdBu_r"),
        ("Laplacian, address-only", lap_q, "RdBu_r"),
        ("orientation (address-only)", orientation(m), "twilight"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 2.9), layout="constrained")
    for ax, (title, a, cmap) in zip(axes, panels, strict=True):
        if cmap == "RdBu_r":
            lim = np.abs(lap_c).max()
            ax.imshow(a, cmap=cmap, vmin=-lim, vmax=lim, interpolation="nearest")
        else:
            ax.imshow(a, cmap=cmap, interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Readout-free edges of QCAT, phase cells, {shots} shots", fontsize=9)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "qcat_edges.png", dpi=150)
    print(f"  wrote {out / 'qcat_edges.png'}")


def stripes(n: int, size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Noisy sinusoidal stripes at 45 (label 0) or 135 (label 1) degrees."""
    rng = np.random.default_rng(seed)
    r, c = np.mgrid[0:size, 0:size]
    X, y = [], []
    for i in range(n):
        label = i % 2
        u = (r + c) if label == 0 else (r - c)
        freq = rng.uniform(0.25, 0.6)
        img = 0.5 + 0.4 * np.sin(freq * u + rng.uniform(0, 2 * np.pi))
        X.append(np.clip(img + 0.05 * rng.normal(size=img.shape), 0, 1))
        y.append(label)
    return np.array(X), np.array(y)


def nearest_centroid(Xtr, ytr, Xte, yte) -> float:
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    cents = np.stack([Xtr[ytr == k].mean(0) for k in (0, 1)])
    pred = np.argmin(((Xte[:, None] - cents) ** 2).sum(-1), 1)
    return float((pred == yte).mean())


def diagonals_demo(shots: int) -> tuple:
    Xtr_img, ytr = stripes(200, 8, seed=1)
    Xte_img, yte = stripes(200, 8, seed=2)
    axial = EdgeFeatureExtractor(
        kind="phase", features=("magnitude",), grid=(2, 2), shots=shots, seed=0
    )
    full = EdgeFeatureExtractor(
        kind="phase",
        features=("magnitude", "orientation"),
        grid=(1, 1),
        shots=shots,
        seed=0,
    )

    def axial_only(fx, imgs):  # |h|, |v| pooled: what a pair map without diagonals gives
        out = []
        for im in imgs:
            m = fx.maps(im)
            out.append([np.nanmean(np.abs(m.h)), np.nanmean(np.abs(m.v))])
        return np.array(out)

    acc_axial = nearest_centroid(
        axial_only(axial, Xtr_img), ytr, axial_only(axial, Xte_img), yte
    )
    Ftr, Fte = full.transform(Xtr_img), full.transform(Xte_img)
    acc_full = nearest_centroid(Ftr, ytr, Fte, yte)
    print("45 vs 135 degree stripes, nearest centroid on address-only features:")
    print(f"  horizontal + vertical pairs only: {acc_axial:.2f}")
    print(f"  with diagonal pairs (orientation): {acc_full:.2f}")
    return Xtr_img, ytr, Xte_img, yte


def fourier_locking_demo(Xtr_img, ytr, Xte_img, yte, shots: int) -> None:
    try:
        import pennylane as qml
        import torch
        from torch import nn
    except ImportError:
        print("Fourier Locking consumer: skipped (needs torch and pennylane)")
        return

    fx = EdgeFeatureExtractor(
        kind="phase",
        features=("magnitude", "orientation", "laplacian"),
        grid=(1, 1),
        shots=shots,
        seed=0,
    )
    scaler = AngleScaler()  # the DRU-PQC samples inputs on [-pi, pi]
    Xtr = torch.tensor(scaler.fit_transform(fx.transform(Xtr_img)), dtype=torch.float32)
    Xte = torch.tensor(scaler.transform(fx.transform(Xte_img)), dtype=torch.float32)
    ytr_t, yte_t = torch.tensor(ytr), torch.tensor(yte)

    n_qubits, n_layers = 4, 2
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def qc(inputs, weights):
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RX(
                    weights[layer, i, 0] * inputs[:, i] + weights[layer, i, 1], wires=i
                )
            qml.StronglyEntanglingLayers(
                weights[layer : layer + 1, :, 2:5], wires=range(4)
            )
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    torch.manual_seed(0)
    model = nn.Sequential(
        qml.qnn.TorchLayer(qc, {"weights": (n_layers, n_qubits, 5)}), nn.Linear(4, 2)
    )
    # Encoding weights start at w = 1, b = 0 (low-frequency start). TorchLayer's
    # default draws w uniform on [0, 2 pi): a high-frequency start that Fourier-locks
    # (5 seeds: 0.67 mean test accuracy vs 1.00 with this init).
    with torch.no_grad():
        model[0].weights[:, :, 0] = 1.0
        model[0].weights[:, :, 1] = 0.0
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(60):
        for idx in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(model(Xtr[idx]), ytr_t[idx]).backward()
            opt.step()
    with torch.no_grad():
        acc = (model(Xte).argmax(1) == yte_t).float().mean().item()
    print(
        "Fourier Locking consumer (4-qubit DRU-PQC, 50 params, inputs = "
        f"{fx.feature_names()}): test accuracy {acc:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("figures/edges"))
    parser.add_argument("--shots", type=int, default=1024)
    args = parser.parse_args()
    qcat_figure(args.shots, args.out)
    data = diagonals_demo(args.shots)
    fourier_locking_demo(*data, shots=args.shots)


if __name__ == "__main__":
    main()
