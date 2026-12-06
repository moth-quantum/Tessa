"""MNIST benchmark: readout-free Tessa edge features + Fourier Locking classifier.

Question: do address-only edge features (``tessa.edges``, phase cells, finite shots),
fed to the Fourier Locking DRU-PQC, beat classical models with the same parameter
count on (a) raw pixels and (b) classical Sobel/Laplacian features?

Design (see README.md next to this file):

* Images: MNIST, centre 20x20 crop, area-downsampled to 16x16, values in [0, 1].
* Tasks: 3 vs 5 (hard binary), 0 vs 1 (easy binary), all 10 digits.
* Feature sets, each ``d`` = 4 or 8 numbers per image (``d`` = qubits of the PQC):

  - ``q_edges``   Tessa phase-cell edge maps from address qubits, ``shots`` per cell
                  and setting: |grad|, |grad| cos 2phi, |grad| sin 2phi, |Laplacian|,
                  mean-pooled on the whole image (d=4) or top/bottom halves (d=8).
  - ``c_sobel``   the same four channels computed classically on the pixels
                  (3x3 Sobel, 8-neighbour Laplacian), same pooling.
  - ``pixels``    the image average-pooled to 2x2 (d=4) or 4x2 (d=8).
  - ``pca``       first ``d`` principal components of the 256 pixels (fit on train).

* Classifiers on every feature set:

  - ``pqc``  4/8-qubit DRU-PQC of the Fourier Locking study: 2 layers of
             RX(w x + b) re-uploading + StronglyEntanglingLayers, PauliZ readout,
             Linear(n, C) head; encoding weights start at w=1, b=0.
  - ``mlp``  1 hidden layer (tanh), width chosen to match the PQC's parameter count.
  - ``logreg`` multinomial logistic regression (fewer parameters, for reference).

  plus ``logreg`` on all 256 pixels as an unconstrained reference.

* 5 seeds: each seed redraws the train/test subsample, the shot noise and the inits.

The PQC is simulated by a small exact batched statevector simulator in torch
(checked against PennyLane by ``--check``), so the benchmark runs on a laptop CPU.

Usage::

    python benchmarks/mnist_edges/run.py --data ~/data/mnist --out benchmarks/mnist_edges
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from tessa import square_lattice_edges
from tessa.edges import (
    AngleScaler,
    EdgeFeatureExtractor,
    address_chains,
    edge_circuits,
    pool,
)

torch.set_num_threads(4)

MNIST = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
TASKS = {"3v5": (3, 5), "0v1": (0, 1), "10class": tuple(range(10))}


# ----------------------------------------------------------------------------- data
def load_mnist(root: Path) -> dict[str, np.ndarray]:
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, md5 in MNIST.items():
        path = root / name
        if not path.exists():
            urllib.request.urlretrieve(MIRROR + name, path)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise RuntimeError(f"bad checksum for {path}")
        raw = gzip.decompress(path.read_bytes())
        if "images" in name:
            arr = np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28)
        else:
            arr = np.frombuffer(raw, np.uint8, offset=8)
        out[name.split("-")[0] + ("_x" if "images" in name else "_y")] = arr
    return out


def downsample(imgs: np.ndarray, size: int) -> np.ndarray:
    """Centre 20x20 crop (where MNIST digits live), then area-average to size."""
    x = imgs[:, 4:24, 4:24].astype(np.float64) / 255.0
    # exact area resampling 20 -> size via a fractional-overlap matrix
    edges = np.linspace(0, 20, size + 1)
    A = np.zeros((size, 20))
    for i in range(size):
        for j in range(20):
            A[i, j] = max(0.0, min(edges[i + 1], j + 1) - max(edges[i], j))
    A /= A.sum(1, keepdims=True)
    return np.einsum("ij,njk,lk->nil", A, x, A)


def subsample(x, y, classes, n, rng):
    idx = np.flatnonzero(np.isin(y, classes))
    idx = rng.choice(idx, size=min(n, len(idx)), replace=False)
    lab = np.searchsorted(np.array(classes), y[idx])
    return x[idx], lab


# ------------------------------------------------------------------------- features
CHANNELS = ("magnitude", "orientation", "laplacian")  # 4 channels


def grid_for(d: int) -> tuple[int, int]:
    return {4: (1, 1), 8: (2, 1)}[d]


def q_edges(imgs, d, shots, seed):
    fx = EdgeFeatureExtractor(
        kind="phase", features=CHANNELS, grid=grid_for(d), shots=shots, seed=seed
    )
    return fx.transform(imgs)


def _corr3(img, k):
    r, c = img.shape
    out = np.zeros((r - 2, c - 2))
    for i in range(3):
        for j in range(3):
            out += k[i, j] * img[i : r - 2 + i, j : c - 2 + j]
    return out


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float) / 8
LAP8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], float)


def c_sobel(imgs, d, *_):
    g = grid_for(d)
    out = []
    for im in imgs:
        gx, gy = _corr3(im, SOBEL_X), _corr3(im, SOBEL_X.T)
        mag = np.hypot(gx, gy)
        phi = np.arctan2(gy, gx)
        lap = np.abs(_corr3(im, LAP8))
        maps = [mag, mag * np.cos(2 * phi), mag * np.sin(2 * phi), lap]
        out.append(np.concatenate([pool(m, g) for m in maps]))
    return np.array(out)


def pixels(imgs, d, *_):
    g = {4: (2, 2), 8: (4, 2)}[d]
    return np.stack([pool(im, g) for im in imgs])


# ---------------------------------------------------------------------- classifiers
def _rx(theta):  # theta (B, n) -> (B, n, 2, 2) complex
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack(
        [torch.stack([c, -1j * s], -1), torch.stack([-1j * s, c], -1)], -2
    ).to(torch.complex128)


def _rot(phi, th, om):  # PennyLane Rot = RZ(om) RY(th) RZ(phi), params (n,)
    c, s = torch.cos(th / 2), torch.sin(th / 2)
    e = lambda a: torch.exp(1j * a.to(torch.complex128))  # noqa: E731
    return torch.stack(
        [
            torch.stack([e(-(phi + om) / 2) * c, -e((phi - om) / 2) * s], -1),
            torch.stack([e(-(phi - om) / 2) * s, e((phi + om) / 2) * c], -1),
        ],
        -2,
    )


def _apply1(psi, U, q, n):
    """psi (B, 2,...,2); U (B?, 2, 2) on qubit q (wire 0 = most significant)."""
    psi = psi.movedim(q + 1, -1)
    if U.dim() == 3:
        psi = torch.einsum("b...j,bij->b...i", psi, U)
    else:
        psi = torch.einsum("b...j,ij->b...i", psi, U)
    return psi.movedim(-1, q + 1)


def _cnot(psi, c, t):
    psi = psi.clone()
    idx1 = [slice(None)] * psi.dim()
    idx1[c + 1] = 1
    sub = psi[tuple(idx1)]
    tt = t + 1 - (1 if t > c else 0)
    psi[tuple(idx1)] = sub.flip(tt)
    return psi


class DRUPQC(nn.Module):
    """Fourier Locking DRU-PQC: per layer RX(w x + b) on each wire, then one
    StronglyEntanglingLayers layer (Rot + CNOT ring, range 1); <Z_i> -> Linear."""

    def __init__(self, n_qubits: int, n_layers: int, n_classes: int):
        super().__init__()
        self.n, self.L = n_qubits, n_layers
        w = torch.rand(n_layers, n_qubits, 5) * 2 * np.pi
        w[:, :, 0], w[:, :, 1] = 1.0, 0.0  # low-frequency start (no Fourier locking)
        self.weights = nn.Parameter(w)
        self.head = nn.Linear(n_qubits, n_classes)

    def expvals(self, x):
        B, n = x.shape[0], self.n
        psi = torch.zeros((B,) + (2,) * n, dtype=torch.complex128)
        psi[(slice(None),) + (0,) * n] = 1.0
        for layer in range(self.L):
            w = self.weights[layer]
            U = _rx(w[:, 0] * x + w[:, 1])  # (B, n, 2, 2)
            for q in range(n):
                psi = _apply1(psi, U[:, q], q, n)
            R = _rot(w[:, 2], w[:, 3], w[:, 4])
            for q in range(n):
                psi = _apply1(psi, R[q], q, n)
            for q in range(n):
                psi = _cnot(psi, q, (q + 1) % n)
        p = psi.abs() ** 2
        z = []
        for q in range(n):
            pq = p.movedim(q + 1, -1).reshape(B, -1, 2).sum(1)
            z.append(pq[:, 0] - pq[:, 1])
        return torch.stack(z, 1).float()

    def forward(self, x):
        return self.head(self.expvals(x.double()))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def matched_mlp(d: int, C: int, target: int) -> nn.Module:
    # params = d h + h + h C + C
    h = max(1, round((target - C) / (d + 1 + C)))
    return nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Linear(h, C))


def train_torch(model, Xtr, ytr, Xte, yte, epochs, lr, seed):
    g = torch.Generator().manual_seed(seed)
    Xtr, Xte = (
        torch.tensor(Xtr, dtype=torch.float32),
        torch.tensor(Xte, dtype=torch.float32),
    )
    ytr, yte = torch.tensor(ytr), torch.tensor(yte)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xtr), generator=g).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    with torch.no_grad():
        tr = (model(Xtr).argmax(1) == ytr).float().mean().item()
        te = (model(Xte).argmax(1) == yte).float().mean().item()
    return tr, te


def run_classifiers(Ftr, ytr, Fte, yte, C, seed, epochs):
    d = Ftr.shape[1]
    res = {}
    torch.manual_seed(seed)
    pqc = DRUPQC(d, 2, C)
    a = AngleScaler().fit(Ftr)
    t0 = time.time()
    res["pqc"] = (
        *train_torch(
            pqc, a.transform(Ftr), ytr, a.transform(Fte), yte, epochs, 0.01, seed
        ),
        n_params(pqc),
        time.time() - t0,
    )
    s = StandardScaler().fit(Ftr)
    Str, Ste = s.transform(Ftr), s.transform(Fte)
    torch.manual_seed(seed)
    mlp = matched_mlp(d, C, n_params(pqc))
    t0 = time.time()
    res["mlp"] = (
        *train_torch(mlp, Str, ytr, Ste, yte, epochs, 0.01, seed),
        n_params(mlp),
        time.time() - t0,
    )
    lr = LogisticRegression(max_iter=2000).fit(Str, ytr)
    res["logreg"] = (
        lr.score(Str, ytr),
        lr.score(Ste, yte),
        d * C + C if C > 2 else d + 1,
        0,
    )
    return res


# ------------------------------------------------------------------------ shot cost
def shot_cost(size: int, shots: int) -> dict:
    blocks = (size - 1) ** 2  # tilings="all": a 2x2 cell at every top-left pixel
    settings = 4  # phase kind: XZ, YZ, ZX, ZY (diagonals composed from them)
    edges, _ = square_lattice_edges(10, 12)
    chains = address_chains(edges)
    circuits, plan = edge_circuits(np.zeros((size, size)), chains, kind="phase")
    return {
        "image": f"{size}x{size}",
        "cells_per_image": blocks,
        "settings": settings,
        "shots_per_cell_setting": shots,
        "cell_shots_per_image": blocks * settings * shots,
        "lattice": "10x12 square (120 qubits)",
        "cells_per_circuit": len(chains),
        "circuits_per_image": plan.n_circuits,
        "device_shots_per_image": plan.n_circuits * shots,
        "measured_qubits_per_circuit": circuits[0].num_clbits,
    }


# ------------------------------------------------------------------------------ main
def check_simulator() -> None:
    import pennylane as qml

    n, L = 4, 2
    torch.manual_seed(0)
    m = DRUPQC(n, L, 2)
    with torch.no_grad():
        m.weights[:, :, :2] = torch.rand(L, n, 2) * 3
    x = torch.rand(5, n) * 2 * np.pi - np.pi
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def qc(inp, w):
        for layer in range(L):
            for i in range(n):
                qml.RX(w[layer, i, 0] * inp[i] + w[layer, i, 1], wires=i)
            qml.StronglyEntanglingLayers(w[layer : layer + 1, :, 2:5], wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    w = m.weights.detach().numpy()
    ref = np.array([qc(xi.numpy(), w) for xi in x])
    got = m.expvals(x.double()).detach().numpy()
    err = np.abs(ref - got).max()
    print(f"simulator vs PennyLane: max |diff| = {err:.2e}")
    assert err < 1e-5


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=Path("data/mnist"))
    p.add_argument("--out", type=Path, default=Path("benchmarks/mnist_edges"))
    p.add_argument("--size", type=int, default=16)
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--dims", nargs="+", type=int, default=[4, 8])
    p.add_argument("--shot-sweep", nargs="*", type=int, default=[64, 256, 4096])
    p.add_argument("--check", action="store_true", help="check simulator vs PennyLane")
    args = p.parse_args()

    if args.check:
        check_simulator()
        return

    mn = load_mnist(args.data)
    xtr_all, ytr_all = downsample(mn["train_x"], args.size), mn["train_y"]
    xte_all, yte_all = downsample(mn["t10k_x"], args.size), mn["t10k_y"]

    feats = {"q_edges": q_edges, "c_sobel": c_sobel, "pixels": pixels}
    rows = []
    out_json = args.out / "results.json"

    def record(**kw):
        rows.append(kw)
        print(
            f"{kw['task']:8s} d={kw['d']} {kw['features']:16s} {kw['model']:7s} "
            f"seed={kw['seed']} test={kw['test_acc']:.3f} params={kw['params']}",
            flush=True,
        )

    for task in args.tasks:
        classes = TASKS[task]
        C = len(classes)
        for seed in range(args.seeds):
            rng = np.random.default_rng(1000 + seed)
            Xtr, ytr = subsample(xtr_all, ytr_all, classes, args.n_train, rng)
            Xte, yte = subsample(xte_all, yte_all, classes, args.n_test, rng)
            # unconstrained reference: logistic regression on all pixels
            s = StandardScaler().fit(Xtr.reshape(len(Xtr), -1))
            lr = LogisticRegression(max_iter=3000, C=0.1).fit(
                s.transform(Xtr.reshape(len(Xtr), -1)), ytr
            )
            record(
                task=task,
                d=args.size**2,
                features="all_pixels",
                shots=None,
                model="logreg",
                seed=seed,
                train_acc=lr.score(s.transform(Xtr.reshape(len(Xtr), -1)), ytr),
                test_acc=lr.score(s.transform(Xte.reshape(len(Xte), -1)), yte),
                params=args.size**2 * (C if C > 2 else 1) + (C if C > 2 else 1),
            )
            for d in args.dims:
                sets = {}
                for name, fn in feats.items():
                    sets[name] = (
                        fn(Xtr, d, args.shots, seed),
                        fn(Xte, d, args.shots, seed + 99),
                    )
                pca = PCA(d, random_state=seed).fit(Xtr.reshape(len(Xtr), -1))
                sets["pca"] = (
                    pca.transform(Xtr.reshape(len(Xtr), -1)),
                    pca.transform(Xte.reshape(len(Xte), -1)),
                )
                # shot sweep on the hardest binary task only
                if task == "3v5":
                    for sh in [*args.shot_sweep, None]:
                        sets[f"q_edges@{sh or 'exact'}"] = (
                            q_edges(Xtr, d, sh, seed),
                            q_edges(Xte, d, sh, seed + 99),
                        )
                for name, (Ftr, Fte) in sets.items():
                    res = run_classifiers(Ftr, ytr, Fte, yte, C, seed, args.epochs)
                    shots = (
                        args.shots
                        if name == "q_edges"
                        else (
                            None
                            if "@" not in name or name.endswith("exact")
                            else int(name.split("@")[1])
                        )
                    )
                    for model, (tr, te, npar, secs) in res.items():
                        record(
                            task=task,
                            d=d,
                            features=name,
                            shots=shots,
                            model=model,
                            seed=seed,
                            train_acc=tr,
                            test_acc=te,
                            params=npar,
                            seconds=secs,
                        )
                out_json.write_text(json.dumps(rows, indent=1))

    cost = [shot_cost(args.size, args.shots), shot_cost(8, args.shots)]
    json.dump(
        {
            "config": {k: str(v) for k, v in vars(args).items()},
            "shot_cost": cost,
            "rows": rows,
        },
        out_json.open("w"),
        indent=1,
    )
    print(json.dumps(cost, indent=1))


if __name__ == "__main__":
    main()
