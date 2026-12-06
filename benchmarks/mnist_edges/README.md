# MNIST benchmark: readout-free edge features + Fourier Locking

**Result: no quantum advantage.** On MNIST, Tessa's address-only edge features fed to
the Fourier Locking DRU-PQC do no better than classical models of the same size, and
compressed edge features lose to plain compressed pixels on the hard tasks. The edge
features cost ~33k device shots per 16x16 image; the classical baselines cost none.

![results](mnist_edges.png)

## Setup

- **Data:** MNIST, centre 20x20 crop, area-downsampled to 16x16. 2000 train / 2000 test
  images per task, redrawn per seed. Tasks: 3 vs 5 (hard), 0 vs 1 (easy), 10 digits.
- **Features** (`d` = 4 or 8 numbers per image, = qubits of the PQC):
  - `q_edges`: `tessa.edges` phase cells, address qubits only, 1024 shots per cell and
    setting: |grad|, |grad|cos 2φ, |grad|sin 2φ, |Laplacian|, pooled over the image
    (d=4) or its top/bottom halves (d=8).
  - `c_sobel`: same four channels from classical 3x3 Sobel / 8-neighbour Laplacian.
  - `pixels`: image average-pooled to 2x2 (d=4) or 4x2 (d=8).
  - `pca`: first `d` principal components of the 256 pixels.
- **Classifiers:** `pqc` = 4/8-qubit DRU-PQC from the Fourier Locking study (2 layers,
  RX(w x + b) re-uploading + StronglyEntanglingLayers, Linear head, w=1/b=0 init);
  `mlp` = one tanh hidden layer sized to the PQC's parameter count; `logreg` for
  reference. Adam, lr 0.01, 40 epochs, batch 64, no tuning per model.
- **Seeds:** 5 (data subsample, shot noise, inits). Mean ± sd reported.
- The PQC runs on an exact torch statevector simulator, checked against PennyLane
  (`run.py --check`, max diff 3e-7).

## Findings

1. **PQC vs matched MLP:** tied on both binary tasks (within ~1.5 points, MLP
   usually marginally ahead); MLP clearly ahead on 10 classes (d=8, edges: 0.65 vs
   0.71), where the PQC also varies more across seeds (sd up to 0.06 vs <= 0.016).
2. **Edges vs pixels:** at equal `d`, pooled pixels and especially PCA beat edge
   features on 3v5 (d=8: PCA 0.96, pixels 0.92-0.93, edges 0.74-0.77) and 10 classes.
   Edges only win on 0v1, where every method is at 0.98-1.00.
3. **Quantum vs classical edges:** `q_edges` beats `c_sobel` at d=4 (3v5 0.66 vs 0.64;
   10-class 0.48 vs 0.43 with logreg) but loses at d=8 on 3v5. The d=4 gain is from the
   feature definition (2x2-cell pair differences, not 3x3 Sobel), not from quantum
   effects: `q_edges` with exact statistics (`@exact`, no shots), which is a classical
   computation, scores the same.
4. **Shots:** accuracy is flat from 256 shots up; 64 shots costs 1-3 points.
5. **Cost:** a 16x16 image is 225 cells x 4 settings; on a 120-qubit square lattice
   that is 32 circuits, i.e. 32,768 device shots per image at 1024 shots (8x8: 8
   circuits). Classical Sobel + Laplacian is ~10k flops.

Bottom line: the readout-free edge layer reproduces classical edge features faithfully
and cheaply in qubits, but it is a classical-equivalent feature map; any advantage
would have to come from a downstream quantum model, and here the DRU-PQC matches but
does not beat a same-size MLP.

Full tables: [results.md](results.md). Raw per-seed rows: `results.json`.

## Reproduce

```bash
pip install -e . torch scikit-learn pennylane   # pennylane only for --check
python benchmarks/mnist_edges/run.py --data data/mnist   # ~75 min on 4 CPU cores
python benchmarks/mnist_edges/summarize.py
```
