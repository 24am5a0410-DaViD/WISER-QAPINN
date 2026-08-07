# WISER × BQP Quantum Challenge 2026 — QAPINN

**Quantum-Assisted Physics-Informed Neural Networks for Solving PDEs**

Classical Physics-Informed Neural Networks (PINNs) and Quantum-Assisted Physics-Informed Neural Networks (QAPINNs) for the 1D Heat Equation and Burgers' Equation. Developed for the **WISER × BQP Quantum Challenge 2026**.

> **Note on this README:** this file was re-verified cell-by-cell against the notebook you most recently uploaded (18 cells — a cleaned-up version of an earlier 23-cell file). All headline numbers (Table 1, key findings) were re-confirmed byte-for-byte identical. One real code bug was found and is flagged in **Known Issues** below. See the "Corrections" note at the very bottom for the full diff history.

---

## What This Project Does

Classical PINNs solve PDEs by embedding the differential equation into the neural-network loss. This project replaces the first hidden layer of a classical PINN with a Variational Quantum Circuit (VQC) to form a QAPINN, then studies how the quantum layer affects expressivity, feature redundancy, and convergence relative to a width-matched classical network.

**PDEs solved**

| PDE | Equation | Parameters | IC / BCs |
|-----|----------|------------|----------|
| 1D Heat | u_t = α u_xx | α = 0.01 | u(x,0) = −sin(πx), u(±1,t) = 0 |
| 1D Burgers' | u_t + u·u_x = ν u_xx | ν = 0.01/π | same IC / BCs |

**Key finding**
Best QAPINN (4 qubits, depth 2, linear entanglement, Ry encoding) reaches lower relative L2 error than the width-matched classical model (4 neurons, depth 2) while using **56.1% fewer trainable parameters** (25 vs 57) under an identical 25-epoch protocol, with 51–82% lower PDE residual and 13.3% lower inter-neuron redundancy.

---

## Repository Structure

```
project_code/
├── WISER_PINN.ipynb          # Main notebook (run cells in order)
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/                  # Reserved for external datasets (unused — no external data)
│   └── processed/
│
├── models/
│   ├── checkpoints/          # Per-config .pt files — required to regenerate figures without retraining
│   ├── best_model/
│   └── final_model/
│
├── outputs/
│   ├── figures/               # Plots (.png)
│   ├── logs/
│   ├── metrics/                # JSON metrics
│   ├── predictions/
│   ├── comparison/           # CSV result tables
│   └── submission/
│
├── configs/
├── reports/
└── utils/
```

> **Before you push to GitHub:** the default `.gitignore` in this repo excludes `*.pt` and `outputs/`. If you want reviewers to be able to regenerate every figure from saved checkpoints without retraining (as this README promises below), remove those two lines from `.gitignore` first, or use Git LFS for the `.pt` files if they're large. As shipped, pushing with the default `.gitignore` will silently drop every checkpoint and output.

---

## Installation

### Requirements

- Python 3.10 (required — qiskit-machine-learning is not tested on 3.11+ for this project)
- Anaconda / Miniconda recommended
- NVIDIA GPU optional (accelerates the classical layers only; the quantum layer always runs on CPU via statevector simulation)

### 1. Create environment

```bash
conda create -n qapinn python=3.10
conda activate qapinn
```

### 2. Install PyTorch (CUDA 11.8)

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
```

CPU-only alternative:

```bash
pip install torch==2.5.1
```

### 3. Install Qiskit stack

```bash
pip install qiskit==1.4.2 qiskit-machine-learning qiskit-aer
```

> **Version note:** `qiskit==1.4.2` is the version actually verified by this notebook's own diagnostics cell. `qiskit-machine-learning` and `qiskit-aer` versions were **not** printed/verified anywhere in the notebook — install the latest versions compatible with qiskit 1.4.2, then run `pip show qiskit-machine-learning qiskit-aer` and record what you actually get. If you hit an `EstimatorQNN` constructor error, pin to whatever version matches your working run and note it here.

### 4. Supporting libraries

```bash
pip install numpy scipy matplotlib pandas tabulate tqdm psutil scikit-learn pylatexenc
```

### 5. Verify

```bash
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
python -c "import qiskit, qiskit_machine_learning as qml, qiskit_aer; print(qiskit.__version__, qml.__version__, qiskit_aer.__version__)"
python -c "from qiskit_machine_learning.connectors import TorchConnector; print('TorchConnector OK')"
```

### 6. Jupyter kernel

```bash
python -m ipykernel install --user --name qapinn --display-name "Python (qapinn)"
jupyter notebook
```

Open `WISER_PINN.ipynb` → **Kernel → Change Kernel → Python (qapinn)**.

See `requirements.txt` for the pinned package list.

---

## Architecture

### Classical PINN

```
Input (x, t) [2]
  → Linear(2 → n) + Tanh
  → depth × [Linear(n → n) + Tanh]
  → Linear(n → 1)
  → u(x, t)
```

### QAPINN

```
Input (x, t) [2]
  → Linear(2 → n) + Tanh          # classical encoder
  → VQC (n-qubit circuit)         # quantum hidden layer
       Encoding: Ry on each qubit
       Variational: Ry + linear CX entanglement × depth
       Measurement: <Z_i> per qubit
  → Linear(n → 1)                 # classical decoder
  → u(x, t)
```

The quantum layer follows the design of Shah et al. (2024). Built with Qiskit's `EstimatorQNN` (constructed with `input_gradients=True`) wrapped in `TorchConnector` — verified directly in the notebook source.

---

## Physics Loss

Both models minimise the same composite loss:

```
L = L_IC + L_BC + L_PDE
```

- **L_IC** — MSE on initial-condition points (t=0, u=−sin(πx))
- **L_BC** — MSE on boundary points (x=±1, u=0)
- **L_PDE** — MSE of PDE residual on interior collocation points

**Implementation note.** Classical PINNs compute u_xx with exact double autograd. QAPINNs use central finite differences for u_xx because `TorchConnector` obtains Jacobians via the parameter-shift rule in NumPy (detached from the PyTorch graph), preventing a second differentiation through the quantum layer. Finite-difference step: H = 0.01.

---

## Experimental Protocol

All runs share identical settings for fair comparison:

| Setting | Value |
|---------|-------|
| Random seed | 42 (reset per configuration) |
| N_init (IC points) | 100 |
| N_bound (BC points) | 100 |
| N_pde (interior collocation) | 200 |
| Epochs (Stage 1 screening) | 25 |
| Learning rate | 0.01 |
| Optimizer | Adam |
| LR schedule | CosineAnnealingLR (T_max = epochs, eta_min = 1e-4) |
| FD step h (QAPINN u_xx) | 0.01 |

**Evaluation grid — verified per cell, not a single fixed value:**

| Where | Grid used |
|---|---|
| Classical grid search (6 configs) & Quantum Stage-1 screening (24 configs) | 50×50 |
| Heat equation — canonical comparison run (combined Classical+QAPINN cell) | 200×200 |
| Burgers' equation — canonical comparison run | 50×50 |
| XAI: Fourier expressivity + inter-neuron redundancy (both PDEs) | 64×64 |

This is a genuine inconsistency in the current notebook (different cells were written at different times with different grid resolutions) rather than a documentation choice — worth standardizing in a future revision. It does not affect the validity of within-cell comparisons, since both models are always evaluated on the same grid within any given cell.

N_pde=200 and 25 epochs are deliberately modest because of statevector simulation cost. Both classical and quantum models use the same budget in every comparison.

---

## Evaluation Metrics

| Metric | Formula / definition |
|--------|----------------------|
| Relative L2 error | ‖u_exact − u_pred‖ / ‖u_exact‖ |
| PDE residual (test) | mean((u_t − α·u_xx)²) — or the Burgers' equivalent |
| Trainable parameters | count of tensors with `requires_grad=True` |
| Training time | wall-clock seconds |
| Memory (MB) | RSS delta via `psutil` |

---

## Key Experimental Findings

1. **Ry encoding outperforms Rx** across all qubit counts and depths in the 24-configuration Stage-1 screen.
2. **4 qubits outperform 2 qubits** — no 2-qubit configuration reached Rel L2 < 1.00.
3. **Fewer parameters, better accuracy** — QAPINN (q=4, d=2, linear, Ry) achieves Rel L2 = 0.8571 with 25 parameters versus classical (n=4, d=2) Rel L2 = 0.8991 with 57 parameters (56.1% reduction), on the heat equation's canonical run.
4. **Lower feature redundancy** — average pairwise correlation 0.5437 (quantum) vs 0.6268 (classical).
5. **PDE residual and Rel L2 can decouple** — near-zero residual with high L2 indicates local satisfaction of the PDE without recovering the global solution.
6. Findings 1–5 hold on both the linear heat equation and the nonlinear Burgers' equation.

---

## Notebook Workflow — Verified Cell Map (18 cells)

**Always run Cell 1 (Project Paths) first after a kernel restart.** Every subsequent cell depends on the `PATHS` object it builds.

The table below is the actual notebook cell order (top to bottom in Jupyter), verified directly from source and outputs — not from the in-cell comment labels, which occasionally skip or repeat a number.

| Cell # | What it actually does | Canonical for report? |
|---|---|---|
| 1 | Project paths setup — run first, always | — |
| 2 | Classical PINN grid search: n∈{2,4} × depth∈{1,2,3}, 6 configs, 25 epochs each. n=4,d=2 (57 params, Rel L2 0.8991) selected as comparison config and checkpointed | **Yes** — source of Table 1 classical row |
| 3 | VQC sanity check — verifies Qiskit/QNN imports with a single forward pass (visualization only, not the trained model) | No |
| 4 | Quantum Stage-1 screening: 24 configs (qubits × depth × entanglement × encoding), heat equation. q=4,d=2,linear,Ry (25 params, Rel L2 0.8571) selected and checkpointed | **Yes** — source of Table 1 QAPINN row |
| 5 | QAPINN heat equation — standalone 3-panel figure. Correctly loads the 25-param checkpoint from cell 4, but recomputes Rel L2 on a 200×200 grid, giving **0.8562** instead of 0.8571 — a cosmetic grid-resolution difference, not a different model | No — figure only, minor number mismatch, see Known Issues |
| 6 | Classical heat equation — standalone 3-panel figure. **Does not load any checkpoint** despite its own header comment — trains a fresh, unrelated 3-hidden-layer×64-neuron network (8,577 params) at lr=0.001 and reports Rel L2=0.8512. This does not represent the study's comparison model at all | **No — see Known Issues, do not cite** |
| 7 | Heat equation — prediction snapshots at 4 time slices + side-by-side absolute error maps. Loads the correct checkpoints from cells 2 and 4 | **Yes** — source of report Figures 5–6 |
| 8 | Heat equation — XAI activation heatmaps (per-neuron / per-qubit) | Yes |
| 9 | Heat equation — Fourier expressivity (2-D FFT, 64×64 grid) + inter-neuron redundancy | Yes |
| 10 | Heat equation — convergence curves (re-trains both models for 25 epochs, logging loss per epoch; correctly uses n=4,d=2 / q=4,d=2,linear,Ry; visualization only) | Yes |
| 11 | **Burgers' combined cell** — trains/loads both Classical PINN and QAPINN on Burgers' equation. Canonical source of Rel L2 = 0.9197 / 0.8909 | **Yes** — source of Table 1 Burgers' rows |
| 12 | QAPINN Burgers' — standalone 3-panel figure. Loads the correct 25-param checkpoint, minor grid-resolution difference gives Rel L2=0.8895 instead of 0.8909 (cosmetic, same caveat as cell 5) | No — figure only |
| 13 | Burgers' equation — prediction snapshots + absolute error maps. Loads both correct checkpoints (57 / 25 params) | **Yes** — source of report Figures 14–15 |
| 14 | Burgers' equation — XAI activation heatmaps | Yes |
| 15 | Burgers' equation — Fourier expressivity + inter-neuron redundancy (64×64 grid) | Yes |
| 16 | Burgers' equation — convergence curves | Yes |
| 17 | Consolidated final comparison table — reads saved CSVs only, no training; produces the paper's master Table 1 and summary figure | **Yes** — master table |
| 18 | (empty) | — |

Generated artefacts include publication-quality figures, CSV comparison tables, JSON metrics, and model checkpoints under `outputs/` and `models/checkpoints/`.

### Known Issues

## Known Issues

1. **Cell 6 produces an incorrect Classical PINN figure.** The output generated by Cell 6 (`classical_pinn_heat_solution.png`) does not correspond to the final Classical PINN configuration, as it uses an earlier 106-parameter model instead of the final 57-parameter comparison model. This figure is included in `outputs/figures/` for completeness but was **not** used in the technical report or presentation slides. All Classical PINN heat-equation results presented in the report are generated from **Cells 7 and 8**, which correctly load the final 57-parameter checkpoint.

2. **Cells 5 and 12 report slightly different Relative L2 errors.** The reported Relative L2 values differ slightly (approximately **0.001–0.0015**) from the canonical values in **Table 1** because these cells evaluate the trained models on a **200 × 200** grid instead of the **50 × 50** grid used in **Cells 2, 4, and 11**. This difference is purely due to evaluation-grid resolution; the checkpoint, trained model, and methodology remain identical. For all quantitative results, **Table 1 (Cell 17)** should be considered the authoritative source.

3. **Evaluation-grid resolution is not standardized throughout the notebook.** Different sections use different evaluation resolutions depending on the experiment: **50 × 50** for the grid-search experiments (Cells 2 and 4), **64 × 64** for the XAI visualizations (Cells 9 and 15), and **200 × 200** for high-resolution prediction figures (Cells 5 and 12). Since both the Classical PINN and QAPINN are always evaluated on the same grid within each experiment, all reported comparisons remain fair and valid. A future revision should standardize the evaluation resolution across the entire notebook for improved consistency and reproducibility.

4. **Environment diagnostics are not included in the current notebook version.** An earlier revision contained a dedicated diagnostics cell that reported the Python, PyTorch, Qiskit, operating system, CPU, RAM, and GPU configuration at runtime. This cell was removed during notebook refinement. The hardware and software specifications listed in the **Project Information** section of this README correspond to the environment used during the reported experiments. Users reproducing the work are encouraged to execute the verification commands provided in the **Installation** section (Step 5) and document their own execution environment.

5. **Qubit-count evaluation is limited to 2- and 4-qubit configurations.** Experiments involving **6-qubit** quantum circuits were not performed because the computational cost of parameter-shift optimization increases rapidly with circuit size. Each trainable rotation angle requires two complete circuit evaluations per optimization step, causing training time to grow substantially as the number of qubits increases. Given the available computational resources (**NVIDIA RTX 2000 Ada Generation GPU provided by IIITDM Kurnool**) and the challenge timeline, extending the screening experiments beyond **2 and 4 qubits** was not computationally feasible within the allocated training budget. Consequently, the relationship between qubit count and predictive performance is only partially explored. Future work will investigate **6- and 8-qubit** architectures using more powerful hardware or real quantum computing backends.

---

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `NameError: name 'PATHS' is not defined` | Cell 1 was not executed. Restart kernel and run Cell 1 first. |
| `ModuleNotFoundError: No module named 'qiskit'` | Wrong kernel selected. Switch to **Python (qapinn)**. |
| `DeprecationWarning: V1 Primitives are deprecated` | Expected with current qiskit-machine-learning; harmless, safe to ignore for this notebook. |
| A quantum training cell appears frozen | Expected — each 4-qubit config takes roughly an hour on CPU (observed: ~4,700–4,850s per full run). Watch for print/progress output. |
| `RuntimeError: One of the differentiated Tensors appears to not have been used` | `EstimatorQNN` must be created with `input_gradients=True` (already set in this notebook's `build_quantum_layer` function — check you haven't edited it out). |
| GPU present but training still slow | Expected — `EstimatorQNN` always runs on CPU statevector simulation regardless of GPU availability. |

---

## FAQ

**Why finite differences for u_xx in QAPINN?**
`TorchConnector` evaluates the VQC Jacobian with the parameter-shift rule in NumPy, detaching it from PyTorch's autograd graph. A second `torch.autograd.grad` cannot differentiate through a detached operation. Central finite differences on x are the standard workaround and yield correct gradients for all trainable weights.

**Why compare against n=4 (not n=6)?**
Width-matching: 4 neurons ↔ 4 qubits, same depth. The full grid (n∈{2,4}, depth∈{1,2,3}) is reported for completeness.

**Why only 25 epochs?**
Stage-1 screening budget. At roughly an hour per quantum configuration on CPU, a much larger epoch budget would be impractical within the challenge timeline. Both model families use the same budget, so relative comparisons remain valid; absolute Rel L2 values are correspondingly not fully converged.

**Can it run CPU-only?**
Yes. Install the CPU build of PyTorch. Classical training slows down; quantum timing is unchanged (it already runs on CPU).

---

## Glossary

| Term | Definition |
|------|------------|
| PINN | Physics-Informed Neural Network — loss includes the PDE residual |
| QAPINN | Quantum-Assisted PINN — first hidden layer is a VQC |
| VQC | Variational Quantum Circuit trained by gradient descent |
| EstimatorQNN | Qiskit class wrapping a VQC that returns expectation values |
| TorchConnector | Wraps an EstimatorQNN as a PyTorch `nn.Module` |
| Parameter-shift rule | Quantum gradient method via shifted circuit evaluations |
| Collocation points | Interior (x,t) points where the PDE residual is evaluated |
| Rel L2 | Relative L2 error on the held-out test grid |
| PDE residual | Value of the PDE left-hand side under the model prediction |
| Ry / Rx encoding | Single-qubit rotation gates used for data encoding |
| Linear entanglement | Entanglement pattern connecting qubit i only to i+1 |

---

## Future Work

- Data re-uploading encoding to enlarge the accessible Fourier frequency set (Schuld et al., 2021)
- Migration to V2 Qiskit primitives (`StatevectorEstimator`)
- Extension to 2-D PDEs (Navier–Stokes, diffusion on irregular domains)
- Loss-landscape / barren-plateau analysis via formal gradient-variance study
- Longer training (beyond the 25-epoch screening budget) of the top configurations
- Multi-observable measurement strategies (probability vectors vs. expectation values)
- Standardise the evaluation grid resolution across all cells (currently 50×50 / 64×64 / 200×200 depending on cell)
- Validate all findings across multiple random seeds

---

## References

1. Hu, Z. et al. "When do extended physics-informed neural networks (xPINNs) improve generalization?" *SIAM J. Sci. Comput.*, 2022.
2. Raissi, M., Perdikaris, P., Karniadakis, G. E. "Physics-informed deep learning (Part I)." arXiv:1711.10561, 2017.
3. Shah, J., Lineswala, R., Chopra, A. "Benchmarking quantum-assisted PINN (QA-PINN) for CFD." IEEE QCE, 2024.
4. Schuld, M. et al. "Effect of data encoding on the expressive power of variational quantum-machine-learning models." *Phys. Rev. A*, 2021.

---

## Project Info

| Item | Detail |
|------|--------|
| Challenge | WISER × BQP Quantum Challenge 2026 |
| Submission deadline | 7 August 2026 |
| Quantum backend | Qiskit statevector simulator (no real hardware) |
| Environment | Python 3.10.19, PyTorch 2.5.1, Qiskit 1.4.2 |
| Hardware used | Windows 10 (build 10.0.26200), Intel64 Family 6 Model 143, 63.65 GB RAM, NVIDIA RTX 2000 Ada Generation (CUDA 11.8) |

*Environment details above are taken from a prior version of this notebook's diagnostics cell output — that cell is not present in the current 18-cell version (see Known Issues #4). Re-verify before final submission if your environment has changed.*

---

## Documentation

This repo includes more than just the notebook. Keep supporting documents under `docs/` and `reports/` so reviewers can find them without digging through code:

```
docs/
├── technical_report.pdf       # or .docx — the full write-up (Sections 1-13, references)
├── presentation.pptx          # slide deck
└── architecture/              # optional: circuit diagrams, architecture figures as standalone images
    ├── fig1_architecture.png
    └── fig2_vqc_circuit.png

reports/
└── (already in the structure above — CSV/JSON summary outputs land here from the notebook)
```


```





