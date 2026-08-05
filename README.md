# WISER BQP Quantum Challenge — QAPINN

**Quantum-Assisted Physics-Informed Neural Networks for Solving PDEs**

Classical Physics-Informed Neural Networks (PINNs) and Quantum-Assisted Physics-Informed Neural Networks (QAPINNs) for the 1D Heat Equation and Burgers’ Equation. Developed for the **WISER × BQP Quantum Challenge 2026**.

---

## What This Project Does

Classical PINNs solve PDEs by embedding the differential equation into the neural-network loss. This project replaces the first hidden layer of a classical PINN with a Variational Quantum Circuit (VQC) to form a QAPINN, then studies how the quantum layer affects expressivity, feature redundancy, and convergence relative to a width-matched classical network.

**PDEs solved**

| PDE | Equation | Parameters | IC / BCs |
|-----|----------|------------|----------|
| 1D Heat | \(u_t = \alpha u_{xx}\) | \(\alpha = 0.01\) | \(u(x,0) = -\sin(\pi x)\), \(u(\pm 1,t)=0\) |
| 1D Burgers | \(u_t + u\,u_x = \nu u_{xx}\) | \(\nu = 0.01/\pi\) | same IC / BCs |

**Key finding**  
Best QAPINN (4 qubits, depth 2, linear entanglement, Ry encoding) reaches lower relative \(L_2\) error than the width-matched classical model (4 neurons, depth 2) while using **56 % fewer trainable parameters** (25 vs 57) under an identical 25-epoch protocol.

---

## Repository Structure

```
project_code/
├── WISER_PINN.ipynb          # Main notebook (run cells in order)
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/                  # Reserved for external datasets
│   └── processed/
│
├── models/
│   ├── checkpoints/          # Per-config .pt files
│   ├── best_model/
│   └── final_model/
│
├── outputs/
│   ├── figures/              # Plots (.png)
│   ├── logs/
│   ├── metrics/              # JSON metrics
│   ├── predictions/
│   ├── comparison/           # CSV result tables
│   └── submission/
│
├── configs/
├── reports/
└── utils/
```

---

## Installation

### Requirements

- Python 3.10 (required; qiskit-machine-learning 0.8.2 is not tested on 3.11+)
- Anaconda / Miniconda recommended
- NVIDIA GPU optional (accelerates classical layers only; quantum layer always runs on CPU)

### 1. Create environment

```bash
conda create -n drought python=3.10
conda activate drought
```

### 2. Install PyTorch (CUDA 11.8)

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
```

CPU-only alternative:

```bash
pip install torch==2.5.1
```

### 3. Install Qiskit stack (pin exact versions)

```bash
pip install qiskit==1.4.2 qiskit-machine-learning==0.8.2 qiskit-aer==0.15.1
```

> Different versions of `qiskit-machine-learning` change the `EstimatorQNN` constructor signature.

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
python -m ipykernel install --user --name drought --display-name "Python (drought)"
jupyter notebook
```

Open `WISER_PINN.ipynb` → **Kernel → Change Kernel → Python (drought)**.

### Minimal `requirements.txt`

```
torch==2.5.1
qiskit==1.4.2
qiskit-machine-learning==0.8.2
qiskit-aer==0.15.1
numpy==2.2.6
scipy==1.15.3
matplotlib==3.10.8
pandas>=2.0
tabulate
tqdm
psutil
scikit-learn
pylatexenc==2.10
```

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
       Measurement: ⟨Zᵢ⟩ per qubit
  → Linear(n → 1)                 # classical decoder
  → u(x, t)
```

The quantum layer follows the design of Shah et al. (2024).

---

## Physics Loss

Both models minimise the same composite loss:

\[
\mathcal{L} = \mathcal{L}_{\text{IC}} + \mathcal{L}_{\text{BC}} + \mathcal{L}_{\text{PDE}}
\]

- \(\mathcal{L}_{\text{IC}}\) — MSE on initial-condition points (\(t=0\), \(u=-\sin(\pi x)\))
- \(\mathcal{L}_{\text{BC}}\) — MSE on boundary points (\(x=\pm 1\), \(u=0\))
- \(\mathcal{L}_{\text{PDE}}\) — MSE of PDE residual on interior collocation points

**Implementation note.** Classical PINNs compute \(u_{xx}\) with exact double autograd. QAPINNs use central finite differences for \(u_{xx}\) because `TorchConnector` obtains Jacobians via the parameter-shift rule in NumPy (detached from the PyTorch graph), preventing a second differentiation through the quantum layer.

---

## Experimental Protocol

All runs share identical settings for fair comparison:

| Setting | Value |
|---------|-------|
| Random seed | 42 (reset per configuration) |
| \(N_{\text{init}}\) | 100 |
| \(N_{\text{bound}}\) | 100 |
| \(N_{\text{pde}}\) | 200 |
| Epochs (Stage 1) | 25 |
| Learning rate | 0.01 |
| Optimizer | Adam |
| LR schedule | CosineAnnealingLR (\(T_{\max}=\text{epochs}\), \(\eta_{\min}=10^{-4}\)) |
| FD step \(h\) | 0.01 |
| Test grid | 50 × 50 uniform on \((x,t)\in[-1,1]\times[0,1]\) |

\(N_{\text{pde}}=200\) and 25 epochs are deliberately modest because of statevector simulation cost. Both classical and quantum models use the same budget.

---

## Evaluation Metrics

Computed on a held-out 50 × 50 test grid never seen during training:

| Metric | Formula / definition |
|--------|----------------------|
| Relative \(L_2\) error | \(\|u_{\text{exact}}-u_{\text{pred}}\| / \|u_{\text{exact}}\|\) |
| PDE residual (test) | mean\(((u_t - \alpha u_{xx})^2)\) |
| Trainable parameters | count of tensors with `requires_grad=True` |
| Training time | wall-clock seconds |
| Memory (MB) | RSS delta via `psutil` |

---

## Key Experimental Findings

1. **Ry encoding outperforms Rx** across all qubit counts and depths in Stage 1.
2. **4 qubits outperform 2 qubits** — no 2-qubit configuration reached Rel \(L_2 < 1.00\).
3. **Fewer parameters, better accuracy** — QAPINN (q=4, d=2, linear, Ry) achieves Rel \(L_2=0.857\) with 25 parameters versus classical (n=4, d=2) Rel \(L_2=0.899\) with 57 parameters (56 % reduction).
4. **Lower feature redundancy** — average pairwise correlation 0.54 (quantum) vs 0.63 (classical).
5. **PDE residual and Rel \(L_2\) can decouple** — near-zero residual with high \(L_2\) indicates local satisfaction of the PDE without recovering the global solution.

---

## Notebook Workflow

**Always run Cell 1 first after a kernel restart.** Every subsequent cell depends on it.

| Cell | Content |
|------|---------|
| 1 | Classical PINN hyperparameter study |
| 2 | Classical PINN experimental matrix |
| 3 | Variational Quantum Circuit construction & visualisation |
| 4 | QAPINN Stage-1 hyperparameter search |
| 5 | QAPINN training on Heat Equation |
| 6 | Classical PINN training on Heat Equation |
| 7 | Heat Equation error analysis |
| 8 | Explainable AI — activation heatmaps |
| 9 | Fourier expressivity analysis (Heat) |
| 10 | Classical PINN on Burgers Equation |
| 11 | QAPINN on Burgers Equation |
| 12 | Burgers error comparison |
| 13 | Burgers XAI analysis |
| 14 | Fourier analysis (Burgers) |
| 15 | Convergence analysis |
| 16 | Final comparative analysis & summary tables |

Generated artefacts include publication-quality figures, CSV comparison tables, JSON metrics, and model checkpoints.

---

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `NameError: name 'PATHS' is not defined` | Cell 1 was not executed. Restart kernel and run Cell 1 first. |
| `ModuleNotFoundError: No module named 'qiskit'` | Wrong kernel selected. Switch to **Python (drought)**. |
| `DeprecationWarning: V1 Primitives are deprecated` | Harmless with qiskit-machine-learning 0.8.2; ignore. |
| Cell 5 appears frozen | Expected — each 4-qubit config takes ~80 min on CPU. Watch the tqdm bar. |
| `RuntimeError: One of the differentiated Tensors appears to not have been used` | `EstimatorQNN` must be created with `input_gradients=True`. |
| GPU present but training still slow | Expected — `EstimatorQNN` always runs on CPU statevector simulation. |

---

## FAQ

**Why finite differences for \(u_{xx}\) in QAPINN?**  
`TorchConnector` evaluates the VQC Jacobian with the parameter-shift rule in NumPy, detaching it from PyTorch’s autograd graph. A second `torch.autograd.grad` cannot differentiate through a detached operation. Central finite differences on \(x\) are the standard workaround and yield correct gradients for all trainable weights.

**Why compare against n=4 (not n=6)?**  
Width-matching: 4 neurons ↔ 4 qubits, same depth. The full grid (including n=2 and the exploratory quantum sweep) is reported for completeness.

**Why only 25 epochs?**  
Stage-1 screening budget. At ~80 min per quantum configuration, 2000 epochs would be impractical. Both model families use the same budget, so relative comparisons remain valid.

**Can it run CPU-only?**  
Yes. Install the CPU build of PyTorch. Classical training slows down; quantum timing is unchanged.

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
| Collocation points | Interior \((x,t)\) points where the PDE residual is evaluated |
| Rel \(L_2\) | Relative \(L_2\) error on the held-out test grid |
| PDE residual | Value of the PDE left-hand side under the model prediction |
| Ry / Rx encoding | Single-qubit rotation gates used for data encoding |
| Linear entanglement | Entanglement pattern connecting qubit \(i\) only to \(i+1\) |

---

## Future Work

- Data re-uploading encoding to enlarge the accessible Fourier frequency set (Schuld et al., 2021)
- Migration to V2 Qiskit primitives (`StatevectorEstimator`)
- Extension to 2-D PDEs (Navier–Stokes, diffusion on irregular domains)
- Loss-landscape visualisation to quantify barren-plateau proximity
- Stage-2 training of top configurations at 200 epochs
- Multi-observable measurement strategies (probability vectors vs. expectation values)

---

## References

1. Hu, Z. et al. “When do extended physics-informed neural networks (xPINNs) improve generalization?” *SIAM J. Sci. Comput.*, 2022.
2. Raissi, M., Perdikaris, P., Karniadakis, G. E. “Physics-informed deep learning (Part I).” arXiv:1711.10561, 2017.
3. Shah, J., Lineswala, R., Chopra, A. “Benchmarking quantum-assisted PINN (QA-PINN) for CFD.” IEEE QCE, 2024.
4. Schuld, M. et al. “Effect of data encoding on the expressive power of variational quantum-machine-learning models.” *Phys. Rev. A*, 2021.

---

## Project Info

| Item | Detail |
|------|--------|
| Challenge | WISER × BQP Quantum Challenge 2026 |
| Submission deadline | 7 August 2026 |
| Quantum backend | Qiskit statevector simulator (no real hardware) |
| Environment | Python 3.10, PyTorch 2.5.1, Qiskit 1.4.2 |
| Hardware used | Windows 11, NVIDIA RTX 2000 Ada |

---

*This repository contains the complete experimental pipeline for Classical PINNs and Quantum-Assisted PINNs developed for the WISER × BQP Quantum Challenge 2026.*
