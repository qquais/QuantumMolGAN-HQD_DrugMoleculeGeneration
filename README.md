# QuantumMolGAN-HQD: Hierarchical Quantum Discriminator for Drug Molecule Generation

A hybrid quantum-classical GAN for small molecule generation featuring a novel
3-stage hierarchical quantum discriminator, corrected WGAN-GP loss, and RL
reward optimization on the QM9/GDB-9 dataset.

## Novel contributions over Kao et al. 2023

| Component | Kao et al. 2023 (baseline) | This work (HQ-MolGAN) |
|---|---|---|
| Quantum discriminator | Flat single-stage, 9 qubits, 50 params | 3-stage hierarchical, ~1,095 params |
| WGAN-GP | Gradient penalty dropped | Fully restored |
| RL reward + quantum D | Not tested | Ablation: α = {1.0, 0.5, 0.01} |
| Evaluation | Validity, QED, SA, KL | + clean-validity metric |

## Architecture

**Stage 1 (L1):** 45 independent 5-qubit circuits — one per atom slot.
Each circuit processes atom-level features via amplitude embedding +
StronglyEntanglingLayers.

**Stage 2 (L2):** 5 parallel 9-qubit circuits aggregate L1 outputs
in groups of 9.

**Stage 3 (L3):** 1 final 5-qubit circuit produces the discriminator score.

## Dataset

QM9/GDB-9 — 133,885 small organic molecules (≤9 non-hydrogen atoms).

## Environment setup
```bash
conda env create -f environment.yml
conda activate molgan-pt
```

## Data preparation
```bash
cd data
bash download_dataset.sh
python sparse_molecular_dataset.py
```

## Training
```bash
python main.py
```

## Baseline

Built on [QuantumMolGAN-PyTorch](https://github.com/pykao/QuantumMolGAN-PyTorch)
by Kao et al., *J. Chem. Inf. Model.* 2023. See `LICENSE_ORIGINAL_KAO2021.txt`.

## Citation

If you use this work, please cite:
```
@article{quais2026hqmolgan,
  title={HQ-MolGAN: Hierarchical Quantum Discriminator for Drug Molecule Generation},
  author={Quais, Qurratul},
  year={2026}
}
```