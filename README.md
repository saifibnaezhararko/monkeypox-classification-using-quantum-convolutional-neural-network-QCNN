# Code Repository for Reproducing Results from: "Monkeypox Diagnosis Using Hybrid Quantum Convolutional Neural Networks"

This repository provides the official implementation of the experiments described in the preprint:

**Monkeypox Diagnosis Using Hybrid Quantum Convolutional Neural Networks**  


---

## Overview

This codebase has been developed to facilitate the full reproducibility of the results reported in the above manuscript. It includes all relevant components such as model training scripts, evaluation routines, configuration files, and utilities for data preprocessing and visualization.

All experiments presented in the paper were conducted using this codebase. Users are encouraged to follow the setup instructions carefully to ensure consistent and reproducible outcomes.

---

## Repository Contents

## Contents

- `Model.ipynb` – Main notebook implementing and comparing the HQCNN and classical CNN models  
- `Resize/` – Folder for quantum-processed monkeypox lesion images
- `Resize_Classical/` – Folder for classically-processed images
- `monkeypox_mat_files/` – Directory containing the monkeypox dataset (original)
- `monkeypox_mat_files_aug/` – Directory containing the monkeypox augmented dataset 
- `checkpoints/` – Saved model weights for evaluation and inference  
- `Images/` – Output plots and visualizations used in the paper  
- `Reproducibility_Report.md` – Detailed documentation of the methodology, experimental settings, and interpretation of results  
- `requirements.txt` – List of required Python packages and versions

---

## Setup Instructions

To replicate the experimental results, please proceed as follows:

### 1. Clone the Repository

```bash
git clone https://github.com/saifibnaezhararko/monkeypox-classification-using-quantum-convolutional-neural-network-QCNN
cd monkeypox-classification-using-quantum-convolutional-neural-network-QCNN
```

### 2. Set up your Python environment

```bash
python -m venv venv
source venv/bin/activate  # or use `venv\Scripts\activate` on Windows
```

### 3. Install required packages

```bash
pip install -r requirements.txt
```
### 4. Run the notebooks
Execute the notebooks in the following order:

- Resize.ipynb / Resize_Classical.ipynb for preprocessing

- Model.ipynb to train and evaluate the models

---

## Citation
If you use this code, models, or findings in your own research, please cite our preprint:

```bibtex
@article{hqcnnbrain,
  title={Monkeypox diagnosis using quantum convolutional neural networks},
  author={},
  journal={},
  year={}
}
```
