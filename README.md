![Forest CoverType Classification](assets/banner.png)

# Forest CoverType Classification — Deep Learning vs. Ensemble Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-Keras%20MLP-FF6F00.svg)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E.svg)](https://scikit-learn.org/)

A rigorous large-scale tabular classification benchmark on the **UCI Forest CoverType** dataset (**581,012 samples**, **54 cartographic features**, **7 imbalanced classes**), evaluating a tuned **TensorFlow/Keras Multi-Layer Perceptron (MLP)** with regularization and learning-rate scheduling against a **Random Forest** ensemble baseline.

---

## Experiment Pipeline

```mermaid
flowchart LR
    Data["UCI Forest CoverType (581,012 x 54, 7 Classes)"] --> Split["Stratified Train / Val / Test Split"]
    Split --> Scale["StandardScaler (Continuous Features)"]
    Scale --> MLP["Tuned Deep MLP (Dense + BatchNorm + Dropout + L2 + ReduceLROnPlateau + EarlyStopping)"]
    Split --> RF["Random Forest Ensemble Baseline"]
    MLP --> Eval["Holdout Evaluation (116,203 Samples: Accuracy, Macro/Weighted F1, Confusion Matrix)"]
    RF --> Eval
```

---

## Holdout Benchmark Metrics (116,203 Test Samples)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Optimized Deep MLP (TensorFlow/Keras)** | 91.32% | 0.8875 | 0.8434 | 0.8626 | 0.9126 |
| **Random Forest Ensemble** | **95.46%** | **0.9461** | **0.9063** | **0.9247** | **0.9544** |

### Key Architectural & Empirical Takeaways
- **MLP Optimization Gains**: Combining deeper dense layers, `BatchNormalization`, `Dropout`, L2 weight decay, `ReduceLROnPlateau`, and `EarlyStopping` stabilized convergence and elevated neural performance to **91.32% accuracy** across all 7 imbalanced classes.
- **Tabular Inductive Bias**: Random Forest outperformed the tuned MLP by **+4.14% accuracy** and **+0.0621 Macro F1** (notably stronger on minority classes 3 and 4), demonstrating why axis-aligned tree ensembles remain the stronger default inductive bias for high-cardinality structured/tabular datasets.
- **Imbalance-Aware Evaluation**: Reporting Macro F1 alongside Weighted F1 prevents dominant cover types (Classes 0 & 1) from masking minority-class recall.

---

## Project Structure

```text
forest-cover-classification-dl/
├── notebooks/
│   └── forest_cover_dl_benchmark.ipynb   # Full MLP architecture tuning, RF benchmark & evaluation
├── requirements.txt                      # Python & TensorFlow dependencies
├── .gitignore
├── LICENSE                               # MIT License
└── README.md
```

---

## Quick Start

The dataset is fetched automatically via `sklearn.datasets.fetch_covtype()` — no manual download required.

```bash
git clone https://github.com/mirzahammad1/forest-cover-classification-dl.git
cd forest-cover-classification-dl

python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook notebooks/forest_cover_dl_benchmark.ipynb
```

---

## Evaluation Visuals

### Optimized MLP Learning Curves
![MLP Learning Curves](assets/mlp_learning_curves.png)

### Random Forest Confusion Matrix (116,203 Test Samples)
![Random Forest Confusion Matrix](assets/rf_confusion_matrix.png)

---

## License

This project is licensed under the [MIT License](LICENSE).
