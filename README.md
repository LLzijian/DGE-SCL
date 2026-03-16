# DGE-SCL: Physics-Aware Dynamic Graph Embedding with Contrastive Feature Alignment for Transient Stability Prediction

[![Paper](https://img.shields.io/badge/Paper-Engineering%20Applications%20of%20AI-orange)](https://doi.org/10.1016/j.engappai.2026.114210)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.7%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7.1-brightgreen)](https://pytorch.org/)

## Overview

Accurate, low-latency online prediction of transient stability is essential for secure operation of modern power systems. Although data-driven deep learning methods have shown strong predictive performance, their accuracy often deteriorates when grid topology changes (e.g., N-k contingencies, line switching, network reconfiguration), limiting real-world applicability.

This repository implements the **DGE-SCL** framework proposed in the paper:

> **Physics-Aware Dynamic Graph Embedding with Contrastive Feature Alignment for Transient Stability Prediction under Grid Topology Variations**

The method introduces a **physics-aware Dynamic Graph Embedding (DGE)** that encodes PMU signals together with network structural information into compact, node-wise representations, and a **DGE-based Supervised Contrastive Learning (DGE-SCL)** framework utilizing a lightweight CNN backbone. This framework combines topology-invariant data augmentation with supervised contrastive feature learning to obtain topology-robust, class-discriminative embeddings for real-time transient stability classification.

![DGE-SCL Framework](./assets/framework.png)

## Key Features

- **Physics-Aware Dynamic Graph Embedding (DGE):** Solves a Poisson-like equation motivated by multi-machine swing dynamics, mapping PMU measurements and grid topology into a compact node-wise "network tension" feature space with O(N^2) online complexity.
- **Topology-Invariant Data Augmentation:** Joint permutation of features and graph structure disrupts spurious correlations between fixed bus indices and stability labels, with formal theoretical guarantees on domain divergence reduction.
- **Supervised Contrastive Learning (SCL):** Enforces intra-class compactness and inter-class separability in the embedding space, maximizing a lower bound on mutual information between representations and class labels.
- **Sub-millisecond Inference:** Lightweight CNN backbone achieves < 1 ms total inference (including DGE construction), suitable for real-time protection and emergency control.
- **Scalability:** Evaluated on IEEE 39-bus and IEEE 145-bus systems under N-1 and N-m-1 topology scenarios.

## Installation

### Prerequisites

- **Python 3.7+**
- **PyTorch**
- **NumPy**
- **Pandas**
- **Scikit-learn**
- **UMAP**
- **Matplotlib**
- **MATLAB (for Power System Toolbox simulations)**

### Clone the Repository

```bash
git clone https://github.com/LLzijian/DGE-SCL.git
cd DGE-SCL
```

### Install Dependencies

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Key Results

All results are reported as **mean +/- standard deviation** from 5-fold cross-validation. Evaluation metrics: AUC, Accuracy (ACC%), and F1-score (F1%).

- **T1 (Within-Domain):** Test samples from the same topology distribution as training data (unseen operating conditions).
- **T2 (Cross-Domain):** Test samples from entirely unseen grid topologies, evaluating generalization.

### Performance on IEEE 39-bus System

| Model | Inference Time (ms) | T1 AUC | T1 ACC(%) | T1 F1(%) | T2 AUC | T2 ACC(%) | T2 F1(%) |
|---|---|---|---|---|---|---|---|
| SVM | 17.51 | 0.9154 +/- 0.0027 | 87.86 +/- 0.35 | 91.88 +/- 0.29 | 0.8814 +/- 0.0535 | 84.03 +/- 8.43 | 88.22 +/- 7.52 |
| GCN | 0.48 | 0.5995 +/- 0.0038 | 72.27 +/- 0.65 | 83.49 +/- 0.52 | 0.6079 +/- 0.0089 | 67.07 +/- 0.81 | 79.52 +/- 0.69 |
| GAT | 1.85 | 0.6761 +/- 0.0017 | 79.40 +/- 0.58 | 87.33 +/- 0.45 | 0.6845 +/- 0.0108 | 72.47 +/- 1.05 | 82.21 +/- 1.12 |
| TAGCN | 4.83 | 0.7689 +/- 0.0005 | 75.67 +/- 0.51 | 84.12 +/- 0.43 | 0.8180 +/- 0.0076 | 77.64 +/- 1.62 | 85.99 +/- 1.51 |
| CNN (raw) | 0.57 | 0.9562 +/- 0.0003 | 91.73 +/- 0.18 | 94.28 +/- 0.15 | 0.9565 +/- 0.0177 | 90.95 +/- 1.83 | 93.64 +/- 1.60 |
| Transformer | 3.00 | 0.9585 +/- 0.0009 | 92.50 +/- 0.22 | 94.72 +/- 0.19 | 0.9557 +/- 0.0093 | 92.08 +/- 1.25 | 94.34 +/- 1.30 |
| GS-STGCN | 7.19 | 0.9665 +/- 0.0011 | 93.65 +/- 0.18 | 95.24 +/- 0.15 | 0.9485 +/- 0.0113 | 91.76 +/- 1.18 | 94.29 +/- 0.91 |
| Transformer-BSCL | 3.00 | 0.9841 +/- 0.0010 | 96.11 +/- 0.07 | 96.26 +/- 0.13 | 0.7234 +/- 0.0197 | 79.70 +/- 2.34 | 85.92 +/- 1.93 |
| **DGE-SCL (Ours)** | **0.57** | **0.9735 +/- 0.0014** | **94.39 +/- 0.29** | **96.07 +/- 0.23** | **0.9656 +/- 0.0183** | **93.35 +/- 2.13** | **95.26 +/- 1.63** |

DGE-SCL achieves the best cross-domain (T2) performance with the fastest inference time (0.57 ms), over 12x faster than GS-STGCN (7.19 ms).

### Performance on IEEE 145-bus System

| Model | Inference Time (ms) | T1 AUC | T1 ACC(%) | T1 F1(%) | T2 AUC | T2 ACC(%) | T2 F1(%) |
|---|---|---|---|---|---|---|---|
| SVM | 45.39 | 0.9617 +/- 0.0038 | 93.61 +/- 0.28 | 94.76 +/- 0.23 | 0.7271 +/- 0.0650 | 73.60 +/- 5.88 | 78.79 +/- 7.45 |
| GCN | 0.95 | 0.7359 +/- 0.0082 | 68.06 +/- 0.85 | 72.50 +/- 0.91 | 0.8432 +/- 0.0125 | 68.22 +/- 2.45 | 72.94 +/- 2.67 |
| GAT | 2.89 | 0.7425 +/- 0.0075 | 67.26 +/- 0.92 | 70.22 +/- 1.05 | 0.8114 +/- 0.0140 | 67.21 +/- 2.88 | 71.33 +/- 3.10 |
| TAGCN | 15.78 | 0.7869 +/- 0.0068 | 71.83 +/- 0.76 | 78.12 +/- 0.82 | 0.7870 +/- 0.0110 | 75.95 +/- 1.95 | 83.11 +/- 2.15 |
| CNN (raw) | 1.80 | 0.9041 +/- 0.0055 | 82.47 +/- 0.65 | 85.55 +/- 0.58 | 0.8568 +/- 0.0095 | 76.43 +/- 1.55 | 81.81 +/- 1.62 |
| Transformer | 5.97 | 0.9179 +/- 0.0042 | 87.05 +/- 0.52 | 88.79 +/- 0.45 | 0.8628 +/- 0.0082 | 77.42 +/- 1.28 | 83.43 +/- 1.41 |
| GS-STGCN | 65.35 | 0.9610 +/- 0.0035 | 92.08 +/- 0.35 | 93.31 +/- 0.30 | 0.8727 +/- 0.0075 | 79.61 +/- 1.12 | 83.93 +/- 1.25 |
| Transformer-BSCL | 5.97 | 0.9880 +/- 0.0009 | 96.35 +/- 0.07 | 96.93 +/- 0.11 | 0.6755 +/- 0.0233 | 75.28 +/- 2.65 | 82.01 +/- 2.01 |
| **DGE-SCL (Ours)** | **1.80** | **0.9823 +/- 0.0025** | **94.83 +/- 0.18** | **95.63 +/- 0.15** | **0.9417 +/- 0.0091** | **84.42 +/- 1.44** | **87.52 +/- 1.72** |

On the larger 145-bus system, DGE-SCL's advantages become even more pronounced: T2 AUC exceeds the best baseline (GS-STGCN) by ~7%, while being 36x faster in inference (1.80 ms vs. 65.35 ms).

### Ablation Study (IEEE 39-bus System)

| Method | AUC on T1 | AUC on T2 |
|---|---|---|
| Raw Data + SL | 0.9934 +/- 0.0005 | 0.8170 +/- 0.0435 |
| Raw Data + SL + DA | 0.9562 +/- 0.0003 | 0.9565 +/- 0.0177 |
| DGE + SL | 0.9945 +/- 0.0002 | 0.8213 +/- 0.0591 |
| DGE + SL + DA | 0.9694 +/- 0.0025 | 0.9602 +/- 0.0237 |
| **DGE + SCL + DA (DGE-SCL)** | **0.9735 +/- 0.0014** | **0.9656 +/- 0.0183** |

Each component (DGE, DA, SCL) contributes complementary improvements. DA provides the largest single boost to cross-domain generalization (T2 AUC: 0.82 -> 0.96), while SCL further improves feature separability.

### N-m-1 Contingency Transfer (IEEE 39-bus System)

Transfer performance on strongly shifted target domains (D1: N-1-1, D2: N-2-1, D3: N-3-1) with only 20% fine-tuning data and frozen encoder:

| Training Method | Dataset | DGE AUC | DGE ACC(%) | DGE F1(%) | Raw AUC | Raw ACC(%) | Raw F1(%) |
|---|---|---|---|---|---|---|---|
| SL | D1 | 0.8972 +/- 0.0035 | 97.07 +/- 0.45 | 98.49 +/- 0.45 | 0.8309 +/- 0.0044 | 96.61 +/- 0.56 | 98.25 +/- 0.56 |
| SL | D2 | 0.8770 +/- 0.0085 | 95.66 +/- 1.10 | 97.73 +/- 1.10 | 0.8192 +/- 0.0106 | 95.57 +/- 1.38 | 97.71 +/- 1.38 |
| SL | D3 | 0.8112 +/- 0.0185 | 93.72 +/- 2.20 | 96.69 +/- 2.20 | 0.7174 +/- 0.0231 | 92.87 +/- 2.75 | 96.25 +/- 2.75 |
| **SCL** | **D1** | **0.9639 +/- 0.0030** | **98.28 +/- 0.38** | **99.11 +/- 0.38** | 0.8687 +/- 0.0037 | 96.80 +/- 0.48 | 98.75 +/- 0.48 |
| **SCL** | **D2** | **0.9423 +/- 0.0072** | **97.58 +/- 0.94** | **98.73 +/- 0.94** | 0.8707 +/- 0.0090 | 95.70 +/- 1.17 | 97.78 +/- 1.17 |
| **SCL** | **D3** | **0.8202 +/- 0.0157** | **95.38 +/- 1.87** | **97.54 +/- 1.87** | 0.7770 +/- 0.0197 | 93.08 +/- 2.34 | 96.38 +/- 2.34 |

DGE representations yield substantial performance gains across all settings, including an AUC increase of nearly 10% on D3 (the most severely shifted domain). SCL consistently outperforms conventional supervised learning, with the advantage most pronounced when paired with DGE features.

## Visualization

### Feature Clustering with UMAP

UMAP visualization shows that DGE features exhibit distinct clustering between stable and unstable classes, whereas raw data features show significant overlap. The Silhouette coefficient improves from **0.037** (raw data) to **0.1047** (DGE), an approximately **183%** relative increase.

![UMAP Visualization](./assets/UMAP-1.png)

## Contributing

Contributions are welcome! Please follow these steps:

1. **Fork the repository**
2. **Create a new branch**

   ```bash
   git checkout -b feature/YourFeature
   ```

3. **Commit your changes**

   ```bash
   git commit -m "Add some feature"
   ```

4. **Push to the branch**

   ```bash
   git push origin feature/YourFeature
   ```

5. **Open a Pull Request**

## Citation

This work has been published in **Engineering Applications of Artificial Intelligence**. If you find this project useful in your research, please consider citing our paper:

> Zijian Lyu, Xin Chen, Gengfeng Li. "Physics-aware dynamic graph embedding with contrastive feature alignment for transient stability prediction under grid topology variations." *Engineering Applications of Artificial Intelligence*, vol. 171, pp. 114210, 2026. DOI: [10.1016/j.engappai.2026.114210](https://doi.org/10.1016/j.engappai.2026.114210)

```bibtex
@article{LYU2026114210,
  title = {Physics-aware dynamic graph embedding with contrastive feature alignment for transient stability prediction under grid topology variations},
  journal = {Engineering Applications of Artificial Intelligence},
  volume = {171},
  pages = {114210},
  year = {2026},
  issn = {0952-1976},
  doi = {https://doi.org/10.1016/j.engappai.2026.114210},
  url = {https://www.sciencedirect.com/science/article/pii/S0952197626004914},
  author = {Zijian Lyu and Xin Chen and Gengfeng Li}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For any inquiries or support, please contact:

- **Zijian Lv**  
  Email: [jtlzj271828@stu.xjtu.edu.cn](mailto:jtlzj271828@stu.xjtu.edu.cn)
  
- **Xin Chen**  
  Email: [xin.chen.nj@xjtu.edu.cn](mailto:xin.chen.nj@xjtu.edu.cn)

---
