# SwinMedNet

**Leveraging Swin Transformer for Robust Diabetic Retinopathy Classification from the RetinaMNIST2D Dataset**

[![Paper](https://img.shields.io/badge/IEEE-ICEEICT%202024-00629B?logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/abstract/document/10534544)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICEEICT62016.2024.10534544-blue)](https://doi.org/10.1109/ICEEICT62016.2024.10534544)
[![Framework](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Dataset](https://img.shields.io/badge/Data-MedMNIST-6f42c1)](https://medmnist.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official TensorFlow/Keras implementation of **SwinMedNet**, a Swin Transformer–based classifier for low-resolution medical images, published at the *2024 6th International Conference on Electrical Engineering and Information & Communication Technology (ICEEICT)*, Dhaka, Bangladesh.

---

## Overview

Diabetic retinopathy (DR) is a leading cause of blindness, so early detection matters. SwinMedNet applies shifted-window self-attention to grade DR severity in fundus images from the **RetinaMNIST** subset of [MedMNIST](https://medmnist.com/). Grades go from *no apparent retinopathy* through mild, moderate and severe non-proliferative DR (NPDR) to proliferative DR (PDR).

The paper reports:

| Dataset | Accuracy | AUC |
|---|---|---|
| RetinaMNIST (5 classes) | **56.8%** | **83.4%** |

According to the paper, this accuracy is higher than the previous studies it compares against. See the [paper](https://doi.org/10.1109/ICEEICT62016.2024.10534544) for the full evaluation protocol and comparisons.

The notebook also runs on the other 2D MedMNIST datasets (PathMNIST, ChestMNIST, DermaMNIST, OCTMNIST, PneumoniaMNIST, BloodMNIST, BreastMNIST, OrganA/C/SMNIST and TissueMNIST). You pick the dataset when the notebook starts.

## Architecture

```
Input (28×28×C) ─► 2×2 patches (14×14) ─► Linear embedding + position embedding (128-d)
      ─► 12 × [ W-MSA / SW-MSA Swin block ] ─► Patch merging ─► Global average pooling ─► Softmax
```

1. **Patch extraction and embedding.** The 28 × 28 input is split into non-overlapping 2 × 2 patches, giving a 14 × 14 grid. Each patch is linearly projected to 128 dimensions, and a learned position embedding is added.
2. **Swin Transformer encoder.** 12 blocks alternate regular window attention (W-MSA) with shifted-window attention (SW-MSA). Attention uses a learned relative position bias, followed by a GELU MLP. Each sub-layer has pre-norm and a residual connection.
3. **Patch merging.** Each 2 × 2 group of neighbouring tokens is merged into one, halving the grid in each direction and doubling the channels.
4. **Classification head.** Global average pooling, then a softmax layer.

### Default hyperparameters

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| Input size | 28 × 28 × C | Optimizer | AdamW |
| Patch size | 2 × 2 | Learning rate | 1e-4 |
| Embedding dim | 128 | Weight decay | 1e-3 |
| Swin blocks | 12 | Batch size | 64 |
| Attention heads | 8 | Epochs | 50 |
| Window / shift size | 2 / 1 | Loss | Categorical cross-entropy (label smoothing 0.1) |
| MLP dim | 512 | Precision | Mixed (`mixed_float16`) |
| Dropout | 0.01 | Augmentation | Random flip, random brightness |

## Repository structure

```
SwinMedNet/
├── SwinMedNet_Tenserflow_V01.ipynb   # Full pipeline: data, model, training, evaluation
├── CITATION.cff                      # Citation metadata (GitHub "Cite this repository")
├── LICENSE                           # MIT
└── README.md
```

## Getting started

### Requirements

- Python 3.9
- TensorFlow 2.x with GPU support
- [`tensorflow-addons`](https://github.com/tensorflow/addons) (for AdamW)
- `medmnist`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

```bash
pip install tensorflow tensorflow-addons medmnist numpy scikit-learn matplotlib seaborn
```

> **Note:** TensorFlow Addons has reached end of life, so install a TensorFlow version it still supports. On newer TensorFlow releases you can swap in the built-in `tf.keras.optimizers.AdamW`.

### Run

1. Open `SwinMedNet_Tenserflow_V01.ipynb` in Jupyter, VS Code or Google Colab.
2. Run the cells in order. When asked, enter the number of the MedMNIST dataset to use (enter **7** for RetinaMNIST).
3. The dataset downloads automatically through `medmnist`. The notebook then trains the model and reports test accuracy, AUC, per-class accuracy and a confusion matrix.

Outputs, saved to the working directory:

- `<dataset>_auc_plot.png`: training and validation AUC curves
- `<dataset>_confusion_matrix.png`: confusion matrix on the test split

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{haque2024swinmednet,
  author    = {Haque, Md. Mominul and Akter, Sweety and Ashrafi, Adnan Ferdous},
  title     = {{SwinMedNet}: Leveraging Swin Transformer for Robust Diabetic Retinopathy Classification from the {RetinaMNIST2D} Dataset},
  booktitle = {2024 6th International Conference on Electrical Engineering and Information \& Communication Technology (ICEEICT)},
  address   = {Dhaka, Bangladesh},
  pages     = {1286--1291},
  year      = {2024},
  publisher = {IEEE},
  doi       = {10.1109/ICEEICT62016.2024.10534544}
}
```

> Md. Mominul Haque, Sweety Akter, and Adnan Ferdous Ashrafi, "SwinMedNet: Leveraging Swin Transformer for Robust Diabetic Retinopathy Classification from the RetinaMNIST2D Dataset," in *Proc. 2024 6th Int. Conf. on Electrical Engineering and Information & Communication Technology (ICEEICT)*, Dhaka, Bangladesh, 2024, pp. 1286–1291, doi: [10.1109/ICEEICT62016.2024.10534544](https://doi.org/10.1109/ICEEICT62016.2024.10534544).

## Authors

- **Md. Mominul Haque**, Department of CSE, Stamford University Bangladesh
- **Sweety Akter**, Department of CSE, Stamford University Bangladesh
- **Adnan Ferdous Ashrafi**, Department of CSE, Stamford University Bangladesh

## Acknowledgements

- [MedMNIST v2](https://medmnist.com/): Yang *et al.*, "MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data*, 2023.
- [Swin Transformer](https://github.com/microsoft/Swin-Transformer): Liu *et al.*, "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows," *ICCV*, 2021.

## License

This project is released under the [MIT License](LICENSE).
