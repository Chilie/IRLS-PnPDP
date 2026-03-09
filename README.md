# IRLS-PnPDP

This repository contains the code for our AAAI 2026 paper:

**"Integrating Reweighted Least Squares with Plug-and-Play Diffusion Priors for Noisy Image Restoration"**

---

# Installation

Install the required dependencies by running:

```bash
cd flow
pip install -e .
```
# Download Datasets and Pretrained Models

The datasets **CelebA** and **AFHQ-Cat** can be downloaded using the scripts provided in the repository  
[PnP-Flow](https://github.com/annegnx/PnP-Flow). Please follow the instructions there.

The associated **pretrained flow-based generative models** are also available in that repository.

For the **diffusion-based generative models**, please download the **FFHQ** dataset and the **ImageNet** dataset.  
Their pretrained models can be obtained from publicly available sources.

---

# Running the Code

We provide several bash scripts to run the experiments.

## Salt-and-Pepper Noise

```bash
bash script_test_afhq_salt.sh
```

## Gaussian Noise

```bash
bash script_test_afhq_gau.sh
```
## Salt-and-Pepper Noise with Diffusion Pretrained Model

```bash
bash script_test_ffhq_diff_salt.sh
```

# Acknowledgements
This repository contains implementations of our algorithm using both flow-based models and diffusion-based models. Part of the implementation for the flow-based model reuses code from [PnP-Flow](https://github.com/annegnx/PnP-Flow). We thank the authors for making their code publicly available.


