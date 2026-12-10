<h1 align="center">SPI-GAN: Towards Single-Pixel Imaging through Generative Adversarial Network</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2107.01330"><img src="https://img.shields.io/badge/arXiv-2107.01330-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT"></a>
</p>

<p align="center">Nazmul Karim, Nazanin Rahnavard · University of Central Florida</p>
<p align="center"><a href="https://arxiv.org/abs/2107.01330">Paper (arXiv)</a></p>

## TL;DR

A single-pixel camera measures an image with one photodetector and a sequence of DMD illumination patterns (`y = Φx`). Classical sparse-recovery solvers are slow, and their quality degrades at low sampling rates. SPI-GAN computes the fast but noisy ℓ2-norm (minimum-energy) solution and passes it to a ResNet-like GAN generator. The generator is trained with pixel MSE, a VGG-19 perceptual loss and an adversarial loss. It reconstructs a 64×64 image in a single forward pass, reaching **17.92 dB PSNR / 0.487 SSIM at a 5 % sampling rate**. It also generalises to unseen datasets and to single-pixel video (UCF-101).

<p align="center"><img src="assets/spc.png" width="70%" alt="Single-pixel camera"></p>

## Method

<p align="center"><img src="docs/assets/spigan_method.svg" width="95%" alt="SPI-GAN pipeline"></p>

<p align="center"><img src="assets/spi-gan.png" width="90%" alt="SPI-GAN architecture"></p>

## Results (copied from the paper)

**Table I (arXiv 2107.01330): average PSNR (dB) of the 2000 test images.**

| Sampling rate | 5% | 10% | 15% | 20% | 25% | 30% |
|---|---|---|---|---|---|---|
| CGD | 13.20±2.583 | 13.51±2.485 | 14.27±2.496 | 14.75±2.447 | 14.75±2.628 | 15.05±2.531 |
| Sparse | 13.13±2.592 | 13.67±2.812 | 14.11±2.296 | 14.48±2.401 | 14.76±2.528 | 15.16±2.783 |
| AP | 13.10±2.813 | 13.42±2.352 | 14.02±2.624 | 14.33±2.534 | 14.61±2.331 | 14.90±2.463 |
| GIDL | 9.674±1.258 | 10.14±1.683 | 10.97±1.856 | 11.60±2.079 | 12.07±2.109 | 12.30±2.322 |
| DLGI | 11.93±1.211 | 13.22±1.728 | 14.46±1.875 | 14.78±2.170 | 15.24±2.284 | 15.62±2.446 |
| Deepghost | 14.91±1.458 | 16.43±1.403 | 17.35±1.752 | 17.74±1.607 | 18.14±1.679 | 18.62±1.734 |
| **SPI-GAN** | **17.92±1.792** | **18.41±1.741** | **20.32±1.638** | **21.11±1.925** | **21.42±1.987** | **21.87±2.153** |

**Table II (arXiv 2107.01330): average SSIM of the 2000 test images.**

| Sampling rate | 5% | 10% | 15% | 20% | 25% | 30% |
|---|---|---|---|---|---|---|
| CGD | 0.154±0.037 | 0.175±0.051 | 0.195±0.063 | 0.217±0.070 | 0.249±0.064 | 0.261±0.071 |
| Sparse | 0.163±0.053 | 0.178±0.067 | 0.198±0.055 | 0.218±0.061 | 0.243±0.072 | 0.267±0.071 |
| AP | 0.140±0.039 | 0.159±0.042 | 0.180±0.046 | 0.203±0.053 | 0.226±0.059 | 0.246±0.065 |
| GIDL | 0.122±0.021 | 0.133±0.027 | 0.141±0.035 | 0.169±0.019 | 0.186±0.014 | 0.213±0.027 |
| DLGI | 0.236±0.030 | 0.323±0.046 | 0.395±0.057 | 0.427±0.069 | 0.467±0.065 | 0.502±0.072 |
| Deepghost | 0.316±0.064 | 0.398±0.079 | 0.495±0.086 | 0.561±0.088 | 0.584±0.084 | 0.615±0.079 |
| **SPI-GAN** | **0.487±0.081** | **0.534±0.085** | **0.627±0.069** | **0.665±0.076** | **0.673±0.080** | **0.682±0.083** |

Qualitative results, plus generalisation to unseen datasets:

<p align="center"><img src="assets/results.png" width="90%" alt="Reconstructions"></p>
<p align="center"><img src="assets/result_2.png" width="90%" alt="Unseen datasets"></p>

## Installation

These are the repository's existing instructions. They were not re-run for this README.

```bash
conda create -n spi_gan python=3.10
conda activate spi_gan
pip install -r requirements.txt
pip install tensorboard_logger pandas    # imported by Code/Main_Reconstruction.py, missing from requirements.txt
# Code/Main_Reconstruction.py also imports `pytorch_ssim` (from https://github.com/Po-Hsun-Su/pytorch-ssim)
```

## Data

1. Download [STL-10](https://cs.stanford.edu/~acoates/stl10/), using the MATLAB `.mat` version for the ℓ2 script.
2. Simulate the single-pixel measurements and compute the ℓ2-norm solutions, either with `Code/L2Norm_Solution.m` (MATLAB) or with its Python port `Code/L2norm_Solution.py`. The Python script reads `data/stl10_matlab/unlabeled.mat`; set `save_folder` and `compression_ratio` in its `main()` (the default is 0.4, while the training script's file names assume 0.20).
3. Pack the images into `.npy` arrays with `Code/save_numpy.py`. Edit `dataset_dir_original` and the output names inside the script.

`Code/Main_Reconstruction.py` expects these files, relative to the directory you run it from:

```
data/Reconstruction/STL_train_0.20_100k.npy   # l2-norm inputs (training)
data/Reconstruction/STL_train.npy             # ground-truth images (training)
data/Reconstruction/STL_test_0.20_100k.npy    # l2-norm inputs (test)
data/Reconstruction/STL_test.npy              # ground-truth images (test)
```

## Usage

```bash
cd Code
python Main_Reconstruction.py --out checkpoints/For_paper
```

The script pre-trains the generator with MSE for 15 epochs, then trains the GAN for 200 epochs. It writes checkpoints to `--out` and per-epoch PSNR/SSIM statistics to `statistics/For_Paper/`. The device is hard-coded as `cuda:1`. On a single-GPU machine, either edit that line or expose two GPUs.

**Video (UCF-101).** The paper also reconstructs [UCF-101](https://www.crcv.ucf.edu/data/UCF101.php) videos frame by frame. The frame-extraction helper scripts mentioned in earlier versions of this README (`util_scripts/`) are not included in this repository.

## Repository structure

```
Code/Main_Reconstruction.py   training / validation entry point
Code/model_final.py           generator (residual blocks), discriminator, VGG feature extractor
Code/utils_cs.py              datasets built from the .npy files
Code/L2Norm_Solution.m        l2-norm measurements + solution (MATLAB)
Code/L2norm_Solution.py       Python port of the above
Code/l1eq_pd.m                l1-minimisation baseline (primal-dual)
Code/save_numpy.py            pack images into .npy arrays
assets/                       paper figures
docs/assets/                  pipeline diagram
```

## Citation

```bibtex
@article{karim2021spigan,
  title   = {SPI-GAN: Towards Single-Pixel Imaging through Generative Adversarial Network},
  author  = {Karim, Nazmul and Rahnavard, Nazanin},
  journal = {arXiv preprint arXiv:2107.01330},
  year    = {2021}
}
```

## Acknowledgements

The ℓ1 baseline `l1eq_pd.m` comes from the ℓ1-MAGIC toolbox by E. Candès and J. Romberg. The perceptual loss uses torchvision's ImageNet-pretrained VGG-19.

## License

MIT, see [`LICENSE`](LICENSE). Third-party files, such as `l1eq_pd.m` from ℓ1-MAGIC, keep their original terms.
