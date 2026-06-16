# PICA: Physics-Integrated Clothed Avatar

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://ustc3dv.github.io/PICA/) 
[![arXiv](https://img.shields.io/badge/arXiv-2407.05324-b31b1b.svg)](https://arxiv.org/abs/2407.05324)

Official PyTorch implementation of the paper **"PICA: Physics-Integrated Clothed Avatar"** (TVCG 2025). This repository contains the source code for training, inference, and data preparation.

---

## 🛠️ Setup

This codebase has been tested on **NVIDIA RTX 3090** and **A100** GPUs, running **CUDA 11.7**.

### 1. Environment Installation

We recommend using Conda to set up the environment. You can install it directly via the provided environment file:

```bash
conda env create -f pica.yml
conda activate pica
```

If you want to build the environment from scratch, here are the necessary commands: 
<details>
  <summary>Build enviroment from scratch</summary>

```bash
# Create and activate a new environment
conda create -n pica python=3.10 -y
conda activate pica

# install pytorch (see https://pytorch.org/)
conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia -y

# install pytorch_geometric (see https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
conda install pyg -c pyg -y

# install pytorch3d (see https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md)
conda install -c fvcore -c iopath -c conda-forge fvcore iopath -y
conda install -c bottler nvidiacub -y
conda install pytorch3d -c pytorch3d -y


# install auxiliary packages with conda
conda install -c conda-forge munch pandas tqdm omegaconf matplotlib einops ffmpeg -y

# install more auxiliary packages with pip
pip install smplx aitviewer chumpy huepy

# create a new kernel for jupyter notebook
conda install ipykernel -y; python -m ipykernel install --user --name pica --display-name "pica"
```
</details>

### 2. Install ContourCraft-specific libraries

#### [CCCollision](https://github.com/Dolorousrtur/CCCollisions)
This is a custom CUDA library for collision detection and response. Install using the instruction in its [README](https://github.com/Dolorousrtur/CCCollisions)

#### [NVIDIA warp](https://github.com/NVIDIA/warp)
```
pip install warp-lang
```

#### [cuGraph](https://github.com/rapidsai/cugraph) and [cudf](https://github.com/rapidsai/cudf)
Install following their instructions:
* [cuGraph](https://github.com/rapidsai/cugraph/blob/branch-24.08/docs/cugraph/source/installation/getting_cugraph.md)
* [cudf](https://github.com/rapidsai/cudf?tab=readme-ov-file#installation)

You may also install [CountourCraft](https://github.com/Dolorousrtur/ContourCraft/blob/main/INSTALL.md?plain=1) following their official guidance.

### 3. Install the remaining pip dependancy
```bash
pip install plyfile
pip install pymeshlab
pip install tensorboardX
pip install rich
pip install -e submodules/diff-surfel-rasterization_pica
pip install -e submodules/simple-knn
```




## 📅 Data Preparation
1. Download [ActorsHQ dataset](https://github.com/synthesiaresearch/humanrf): Download the source data following the instructions in the ActorsHQ repository.

2. Download[SMPLX Parameters](https://drive.google.com/drive/folders/1ptrCLygoE2IkWGzCp9CIPsCYOYgZWMiS?usp=sharing): Download the preprocessed SMPL-X parameters. Place them into the dataset directory structured as follows: path_to_actorshq/Actor0X/Sequence1/smplx_angs.
(Note: We currently provide parameters for 'A3' and 'A8'. For other sequences, please refer to Animatable Gaussians).

3. Download Supporting Assets: Download the [assets](https://drive.google.com/drive/folders/1A6hM1ucjFWiE4oc6hs5znpyDwN7rjFNQ?usp=sharing) folder and extract it to the root of this repository as ./assets.


## 🚀 Usage

### Train
To train the PICA model on a specific sequence (e.g., A8), run:

```
CUDA_VISIBLE_DEVICES=0 python main_gaussian.py --cfg_file configs/actors_hq/A8.yaml
```

### Inference & Evaluation
To run novel view synthesis: 

```
CUDA_VISIBLE_DEVICES=3 python main_gaussian.py --cfg_file configs/actors_hq/A8.yaml --test
```

To run novel pose animation: 

```
CUDA_VISIBLE_DEVICES=3 python main_gaussian.py --cfg_file configs/actors_hq/A8.yaml --hood
```
You can change the animation pose sequence in L82 of main_gaussian.py, we also provide a script ./assets/amass2ours.py to translate the AMASS pose sequence to our formamt.

## 📝 Citation

If you find our paper useful for your work please cite:

```
@article{peng2025pica,
  title={Pica: Physics-integrated clothed avatar},
  author={Peng, Bo and Tao, Yunfan and Zhan, Haoyu and Guo, Yudong and Zhang, Juyong},
  journal={IEEE Transactions on Visualization and Computer Graphics},
  year={2025},
  publisher={IEEE}
}
```

## 🤝 Acknowledgement

This code is developed on [2DGS](https://github.com/hbb1/2d-gaussian-splatting) code base. 

```
@inproceedings{huang20242d,
  title={2d gaussian splatting for geometrically accurate radiance fields},
  author={Huang, Binbin and Yu, Zehao and Chen, Anpei and Geiger, Andreas and Gao, Shenghua},
  booktitle={ACM SIGGRAPH 2024 conference papers},
  pages={1--11},
  year={2024}
}
```
Our data is from with the help of [ActorsHQ dataset](https://github.com/synthesiaresearch/humanrf) and [Animatable Gaussians](https://github.com/lizhe00/AnimatableGaussians):
```
@article{icsik2023humanrf,
  title={Humanrf: High-fidelity neural radiance fields for humans in motion},
  author={I{\c{s}}{\i}k, Mustafa and R{\"u}nz, Martin and Georgopoulos, Markos and Khakhulin, Taras and Starck, Jonathan and Agapito, Lourdes and Nie{\ss}ner, Matthias},
  journal={ACM transactions on graphics (TOG)},
  volume={42},
  number={4},
  pages={1--12},
  year={2023},
  publisher={ACM New York, NY, USA}
}

@inproceedings{li2024animatable,
  title={Animatable gaussians: Learning pose-dependent gaussian maps for high-fidelity human avatar modeling},
  author={Li, Zhe and Zheng, Zerong and Wang, Lizhen and Liu, Yebin},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={19711--19722},
  year={2024}
}
```