# SAMIX: Reinforcing SAM2 with Semantic Adapter and Reference Selecting Policy for Mix-Supervised Segmentation (CVPR 2026)

<div align="center">

[**📖 Paper**](https://openaccess.thecvf.com/content/CVPR2026/html/Hu_SAMIX_Reinforcing_SAM2_with_Semantic_Adapter_and_Reference_Selecting_Policy_CVPR_2026_paper.html)

[Qiang Hu](https://huster-hq.github.io/)<sup>1</sup> ·
Jiajie Wei<sup>1</sup> ·
[Zhenyu Yi](https://scholar.google.com/citations?user=yoY2un8AAAAJ&hl=en)<sup>2</sup> ·
Zhifen Yan<sup>1</sup> ·
Yingjie Guo<sup>1</sup> ·
[Hongkuan Shi](https://scholar.google.com/citations?user=EXgVl7sAAAAJ&hl=en)<sup>3</sup> ·
[Ge-Peng  Ji](https://gewelsji.github.io/)<sup>4</sup> ·
[Qiang  Li](https://faculty.hust.edu.cn/liqiang15/zh_CN/index.htm)<sup>1</sup> ·
[Zhiwei Wang](https://andysis.github.io/)<sup>1</sup>

<sup>1</sup>HUST &emsp; <sup>2</sup>SJTU &emsp; <sup>3</sup>Wuhan United Imaging Surgical Healthcare Co., Ltd. &emsp;<sup>4</sup>ANU &emsp;
</div>

## 🚀Overview

**Problem Formulation:** Mix-supervised Segmentation aims to train a single segmentation model using heterogeneous-annotated data, including mask, box, scribble, point, class-labled, and unlabled data.

**Paradigm Comparison:**

- Exsing SAM-based methods (1) heavily rely on sparse spatial prompts (e.g., box, point); (2) can not address scenarios with ambiguous boundaries; (3) can not use class-labeled and unlabeled data for training; (4) overlooks the potential of collaborative learning across heterogeneous data.

- Ours (1) repurpose the SAM2's instance tracking mechanism to promote semantic tracking across data, i.e., *in-context segmentation*; (2) introduce a *RL-empowered Network* to actively select in-context examples for each query; (3) can use class-labeled and unlabeled data for training; (4) achieve collaborative learning across heterogeneous data.

<p align="center">
<img src="assets/overview.jpg" alt="Image" width="700px">
<p>


## ⚙️ Environment Setup  

### 1. Create environment

Recommended baseline:

- Python `3.10`
- PyTorch `2.5.1`
- CUDA `12.4`

Install Python dependencies:

```bash
pip install -r requirements.txt
```

### 2. Initialize SAM2 submodule

```bash
git submodule update --init --recursive
```

### 3. Install official SAM2

```bash
cd external/sam2
pip install -e .
```

### 4. Download SAM2 checkpoints

Use the official checkpoint script inside the SAM2 submodule, or provide your
own checkpoint path when launching training.


## 📊 Data Preparation

The repository supports a unified mixed-supervision layout. See:

- [docs/data_format.md](docs/data_format.md)
- [examples/dataset_manifest.example.json](examples/dataset_manifest.example.json)

For the polyp experiments in this codebase, the training script expects a
manifest JSON that enumerates training samples and their supervision type.


## 📈️ Training

The recommended entrypoint is:

```bash
bash scripts/train.sh
```

The default script configuration uses:

- `SAM2.1 Hiera Tiny`
- warmup for `10` epochs
- joint training for `50` epochs



## Citation

If you use this repository, please cite the SAMIX paper.

```bibtex
@inproceedings{hu2026samix,
  title={Samix: Reinforcing sam2 with semantic adapter and reference selecting policy for mix-supervised segmentation},
  author={Hu, Qiang and Wei, Jiajie and Yi, Zhenyu and Yan, Zhifen and Guo, Yingjie and Shi, Hongkuan and Ji, Ge-Peng and Li, Qiang and Wang, Zhiwei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={17948--17958},
  year={2026}
}
```

## AI Contributor

This repository is also developed with assistance from
[`@codex`](https://github.com/codex), OpenAI's coding agent.

<p>
  <a href="https://github.com/codex">
    <img src="https://github.com/codex.png" width="80" alt="Codex avatar" />
  </a>
</p>


## Acknowledgements

This codebase builds on:

- [SAM2](https://github.com/facebookresearch/sam2)
- [SANSA](https://github.com/ClaudiaCuttano/SANSA)
