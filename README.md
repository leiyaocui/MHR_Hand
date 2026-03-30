# MHR-Hand

MHR-Hand is an edited version of the original [MHR](https://github.com/facebookresearch/MHR) (Momentum Human Rig) model, extracting only the hand-related components to simplify the model. It is a pure PyTorch hand model with pose, scaling, and identity (blend shape) parameterization.

## Overview

MHR-Hand provides:

- **Pose Parameterization**: Joint angles for hand articulation
- **Scaling Parameterization**: Joint scaling parameters
- **Identity Parameterization**: Blend shape parameters controlling hand shape identity
- **Non-linear Pose Correctives**: MLP-based pose-dependent deformations
- **Linear Blend Skinning**: GPU-accelerated skeleton-driven mesh deformation
- **Multiple LOD Levels**: LOD 0 and LOD 1 for different fidelity/performance trade-offs
- **Left/Right Hand**: Separate checkpoints for each hand
- **Fully Differentiable**: Supports gradient-based optimization of all parameters

<img src="./figure/example.png" alt="MHR-Hand" width="50%">

## Ready-to-Use Checkpoints

We provide ready-to-use MHR-Hand checkpoints in `mhr_hand_ckpt/`:

| Checkpoint         | Description                     |
| ------------------ | ------------------------------- |
| `left_lod0.pth`  | Left hand, LOD 0 (high detail)  |
| `left_lod1.pth`  | Left hand, LOD 1                |
| `right_lod0.pth` | Right hand, LOD 0 (high detail) |
| `right_lod1.pth` | Right hand, LOD 1               |

## Installation

1. Create conda environment

```shell
conda create -n mhr_hand python=3.12 -y
```

2. Install dependencies

```shell
conda activate mhr_hand
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install pypose
```

## Quick Start

### Basic Usage

```python
import torch
from mhr_hand import MHRHand

# Load a ready-to-use checkpoint
model = MHRHand.from_file("mhr_hand_ckpt/left_lod0.pth")
model.eval()

# Define parameters
pose_parameters = torch.zeros(1, model.num_pose_parameters)
scaling_parameters = torch.zeros(1, model.num_scaling_parameters)
blend_parameters = torch.zeros(1, model.num_blend_parameters)

# Forward pass: get mesh vertices and skeleton states
vertices, skel_states = model(
    pose_parameters=pose_parameters,
    scaling_parameters=scaling_parameters,
    blend_parameters=blend_parameters,
)

# vertices: [B, num_vertices, 3]
# skel_states: [B, num_joints, 8] (tx, ty, tz, qx, qy, qz, qw, s)
```

### Visualization

We provide a simple interactive visualization script based on [viser](https://github.com/nerfstudio-project/viser). It launches a web-based GUI where you can adjust pose, scaling, and blend shape parameters via sliders and see the hand mesh update in real time.

```shell
# Install viser
pip install viser

# Visualize the left hand (LOD 0)
python vis_mhr_hand.py --ckpt_file mhr_hand_ckpt/left_lod0.pth
```

## Model Parameters

### Pose Parameters (`pose_parameters`)

- **Shape**: `[B, num_pose_parameters]`
- **Description**: Joint angles controlling hand articulation

### Scaling Parameters (`scaling_parameters`)

- **Shape**: `[B, num_scaling_parameters]` or `[num_scaling_parameters,]`
- **Description**: Joint scaling factors

### Blend Parameters (`blend_parameters`)

- **Shape**: `[B, num_blend_parameters]` or `[num_blend_parameters,]`
- **Description**: Identity blend shape coefficients controlling hand shape

## Advanced: Pruning MHR to MHR_Hand

The script `prune_MHR_to_pytorch.py` is used to extract hand components from the full MHR model and export them as standalone PyTorch checkpoints. This is how the checkpoints in `mhr_hand_ckpt/` were generated.

To run the pruning script, you need the original MHR assets (see [MHR README](https://github.com/facebookresearch/MHR/blob/main/README.md) for details):

```shell
# Install pymomentum-gpu for pruning
conda install -y -c conda-forge pymomentum-gpu==0.1.108

# Run the pruning script
python prune_MHR_to_pytorch.py --asset_dir MHR/assets --save_dir mhr_hand_ckpt
```

## Testing

### Pruning Consistency Test

`test_prune_MHR_to_pytorch.py` validates that the pruned MHR_Hand model produces the same outputs as the original MHR model for the corresponding hand region:

```shell
python test_prune_MHR_to_pytorch.py --asset_dir MHR/assets
```

### Optimization Test

`test_optimization.py` verifies that MHR_Hand is fully differentiable by optimizing pose, scaling, and blend parameters to fit a random target mesh:

```shell
python test_optimization.py --ckpt_dir mhr_hand_ckpt
```

## Project Structure

```
MHR_Hand/
├── mhr_hand_ckpt/                    # Ready-to-use MHR-Hand checkpoints
│   ├── left_lod0.pth
│   ├── left_lod1.pth
│   ├── right_lod0.pth
│   └── right_lod1.pth
├── mhr_hand.py                       # MHR_Hand model implementation
├── vis_mhr_hand.py                   # Interactive visualization script
├── prune_MHR_to_pytorch.py           # Script to prune MHR into MHR_Hand checkpoints
├── test_optimization.py              # Optimization test
└── test_prune_MHR_to_pytorch.py      # Pruning consistency test (MHR_Hand vs MHR)
```

## License

This project builds upon [MHR](https://github.com/facebookresearch/MHR), which is licensed under the Apache Software License 2.0.

## Citation

If you use MHR-Hand in your research, please cite the original MHR paper and possibly our paper as well:

```bibtex
@misc{MHR:2025,
      title={MHR: Momentum Human Rig},
      author={Aaron Ferguson and Ahmed A. A. Osman and Berta Bescos and Carsten Stoll and Chris Twigg and Christoph Lassner and David Otte and Eric Vignola and Fabian Prada and Federica Bogo and Igor Santesteban and Javier Romero and Jenna Zarate and Jeongseok Lee and Jinhyung Park and Jinlong Yang and John Doublestein and Kishore Venkateshan and Kris Kitani and Ladislav Kavan and Marco Dal Farra and Matthew Hu and Matthew Cioffi and Michael Fabris and Michael Ranieri and Mohammad Modarres and Petr Kadlecek and Rawal Khirodkar and Rinat Abdrashitov and Romain Prévost and Roman Rajbhandari and Ronald Mallet and Russell Pearsall and Sandy Kao and Sanjeev Kumar and Scott Parrish and Shoou-I Yu and Shunsuke Saito and Takaaki Shiratori and Te-Li Wang and Tony Tung and Yichen Xu and Yuan Dong and Yuhua Chen and Yuanlu Xu and Yuting Ye and Zhongshi Jiang},
      year={2025},
      eprint={2511.15586},
      archivePrefix={arXiv},
      primaryClass={cs.GR},
      url={https://arxiv.org/abs/2511.15586},
}
```

```bibtex
@misc{luo2026t800,
      title={T-800: An 800 Hz Data Glove for Precise Hand Gesture Tracking}, 
      author={Haoyang Luo and Zihang Zhao and Leiyao Cui and Saiyao Zhang and Liu Yang and Zhi Han and Xiyuan Tang and Yixin Zhu},
      year={2026},
      eprint={2603.26403},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2603.26403}, 
}
```
