# DCARE: Dynamic Clothed Avatar Reconstruction with Normal-Aware Gaussian Splatting from Monocular Videos
[[`Paper`](https://dca-re.netlify.app/)]
[[`Project page`](https://dca-re.netlify.app/)]
 
<p align="center">
<img src="pic/fig1.png">
<p>

---

## Environment

```shell
Ubuntu: 20.04
Python: 3.8
CUDA: 12.7
We use NVIDIA RTX A6000 GPU for training
```

## Installation

### 1. Clone code
```shell
git clone https://github.com/TianFangzheng/dcare.git
cd dcare
```
### 2. Create a conda environment for this repo
```shell
conda create -n dcare python=3.8
conda activate dcare
```
### 3. Install PyTorch and pytorch3d
```shell
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
```

### 4. Install the rendering module
```shell
pip install lib_render/simple-knn
pip install lib_render/diff-gaussian-rasterization
```
### 5. Install other dependency python packages
```shell
pip install -r requirements.txt
```

## Template model download
### SMPL for human body
Download SMPL v1.1 [SMPL_python_v.1.1.0.zip](https://smpl.is.tue.mpg.de/download.php), put and rename the file under the directory following below structure:
```
PROJECT_ROOT/data/smpl_model
    ├── SMPL_FEMALE.pkl
    ├── SMPL_MALE.pkl
    ├── SMPL_NEUTRAL.pkl
```

## Training and testing on challenging sequences (in the wild)
### 1. Extract mask from video sequence
Split the video into frames and save them as PNG images:
```shell
python utils/video2images.py
```
Use [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) to generate masks. Enter the RVM directory and run a command like:
```shell
python inference.py \
	--variant mobilenetv3 \
	--checkpoint "./rvm_mobilenetv3.pth" \
	--device cuda \
	--input-source "/home/dcare/data/youtube/youtube_10/images/" \
	--output-type png_sequence \
	--output-composition "/home/dcare/data/0youtube/youtube_10/masks/" \
	--output-video-mbps 4 \
	--seq-chunk 12
```
### 2. Obtain camera parameters and human pose
Use [ReFit]( https://github.com/yufu-wang/ReFit) to extract camera parameters and SMPL parameters:
```shell
cd ReFit
python scripts/process_folder.py
```

### 3. Generate human normals
Download and configure [ECON](https://github.com/YuliangXiu/ECON) models, and place them under:  
<details>
<summary> PROJECT_ROOT/normal_econ/data/ </summary>

```text
├── ckpt
│   ├── ifnet.ckpt
│   └── normal.ckpt
├── HPS
│   ├── pixie_data
│   │   ├── flame2smplx_tex_1024.npy
│   │   ├── MANO_SMPLX_vertex_ids.pkl
│   │   ├── pixie_model.tar
│   │   ├── smplx_extra_joints.yaml
│   │   ├── SMPL-X__FLAME_vertex_ids.npy
│   │   ├── smplx_hand.obj
│   │   ├── SMPLX_NEUTRAL_2020.npz
│   │   ├── SMPL_X_template_FLAME_uv.obj
│   │   ├── smplx_tex.obj
│   │   ├── smplx_tex.png
│   │   ├── SMPLX_to_J14.pkl
│   │   ├── uv_face_eye_mask.png
│   │   └── uv_face_mask.png
│   └── pymafx_data
│       ├── cube_parts.npy
│       ├── gmm_08.pkl
│       ├── J_regressor_extra.npy
│       ├── J_regressor_h36m.npy
│       ├── mano_downsampling.npz
│       ├── partial_mesh
│       │   ├── smpl_arm_vids.npz
│       │   ├── smpl_face_vids.npz
│       │   ├── smpl_forearm_vids.npz
│       │   ├── smpl_larm_vids.npz
│       │   ├── smpl_lhand_vids.npz
│       │   ├── smpl_lwrist_vids.npz
│       │   ├── smpl_rarm_vids.npz
│       │   ├── smpl_rhand_vids.npz
│       │   ├── smpl_rwrist_vids.npz
│       │   ├── smplx_arm_vids.npz
│       │   ├── smplx_face_vids.npz
│       │   ├── smplx_forearm_vids.npz
│       │   ├── smplx_larm_vids.npz
│       │   ├── smplx_lhand_vids.npz
│       │   ├── smplx_lwrist_vids.npz
│       │   ├── smplx_rarm_vids.npz
│       │   ├── smplx_rhand_vids.npz
│       │   └── smplx_rwrist_vids.npz
│       ├── PyMAF-X_model_checkpoint.pt
│       ├── README.md
│       ├── smpl
│       │   ├── model_transfer
│       │   │   └── smplx_to_smpl.pkl
│       │   ├── SMPL_NEUTRAL.pkl
│       │   └── SMPLX_NEUTRAL.npz
│       ├── smpl_downsampling.npz
│       ├── smpl_mean_params.npz
│       ├── train.h5
│       └── vertex_texture.npy
└── smpl_related
    ├── models
    │   ├── smpl
    │   │   ├── __init__.py
    │   │   ├── SMPL_FEMALE.pkl
    │   │   ├── SMPL_MALE.pkl
    │   │   └── SMPL_NEUTRAL.pkl
    │   └── smplx
    │       ├── SMPLX_FEMALE.npz
    │       ├── SMPLX_FEMALE.pkl
    │       ├── SMPLX_MALE.npz
    │       ├── SMPLX_MALE.pkl
    │       ├── SMPLX_NEUTRAL.npz
    │       ├── SMPLX_NEUTRAL.pkl
    │       ├── smplx_npz.zip
    │       └── version.txt
    └── smpl_data
        ├── eyeball_fid.npy
        ├── fill_mouth_fid.npy
        ├── FLAME_face_mask_ids.npy
        ├── FLAME_SMPLX_vertex_ids.npy
        ├── MANO_SMPLX_vertex_ids.pkl
        ├── smpl_faces.npy
        ├── smpl_verts.npy
        ├── smplx_cmap.npy
        ├── smplx_faces.npy
        ├── smplx_to_smpl.pkl
        ├── smplx_vertex_lmkid.npy
        └── smplx_verts.npy
```
</details> 

Remove the background:
```shell
cd PROJECT_ROOT/normal_econ/apps
python rm_background.py
```
Extract normal maps and save them as .npy files:
```shell
python normalinfer.py
```


### 4. Train the codebook
```shell
cd ../../vqvae
python main.py
```
### 5. Training and testing
```shell
cd ..
python challenge.py
```


## Training and testing on general sequences (PeopleSnapshot & ZJU-MoCap)
### 1. Dataset Download
Download ‘ZJU-MoCap’ from [Instant-nvr](https://github.com/zju3dv/instant-nvr). your folder structure should look like this:

```text
PROJECT_ROOT/data/
├── smpl-meta
│   ...
│   └── SMPL_NEUTRAL.pkl
└── zju_mocap
  ├── my_377
  ├── ...
  └── my_394
```
Download 'PeopleSnapshot' from [PeopleSnapshot](https://graphics.tu-bs.de/people-snapshot) (used in [InstantAvatar](https://github.com/tijiang13/InstantAvatar)).  
After downloading and extracting, preprocess the dataset with:

```shell
bash utils/preprocess_people_snapshot.sh
```
### 2. Training and testing
```shell
python peoplesnapshot.py
python zjumocap.py
```


## Acknowledgement
The code is mainly encouraged by [GART]( https://github.com/JiahuiLei/GART), [ECON](https://github.com/YuliangXiu/ECON) , [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting), [ReFit]( https://github.com/yufu-wang/ReFit), [Instant-nvr](https://github.com/zju3dv/instant-nvr), [InstantAvatar](https://github.com/tijiang13/InstantAvatar), [GaussianAvatar]( https://github.com/aipixel/GaussianAvatar), [SVAD](https://github.com/yc4ny/SVAD).

### Citation
```
@inproceedings{lei2024gart,
  title={Gart: Gaussian articulated template models},
  author={Lei, Jiahui and Wang, Yufu and Pavlakos, Georgios and Liu, Lingjie and Daniilidis, Kostas},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={19876--19887},
  year={2024}
}

@inproceedings{xiu2023econ,
  title={Econ: Explicit clothed humans optimized via normal integration},
  author={Xiu, Yuliang and Yang, Jinlong and Cao, Xu and Tzionas, Dimitrios and Black, Michael J},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={512--523},
  year={2023}
}

@inproceedings{lin2022robust,
  title={Robust high-resolution video matting with temporal guidance},
  author={Lin, Shanchuan and Yang, Linjie and Saleemi, Imran and Sengupta, Soumyadip},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages={238--247},
  year={2022}
}

@inproceedings{wang2023refit,
  title={Refit: Recurrent fitting network for 3d human recovery},
  author={Wang, Yufu and Daniilidis, Kostas},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={14644--14654},
  year={2023}
}

@inproceedings{geng2023learning,
  title={Learning neural volumetric representations of dynamic humans in minutes},
  author={Geng, Chen and Peng, Sida and Xu, Zhen and Bao, Hujun and Zhou, Xiaowei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={8759--8770},
  year={2023}
}

@inproceedings{jiang2023instantavatar,
  title={Instantavatar: Learning avatars from monocular video in 60 seconds},
  author={Jiang, Tianjian and Chen, Xu and Song, Jie and Hilliges, Otmar},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={16922--16932},
  year={2023}
}

@inproceedings{hu2024gaussianavatar,
  title={Gaussianavatar: Towards realistic human avatar modeling from a single video via animatable 3d gaussians},
  author={Hu, Liangxiao and Zhang, Hongwen and Zhang, Yuxiang and Zhou, Boyao and Liu, Boning and Zhang, Shengping and Nie, Liqiang},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={634--644},
  year={2024}
}

@inproceedings{choi2025svad,
  title={SVAD: From Single Image to 3D Avatar via Synthetic Data Generation with Video Diffusion and Data Augmentation},
  author={Choi, Yonwoo},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={3137--3147},
  year={2025}
}
```
