# rLogCenter: Learning Deep Discriminative Embeddings via Joint Rescaled Features and Log-Probability Centers

> **PyTorch implementation of rLogCenter** - A novel loss function for deep learning

---

## � Table of Contents

- [Introduction](#introduction)
- [Key Contributions](#key-contributions)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Image Classification](#image-classification)
- [Face Verification](#face-verification)
- [Experimental Results](#experimental-results)
- [References](#references)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## 🔬 Introduction

This archive contains all the materials (codes, scripts, datasets) used to reproduce the results of **rLogCenter**. 

rLogCenter addresses two key challenges in deep learning:

| Challenge | Solution |
|-----------|----------|
| **Overfitting mitigation** | Learning log-probability centers instead of feature centers |
| **Discriminative power enhancement** | Rescaling deep embeddings to maximize inter-class separability |

The proposed rLogCenter loss integrates:

- **LogCenter Loss**: Smooths the posterior probability distribution by learning centers in log-probability space.
![图片](Toy_Examples/fig_1_00.png)
- **Feature Rescaling**: Introduces a scale parameter to control the norm of deep embeddings
![图片](Toy_Examples/fig_3_00.png)

### Archive Structure

This repository contains four folders corresponding to different sections of the original paper:

1. **Datasets** (not included due to size): MNIST, CIFAR10, CIFAR100, Tiny ImageNet, CASIA-WebFace, LFW, YTF
2. **Toy_Examples**: Include all the illustrations in the paper
3. **Image_Classification**: Source codes to reproduce section 4.2 results
4. **Face_Verification**: Source codes to replicate section 4.3 results

---

## 🎯 Key Contributions

1. **Theoretical Analysis**: First theoretical analysis of angular margin and scale parameters in softmax-based losses
2. **LogCenter Loss**: A novel approach to smooth probability distributions and relieve overfitting
3. **Feature Rescaling**: Geometrically interpretable scale parameter for enhancing inter-class separability
4. **State-of-the-Art Performance**: Achieves competitive results on both image classification and face verification tasks

---

## 📁 Project Structure

```
rLogCenter/
├── Image_Classification/     # Image classification experiments
│   ├── cifar10.py           # CIFAR-10 training script
│   ├── cifar100.py          # CIFAR-100 training script
│   ├── imagenet.py          # Tiny ImageNet training script
│   ├── models/              # Model definitions
│   └── utils/               # Utility functions
├── Face_Verification/       # Face verification experiments
│   ├── rLogCenter/          # SphereFace implementation
│   ├── MYRESNET/            # ResNet implementation
│   └── preprocess/          # Face preprocessing scripts
├── requirements.txt         # Required packages
└── README.md               # This file
```

---

## 🛠️ Installation

### Basic Requirements

| Component | Version |
|-----------|---------|
| Deep Learning Platform | PyTorch 0.4.0 |
| OS | Ubuntu 16.04 |
| Language | Python 2.7 |
| CUDA | 8.0 |

### Step 1: Clone Repository

```bash
git clone https://github.com/BigFlyTea/rLogCenter.git
cd rLogCenter
```

### Step 2: Install Dependencies

```bash
# Install required packages
pip install -r requirements.txt
```

### Step 3: Install PyTorch

```bash
conda install pytorch=0.4.0 cuda80 -c pytorch
```

> **Note**: For detailed PyTorch installation instructions, visit [PyTorch Previous Versions](https://pytorch.org/get-started/previous-versions/)

### Step 4: Install CUDA

Follow the official guide: [CUDA Installation Guide](https://docs.nvidia.com/cuda/pdf/CUDA_Installation_Guide_Linux.pdf)

---

## 🖼️ Image Classification

This section contains codes for section 4.2 (image classification experiments). Modified from Wei YANG's excellent work.

### Training Commands
Train network from begining. We give the commands used for training various CNNs in the original paper. And all the paprameters are set to the values corresponding to the paper. --rescale is the paprameter for rescaling deep features --lambda_b is the parameter for balancing the softmax loss and rLogCenter To directly run the command, one should change datasets path in the datalodaer firt. Otherwise it will download itself or occurs an error.

#### CIFAR-10

```bash
# AlexNet - Softmax
python cifar100.py -a alexnet --classifier_type L --dataset cifar10 \
    --data /data/dataset/ --checkpoint checkpoints/cifar10/alexnet_softmax \
    --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4 \
    --rescale 1.0 --lambda_b 1e-3 --gpu-id 0

# AlexNet - Center Loss
python cifar100.py -a alexnet --centerloss True --classifier_type L --dataset cifar10 \
    --data /data/dataset/ --checkpoint checkpoints/cifar10/alexnet_center_1e-3 \
    --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4 \
    --rescale 1.0 --lambda_b 1e-3 --gpu-id 0

# AlexNet - A-Softmax
python cifar100.py -a alexnet --classifier_type AL --dataset cifar10 \
    --data /data/dataset/ --checkpoint checkpoints/cifar10/alexnet_AL_3 \
    --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4 \
    --rescale 1.0 --lambda_b 0 --gpu-id 0

# AlexNet - CosFace (MCP)
python cifar100.py -a alexnet --classifier_type MCP --dataset cifar10 \
    --data /data/dataset/ --checkpoint checkpoints/cifar10/alexnet_MCP_S30_0.4 \
    --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4 \
    --rescale 1.0 --lambda_b 0 --gpu-id 0

# AlexNet - rLogCenter
python cifar100.py -a alexnet --dataset cifar10 --classifier_type C \
    --data /data/dataset/ --checkpoint checkpoints/cifar10/alexnet_2e-4_0.3 \
    --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4 \
    --rescale 0.3 --lambda_b 2e-4 --gpu-id 0
```

#### ResNet Models

```bash
# ResNet-20 - rLogCenter
python cifar10.py -a resnet --depth 20 --data /data/dataset/ \
    --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 \
    --rescale 0.6 --lambda_b 0.0001 --checkpoint checkpoints/cifar10/resnet-20_1e-4_0.6 \
    --gpu-id 0

# ResNet-56 - rLogCenter
python cifar10.py -a resnet --depth 56 --data /data/dataset/ \
    --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 \
    --rescale 0.5 --lambda_b 0.0001 --checkpoint checkpoints/cifar10/resnet-56_1e-4_0.5 \
    --gpu-id 0

# ResNet-110 - rLogCenter
python cifar10.py -a resnet --depth 110 --data /data/dataset/ \
    --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 \
    --rescale 0.5 --lambda_b 0.00001 --checkpoint checkpoints/cifar10/resnet-110_1e-5_0.5 \
    --gpu-id 0
```

#### CIFAR-100

```bash
# AlexNet - rLogCenter
python cifar100.py -a alexnet --dataset cifar100 --classifier_type C \
    --data /data/dataset/ --checkpoint checkpoints/cifar100/alexnet_2e-4_0.3 \
    --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4 \
    --rescale 0.3 --lambda_b 2e-4 --gpu-id 0

# VGG_Like - rLogCenter (without data augmentation)
python cifar100.py -a vgg_like --dataset cifar100 --data /data/dataset/ \
    --dataaug False --checkpoint checkpoints/cifar100/vgg_like_dataaug_1e-5_0.5 \
    --epochs 300 --schedule 150 225 --gamma 0.1 \
    --rescale 0.5 --lambda_b 1e-5 --gpu-id 0

# VGG_Like - rLogCenter (with data augmentation)
python cifar100.py -a vgg_like --dataset cifar100 --data /data/dataset/ \
    --dataaug True --checkpoint checkpoints/cifar100/vgg_like_dataaug_1e-5_0.5 \
    --epochs 300 --schedule 150 225 --gamma 0.1 \
    --rescale 0.5 --lambda_b 1e-5 --gpu-id 0
```

#### Tiny ImageNet

```bash
# ResNet-50 - Softmax
python imagenet.py -a resnet50 --data /data/dataset/ --classifier_type L \
    --epochs 90 --schedule 31 61 --gamma 0.1 -c checkpoints/imagenet/L/resnet50 \
    --rescale 0.5 --lambda_b 1e-5 --gpu-id 0

# ResNet-50 - rLogCenter
python imagenet.py -a resnet50 --data /data/dataset/ --classifier_type C \
    --epochs 90 --schedule 31 61 --gamma 0.1 -c checkpoints/imagenet/C/resnet50_1e-5_0.5 \
    --rescale 0.5 --lambda_b 1e-5 --gpu-id 0

# ResNet-101 - Softmax
python imagenet.py -a resnet101 --data /data/dataset/ --classifier_type C \
    --epochs 90 --schedule 31 61 --gamma 0.1 -c checkpoints/imagenet/L/resnet101 \
    --rescale 0.5 --lambda_b 1e-5 --gpu-id 0

# ResNet-101 - rLogCenter
python imagenet.py -a resnet101 --data /data/dataset/ --classifier_type C \
    --epochs 90 --schedule 31 61 --gamma 0.1 -c checkpoints/imagenet/C/resnet101_1e-5_0.5 \
    --rescale 0.5 --lambda_b 1e-5 --gpu-id 0
```

### Evaluation Commands

```bash
# CIFAR-10 - ResNet-20
python cifar10.py -a resnet --depth 20 --data /data/dataset/ \
    --resume 'path to the model_best.pth.tar' --evaluate --gpu-id 0

# CIFAR-10 - ResNet-56
python cifar10.py -a resnet --depth 56 --data /data/dataset/ \
    --resume 'path to the model_best.pth.tar' --evaluate --gpu-id 0

# CIFAR-100 - VGG_Like
python cifar100.py -a vgg_like --dataset cifar100 --data /data/dataset/ \
    --resume 'path to the model_best.pth.tar' --evaluate --gpu-id 0

# Tiny ImageNet - ResNet-50
python imagenet.py -a resnet50 --data /data/dataset/ \
    --resume 'path to the checkpoint.pth.tar' --evaluate --gpu-id 0

# Tiny ImageNet - ResNet-101
python imagenet.py -a resnet101 --data /data/dataset/ \
    --resume 'path to the checkpoint.pth.tar' --evaluate --gpu-id 0
```

---

## 👤 Face Verification

This section contains codes for section 4.3 (face verification experiments). Modified from Weiyang Liu and Yandong Wen's excellent work.

### Preprocessing Requirements

1. **Matlab** - For face detection and alignment
2. **Caffe & matcaffe** - [Installation Instructions](http://caffe.berkeleyvision.org/installation.html)
3. **MTCNN** - [Face Detection & Alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment)

### Install Caffe and matcaffe

```bash
cd ./tools/caffe-sphereface
# Follow Caffe installation instructions:
# http://caffe.berkeleyvision.org/installation.html
make all -j8 && make matcaffe
```

### Preprocessing

**Note:** In this part, we assume you are in the directory **`./Face_Verification/preprocess/`**
1. Download the training set (`CASIA-WebFace`) and test set (`LFW`) and place them in **`data/`**.
    ```Shell    
mv /your_path/CASIA_WebFace  data/  
./code/get_lfw.sh   
tar xvf data/lfw.tgz -C data/   
```    
Please make sure that the directory of **`data/`** contains two datasets.    
2. Detect faces and facial landmarks in CAISA-WebFace and LFW datasets using `MTCNN` (see: [MTCNN - face detection & alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment)).
    ```Matlab   
# In Matlab Command Window  
run code/face_detect_demo.m 
```    
This will create a file `dataList.mat` in the directory of **`result/`**.
3. Align faces to a canonical pose using similarity transformation.
    ```Matlab   
# In Matlab Command Window      
run code/face_align_demo.m      
```    
This will create two folders (**`CASIA-WebFace-112X112/`** and **`lfw-112X112/`**) in the directory of **`result/`**, containing the aligned face images.

### Training Commands

#### SphereFace20

```bash
# Softmax Loss
mkdir -p softmax
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 1.0 --lambda_b 0.0 \
    --save_path ./sphere20/L/ --classifier_type L \
    2>&1 | tee ./softmax/sphere20_trainlog.log

# Center Loss
mkdir -p centerloss
CUDA_VISIBLE_DEVICES=0 python -u main.py --centerloss True --rescale 1.0 --lambda_b 1e-3 \
    --save_path ./sphere20/Centerloss/ --classifier_type L \
    2>&1 | tee ./centerloss/sphere20_trainlog.log

# A-Softmax
mkdir -p A-softmax
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 1.0 --lambda_b 0.0 \
    --save_path ./sphere20/AL/ --classifier_type AL \
    2>&1 | tee ./A-softmax/sphere20_m4_trainlog.log

# CosFace
mkdir -p cosface
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 1.0 --lambda_b 0.0 \
    --save_path ./sphere20/MCP/ --classifier_type MCP \
    2>&1 | tee ./cosface/sphere20_s30_m0.35_trainlog.log

# rLogCenter
mkdir -p rLogCenter
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 0.6 --lambda_b 1e-3 \
    --save_path ./sphere20/C/1e-3_0.5/ --classifier_type C \
    2>&1 | tee ./rLogCenter/sphere20_1e-3_0.5_trainlog.log
```

#### ResNet-50 (MYRESNET)

```bash
# Softmax Loss
python IR_train.py --net ir --net_depth 50 --rescale 1.0 --lambda_b 0.0 \
    --classifier_type L --checkpoint ./ir50/L/112_softmax --gpu-id 0

# Center Loss
python IR_train.py --net ir --net_depth 50 --center_loss True --rescale 1.0 --lambda_b 3e-3 \
    --classifier_type L --checkpoint ./ir50/L/112_center_3e-3 --gpu-id 0

# A-Softmax
python IR_train.py --net ir --net_depth 50 --rescale 1.0 --lambda_b 0.0 \
    --classifier_type AL --checkpoint ./ir50/AL/112_m3 --gpu-id 0

# CosFace
python IR_train.py --net ir --net_depth 50 --rescale 1.0 --lambda_b 0.0 \
    --classifier_type MCP --checkpoint ./ir50/MCP/112_s30_m0.4 --gpu-id 0

# ArcFace (tuning)
python IR_train.py --net ir --net_depth 50 --rescale 1.0 --lambda_b 0.0 \
    --classifier_type AC --checkpoint ./ir50/AC/112_s64_m0.5 --gpu-id 0

# rLogCenter
python IR_train.py --net ir --net_depth 50 --rescale 0.5 --lambda_b 4e-5 \
    --classifier_type C --checkpoint ./ir50/C/112_4e-5_0.5 --gpu-id 0

# rLogCenter (XMCP)
python IR_train.py --net ir --net_depth 50 --rescale 0.5 --lambda_b 4e-5 \
    --classifier_type XMCP --checkpoint ./ir50/XMCP/112_m0.35_4e-5_0.5 --gpu-id 0

# A-Softmax + rLogCenter (finetune)
python IR_train.py --net ir --net_depth 50 --rescale 0.5 --lambda_b 1e-8 \
    --finetune 'path to the trained A-softmax model' --classifier_type C \
    --checkpoint ./ir50/C/112_1e-5_0.5 --gpu-id 0
```

### Evaluation Commands

```bash
# LFW Evaluation
python lfw_eval.py --net ir --depth 50 --model_dir ./ir50/112_1e-4-0.5 \
    --root_path /home/huayue/SPHEREFACE/test/data/lfw-112x112/ \
    --pair /home/huayue/SPHEREFACE/test/data/pairs.txt --gpu-id 0

# YTF Evaluation
python ytf_eval.py --net ir --depth 50 --model_dir ./ir50/112_1e-5_0.6/ \
    --root_dir /home/huayue/SPHEREFACE/test/ --data_name ytf_112_linear_3 --gpu-id 0
```

---

## 📊 Experimental Results

### Image Classification

| Dataset | Model | rLogCenter Error | Baseline Error | Improvement |
|---------|-------|------------------|----------------|-------------|
| CIFAR-10 | ResNet-20 | 7.09% | 8.75% | -1.66% |
| CIFAR-10 | ResNet-56 | 5.37% | 6.97% | -1.60% |
| CIFAR-100 | AlexNet | 22.08% | 25.61% | -3.53% |
| Tiny ImageNet | ResNet-50 | 33.94% | 37.25% | -3.31% |

### Face Verification

| Dataset | Model | rLogCenter Accuracy | State-of-the-Art |
|---------|-------|---------------------|------------------|
| LFW | SphereFace20 | 98.92% | 99.42% |
| LFW | ResNet-50 | 99.47% | 99.45% |
| YTF | ResNet-50 | 95.7% | 96.1% |

---

## 📚 References

[1] Cai, H., Zhang, X., Lan, L., Dong, G., Xu, C., Liu, X., & Luo, Z. (2021). Learning deep discriminative embeddings via joint rescaled features and log-probability centers. Pattern Recognition, 114, 107852.

[2] Wen, Y., Zhang, K., Li, Z., & Qiao, Y. (2016). A discriminative feature learning approach for deep face recognition. ECCV.

[3] Wang, H., Wang, Y., Zhou, Z., Ji, X., Gong, D., Zhou, J., Li, Z., & Liu, W. (2018). CosFace: Large margin cosine loss for deep face recognition. CVPR.

[4] Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). ArcFace: Additive angular margin loss for deep face recognition. CVPR.

---

## 📝 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{cai2021learning,
  title={Learning deep discriminative embeddings via joint rescaled features and log-probability centers},
  author={Cai, Huayue and Zhang, Xiang and Lan, Long and Dong, Guohua and Xu, Chuanfu and Liu, Xinwang and Luo, Zhigang},
  journal={Pattern Recognition},
  volume={114},
  pages={107852},
  year={2021},
  publisher={Elsevier}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📧 Contact

For questions or issues, please contact:
- Huayue Cai: huayuecai@nudt.edu.cn / huayue_cai@163.com
- Xiang Zhang: zhangxiang08@nudt.edu.cn

---

*Last updated: 2021 | Version: 1.0*