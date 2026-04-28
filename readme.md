# rLogCenter: Learning Deep Discriminative Embeddings via Joint Rescaled Features and Log-Probability Centers

**Pytorch implementation of rLogCenter**


## 🔬 Introduction
This archive contains all the materials (codes, scripts, datasets) that are used to reproduce the results of **rLogCenter**.
rLogCenter is a novel loss function that addresses two key challenges in deep learning:
1. **Overfitting mitigation**: By learning log-probability centers instead of feature centers
2. **Discriminative power enhancement**: By rescaling deep embeddings to maximize inter-class separability

The proposed rLogCenter loss integrates:
- **LogCenter Loss**: Smooths the posterior probability distribution by learning centers in log-probability space
- **Feature Rescaling**: Introduces a scale parameter to control the norm of deep embeddings

Corresponding to the sections of original paper, this archive has four folders: Datasets, Toy_Examples, Image_Classification and Face_Verification.
1) **Datasets** (too large to upload) include all the datasets utilized in the paper. In particular, MNIST for toy examples; CIFAR10, CIFAR100 and Tiny ImageNet for image classification; CASIA-WebFace, Labled in the Wild (LFW) and YouTube Face (YTF) for face verification.
2) **Toy_Examples** contains source codes to generate the illustrations. 
3) **Image_Classification** contains source codes to reproduce the results of section 4.2. 
4) **Face_Verification** contains source codes to replicate results of section 4.3


## 🎯Key Contributions

1. **Theoretical Analysis**: First theoretical analysis of angular margin and scale parameters in softmax-based losses
2. **LogCenter Loss**: A novel approach to smooth probability distributions and relieve overfitting
3. **Feature Rescaling**: Geometrically interpretable scale parameter for enhancing inter-class separability
4. **State-of-the-Art Performance**: Achieves competitive results on both image classification and face verification tasks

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




## 🛠️Installation
### Basic Requirements
------------

- Deep Learning Platform:  PyTorch 0.4.0
- OS:  Ubuntu 16.04
- Language:  Python 2.7
- CUDA:  8.0

------------

### Python and Pytorch installation:
Recommend to use Anaconda2. https://www.anaconda.com/distribution/#linux
For any package need in the codes, just use command (in the case of networking):
conda install package_name


```bash
# Clone the repository
git clone https://github.com/BigFlyTea/rLogCenter.git
cd rLogCenter

# Install required packages
pip install -r requirements.txt
```


Pytorch installation
Following the official website: https://pytorch.org/get-started/previous-versions/
```bash
conda install pytorch=0.4.0 cuda80 -c pytorch
```

### CUDA installation:
Following the official website:https.//docs.nvidia.com/cuda/pdf/CUDA_Installation_Guide_Linux.pdf



 


## Image Classification
This is the collection of codes in section 4.2 image classification experiments.
Thanks to Wei YANG, our image classification codes are modified from his excellent work.
## Usage
After successfully completing the requirments and installation. We can train the CNNs or evaluate rLogCenter based our models.

### Training
Train network from begining.
We give the commands used for training various CNNs in the original paper. And all the paprameters are set to the values corresponding to the paper.
--rescale is the paprameter for rescaling deep features 
--lambda_b is the parameter for balancing the softmax loss and rLogCenter
To directly run the command, one should change datasets path in the datalodaer firt. Otherwise it will download itself or occurs an error.

#### CIFAR-10
```python
# AlexNet
# ablation
# softmax
python cifar100.py -a alexnet --classifier_type L --dataset cifar10  --data /data/dataset/  --checkpoint checkpoints/cifar10/alexnet_softmax --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 1.0 --lambda_b 1e-3 --gpu-id 0
#center
python cifar100.py -a alexnet --centerloss True --classifier_type L --dataset cifar10  --data /data/dataset/  --checkpoint checkpoints/cifar10/alexnet_center_1e-3 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 1.0 --lambda_b 1e-3 --gpu-id 0

#AL
python cifar100.py -a alexnet --classifier_type AL --dataset cifar10  --data /data/dataset/  --checkpoint checkpoints/cifar10/alexnet_AL_3 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 1.0 --lambda_b 0 --gpu-id 0

#MCP
python cifar100.py -a alexnet --classifier_type MCP --dataset cifar10  --data /data/dataset/  --checkpoint checkpoints/cifar10/alexnet_MCP_S30_0.4 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 1.0 --lambda_b 0 --gpu-id 0

#rLogCenter
python cifar100.py -a alexnet --dataset cifar10 --classifier_type C --data /data/dataset/  --checkpoint checkpoints/cifar10/alexnet_2e-4_0.3 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 0.3 --lambda_b 2e-4 --gpu-id 0
```

#### ResNet-20
```python
#rLogCenter
python cifar10.py -a resnet --depth 20 --data /data/dataset/ --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 --rescale 0.6 --lambda_b 0.0001 --checkpoint checkpoints/cifar10/resnet-20_1e-4_0.6 --gpu-id 0

# resnet-56
#rLogCenter
python cifar10.py -a resnet --depth 56 --data /data/dataset/ --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 --rescale 0.5 --lambda_b 0.0001 --checkpoint checkpoints/cifar10/resnet-56_1e-4_0.5 --gpu-id 0

# ResNet-110
#rLogCenter
python cifar10.py -a resnet --depth 110 --data /data/dataset/ --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 --rescale 0.5 --lambda_b 0.00001 --checkpoint checkpoints/cifar10/resnet-110_1e-5_0.5 --gpu-id 0
```


#### CIFAR-100
```python
# AlexNet
#ablation
#softmax
python cifar100.py -a alexnet --classifier_type L --dataset cifar100  --data /data/dataset/ --checkpoint checkpoints/cifar100/alexnet_softmax --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 1.0 --lambda_b 1e-3 --gpu-id 0
#center
python cifar100.py -a alexnet --centerloss True --classifier_type L --dataset cifar100  --data /data/dataset/  --checkpoint checkpoints/cifar100/alexnet_center_1e-3 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 1.0 --lambda_b 1e-3 --gpu-id 0

#AL
python cifar100.py -a alexnet --classifier_type AL --dataset cifar100  --data /data/dataset/  --checkpoint checkpoints/cifar100/alexnet_AL_3 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 1.0 --lambda_b 0 --gpu-id 0

#MCP
python cifar100.py -a alexnet --classifier_type MCP --dataset cifar100  --data /data/dataset/  --checkpoint checkpoints/cifar100/alexnet_MCP_S30_0.4 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 1.0 --lambda_b 0 --gpu-id 0

#rLogCenter
python cifar100.py -a alexnet --dataset cifar100 --classifier_type C --data /data/dataset/  --checkpoint checkpoints/cifar100/alexnet_2e-4_0.3 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 0.3 --lambda_b 2e-4 --gpu-id 0


# VGG_Like
#rLogCenter
#without data augmentation
python cifar100.py -a vgg_like --dataset cifar100 --data /data/dataset/  --dataaug False --checkpoint checkpoints/cifar100/vgg_like_dataaug_1e-5_0.5  --epochs 300 --schedule 150 225 --gamma 0.1 --rescale 0.5 --lambda_b 1e-5 --gpu-id 0
#with data augmentation
python cifar100.py -a vgg_like --dataset cifar100 --data /data/dataset/  --dataaug True --checkpoint checkpoints/cifar100/vgg_like_dataaug_1e-5_0.5  --epochs 300 --schedule 150 225 --gamma 0.1 --rescale 0.5 --lambda_b 1e-5 --gpu-id 0
```

#### ImageNet
```python
# ResNet-50
#softmax
python imagenet.py -a resnet50 --data /data/dataset/ --classifier_type L --epochs 90 --schedule 31 61 --gamma 0.1 -c checkpoints/imagenet/L/resnet50 --rescale 0.5 --lambda_b 1e-5 --gpu-id 0
#rLogCenter
python imagenet.py -a resnet50 --data /data/dataset/ --classifier_type C --epochs 90 --schedule 31 61 --gamma 0.1 -c checkpoints/imagenet/C/resnet50_1e-5_0.5 --rescale 0.5 --lambda_b 1e-5 --gpu-id 0


# ResNet-101
#softmax
python imagenet.py -a resnet101 --data /data/dataset/ --classifier_type C --epochs 90 --schedule 31 61 --gamma 0.1 -c checkpoints/imagenet/L/resnet101 --rescale 0.5 --lambda_b 1e-5 --gpu-id 0
#rLogCenter
python imagenet.py -a resnet101 --data /data/dataset/ --classifier_type C --epochs 90 --schedule 31 61 --gamma 0.1 -c checkpoints/imagenet/C/resnet101_1e-5_0.5 --rescale 0.5 --lambda_b 1e-5 --gpu-id 0
```


#### Evaluation
We provide our training models for evaluation. 
```python
##CIFAR10
#RESNET20
python cifar10.py -a resnet --depth 20  --data /data/dataset/  --resume 'path to the model_best.pth.tar' --evaluate --gpu-id 0

#RESNET56
python cifar10.py -a resnet --depth 56  --data /data/dataset/  --resume 'path to the model_best.pth.tar' --evaluate --gpu-id 0

##CIFAR100
#vgg_like
python cifar100.py -a vgg_like --dataset cifar100  --data /data/dataset/  --resume 'path to the model_best.pth.tar' --evaluate --gpu-id 0

##tiny imagenet

#resnet50
python imagenet.py -a resnet50 --data /data/dataset/  --resume 'path to the checkpoint.pth.tar' --evaluate  --gpu-id 0

#resnet101
python imagenet.py -a resnet101 --data /data/dataset/  --resume 'path to the checkpoint.pth.tar' --evaluate  --gpu-id 0
```

## Face Verification
This is the collection of codes in section 4.3 face verification experiments.
Thanks to Weiyang Liu and Yandong Wen, our Face Preprocessing codes are modified from their excellent work.
### Requirements for Preprocessing
1. Requirements for `Matlab`
2. Requirements for `Caffe` and `matcaffe` (see: [Caffe installation instructions](http://caffe.berkeleyvision.org/installation.html))
3. Requirements for `MTCNN` (see: [MTCNN - face detection & alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment)) 

### Installation
 Build Caffe and matcaffe

```bash
    cd ./tools/caffe-sphereface
    # Now follow the Caffe installation instructions here:
    # http://caffe.berkeleyvision.org/installation.html
    make all -j8 && make matcaffe
```
#### Usage

*After successfully completing the installation, you are ready to run all the following experiments.*

#### Preprocessing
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


#### rLogCenter
```Python
#Train and evaluate on LFW with SphereFace20
#softmax loss
mkdir softmax
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 1.0 --lambda_b 0.0 --save_path ./sphere20/L/  --classifier_type L 2>&1 | tee ./softmax/sphere20_trainlog.log
'''
#Center loss
mkdir centerloss
CUDA_VISIBLE_DEVICES=0 python -u main.py --centerloss True --rescale 1.0 --lambda_b 1e-3 --save_path ./sphere20/Centerloss/  --classifier_type L 2>&1 | tee ./centerloss/sphere20_trainlog.log

#A-softmax
mkdir A-softmax
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 1.0 --lambda_b 0.0 --save_path ./sphere20/AL/  --classifier_type AL 2>&1 | tee ./A-softmax/sphere20_m4_trainlog.log

#CosFace
mkdir cosface
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 1.0 --lambda_b 0.0 --save_path ./sphere20/MCP/  --classifier_type MCP 2>&1 | tee ./cosface/sphere20_s30_m0.35_trainlog.log

#rLogCenter
mkdir rLogCenter
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 0.6 --lambda_b 1e-3 --save_path ./sphere20/C/1e-3_0.5/  --classifier_type C 2>&1 | tee ./rLogCenter/sphere20_1e-3_0.5_trainlog.log
```
#### MYRESNET
```python
#Train
#softmax loss
python IR_train.py --net ir --net_depth 50  --rescale 1.0 --lambda_b 0.0 --classifier_type L --checkpoint ./ir50/L/112_softmax --gpu-id 0

#center loss
python IR_train.py --net ir --net_depth 50  --center_loss True --rescale 1.0 --lambda_b 3e-3 --classifier_type L --checkpoint ./ir50/L/112_center_3e-3 --gpu-id 0

#A-softmax
python IR_train.py --net ir --net_depth 50  --rescale 1.0 --lambda_b 0.0 --classifier_type AL --checkpoint ./ir50/AL/112_m3 --gpu-id 0

#Cosface
python IR_train.py --net ir --net_depth 50  --rescale 1.0 --lambda_b 0.0 --classifier_type MCP --checkpoint ./ir50/MCP/112_s30_m0.4 --gpu-id 0

#Arcface
#Cannot be trained. Still tuning hyper parameter 
python IR_train.py --net ir --net_depth 50 --rescale 1.0 --lambda_b 0.0 --classifier_type AC --checkpoint ./ir50/AC/112_s64_m0.5 --gpu-id 0

#rLogCenter
python IR_train.py --net ir --net_depth 50 --rescale 0.5 --lambda_b 4e-5 --classifier_type C --checkpoint ./ir50/C/112_4e-5_0.5 --gpu-id 0
python IR_train.py --net ir --net_depth 50  --rescale 0.5 --lambda_b 4e-5 --classifier_type XMCP --checkpoint ./ir50/XMCP/112_m0.35_4e-5_0.5 --gpu-id 0
#A-softmax + rLogCenter
python IR_train.py --net ir --net_depth 50 --rescale 0.5 --lambda_b 1e-8 --finetune 'path to the trained A-softmax model' --classifier_type C --checkpoint ./ir50/C/112_1e-5_0.5 --gpu-id 0
#Evaluate
python lfw_eval.py --net ir -depth 50 --model_dir ./ir50/112_1e-4-0.5 --root_path /home/huayue/SPHEREFACE/test/data/lfw-112x112/ --pair /home/huayue/SPHEREFACE/test/data/pairs.txt --gpu-id 0
python ytf_eval.py --net ir -depth 50 --model_dir ./ir50/112_1e-5_0.6/ --root_dir /home/huayue/SPHEREFACE/test/ --data_name ytf_112_linear_3 --gpu-id 0
```

## 📊 Experimental Results

### Image Classification

| Dataset | Model | rLogCenter | Baseline | Improvement |
|---------|-------|------------|----------|-------------|
| CIFAR-10 | ResNet-20 | 7.09% | 8.75% | -1.66% |
| CIFAR-10 | ResNet-56 | 5.37% | 6.97% | -1.60% |
| CIFAR-100 | AlexNet | 22.08% | 25.61% | -3.53% |
| Tiny ImageNet | ResNet-50 | 33.94% | 37.25% | -3.31% |

### Face Verification

| Dataset | Model | rLogCenter | State-of-the-Art |
|---------|-------|------------|------------------|
| LFW | SphereFace20 | 98.92% | 99.42% |
| LFW | ResNet-50 | 99.47% | 99.45% |
| YTF | ResNet-50 | 95.7% | 96.1% |


## 📚 References

[1] Cai, H., Zhang, X., Lan, L., Dong, G., Xu, C., Liu, X., & Luo, Z. (2021). Learning deep discriminative embeddings via joint rescaled features and log-probability centers. Pattern Recognition, 114, 107852.

[2] Wen, Y., Zhang, K., Li, Z., & Qiao, Y. (2016). A discriminative feature learning approach for deep face recognition. ECCV.

[3] Wang, H., Wang, Y., Zhou, Z., Ji, X., Gong, D., Zhou, J., Li, Z., & Liu, W. (2018). CosFace: Large margin cosine loss for deep face recognition. CVPR.

[4] Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). ArcFace: Additive angular margin loss for deep face recognition. CVPR.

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

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please contact:
- Huayue Cai: huayuecai@nudt.edu.cn/huayue_cai@163.com
- Xiang Zhang: zhangxiang08@nudt.edu.cn