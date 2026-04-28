###Image Classification
This is the collection of codes in section 4.2 image classification experiments.
Thanks to Wei YANG, our image classification codes are modified from his excellent work.
## Usage
After successfully completing the requirments and installation. We can train the CNNs or evaluate rLogCenter based our models.

## Training
Train network from begining.
We give the commands used for training various CNNs in the original paper. And all the paprameters are set to the values corresponding to the paper.
--rescale is the paprameter for rescaling deep features 
--lambda_b is the parameter for balancing the softmax loss and rLogCenter
To directly run the command, one should change datasets path in the datalodaer first. Otherwise it will download itself or occurs an error.

## CIFAR-10
# ResNet-20
#rLogCenter
python cifar10.py -a resnet --depth 20 --data /data/dataset/ --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 --rescale 0.6 --lambda_b 0.0001 --checkpoint checkpoints/cifar10/resnet-20_1e-4_0.6 --gpu-id 0

# resnet-56
#rLogCenter
python cifar10.py -a resnet --depth 56 --data /data/dataset/ --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 --rescale 0.5 --lambda_b 0.0001 --checkpoint checkpoints/cifar10/resnet-56_1e-4_0.5 --gpu-id 0

# ResNet-110
#rLogCenter
python cifar10.py -a resnet --depth 110 --data /data/dataset/ --epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 --rescale 0.5 --lambda_b 0.00001 --checkpoint checkpoints/cifar10/resnet-110_1e-5_0.5 --gpu-id 0



## CIFAR-100

# AlexNet
#rLogCenter
python cifar100.py -a alexnet --dataset cifar100  --data /data/dataset/ --dataaug True --checkpoint checkpoints/cifar100/alexnet_8e-4_0.3 --epochs 164 --schedule 81 122 --gamma 0.1 --wd 5e-4  --rescale 0.3 --lambda_b 8e-4 --gpu-id 0


# VGG_Like
#rLogCenter
#without data augmentation
python cifar100.py -a vgg_like --dataset cifar100 --data /data/dataset/  --dataaug False --checkpoint checkpoints/cifar100/vgg_like_dataaug_1e-5_0.5  --epochs 300 --schedule 150 225 --gamma 0.1 --rescale 0.5 --lambda_b 1e-5 --gpu-id 0
#with data augmentation
python cifar100.py -a vgg_like --dataset cifar100 --data /data/dataset/  --dataaug True --checkpoint checkpoints/cifar100/vgg_like_dataaug_1e-5_0.5  --epochs 300 --schedule 150 225 --gamma 0.1 --rescale 0.5 --lambda_b 1e-5 --gpu-id 0


## ImageNet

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



##Evaluation
We provide our training models for evaluation. 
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
