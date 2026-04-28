###Face Verification
This is the collection of codes in section 4.3 face verification experiments.

## Requirements for Preprocessing
1. Requirements for `Matlab`
2. Requirements for `Caffe` and `matcaffe` (see: [Caffe installation instructions](http://caffe.berkeleyvision.org/installation.html))
3. Requirements for `MTCNN` (see: [MTCNN - face detection & alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment)) 

## Installation
 Build Caffe and matcaffe

    ```Shell
    cd ./tools/caffe-sphereface
    # Now follow the Caffe installation instructions here:
    # http://caffe.berkeleyvision.org/installation.html
    make all -j8 && make matcaffe
    ```
## Usage

*After successfully completing the installation, you are ready to run all the following experiments.

## Preprocessing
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


##rLogCenter
#Train and evaluate on LFW with SphereFace20
#softmax loss
mkdir softmax
CUDA_VISIBLE_DEVICES=0 python -u main.py --rescale 1.0 --lambda_b 0.0 --save_path ./sphere20/L/  --classifier_type L 2>&1 | tee ./softmax/sphere20_trainlog.log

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

##MYRESNET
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
python lfw_eval.py --net ir -depth 50 --model_dir ./ir50/112_1e-4-0.5/ --root_path /home/huayue/SPHEREFACE/test/data/lfw-112x112/ --pair /home/huayue/SPHEREFACE/test/data/pairs.txt --gpu-id 0
python ytf_eval.py --net ir -depth 50 --model_dir ./ir50/112_1e-5_0.6/ --root_dir /home/huayue/SPHEREFACE/test/ --data_name ytf_112_linear_3 --gpu-id 0


