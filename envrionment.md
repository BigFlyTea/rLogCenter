### Basic Requirements
------------

- Deep Learning Platform:  PyTorch 0.4.0
- OS:  Ubuntu 16.04
- Language:  Python 2.7
- CUDA:  8.0

------------

### Installation
##Python and Pytoch installation:
Recommend to use Anaconda2. https://www.anaconda.com/distribution/#linux
For any package need in the codes, just use command (in the case of networking):
conda install package_name


Pytorch installation
Following the official website: https://pytorch.org/get-started/previous-versions/
conda install pytorch=0.4.0 cuda80 -c pytorch

##CUDA installation:
Following the official website:https.//docs.nvidia.com/cuda/pdf/CUDA_Installation_Guide_Linux.pdf


## Requirements for Face Images Preprocessing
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
