#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Example script for training ResNet-20 on CIFAR-10 with rLogCenter loss.

This script demonstrates how to use the rLogCenter loss function for image classification.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ResNet-20 on CIFAR-10 with rLogCenter')
    parser.add_argument('--data', type=str, default='/data/dataset/', 
                        help='path to dataset')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/cifar10/resnet-20_rLogCenter',
                        help='path to save checkpoint')
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='GPU ID to use')
    parser.add_argument('--rescale', type=float, default=0.6,
                        help='scale parameter for rLogCenter (r)')
    parser.add_argument('--lambda_b', type=float, default=0.0001,
                        help='balance parameter for rLogCenter (lambda)')
    
    args = parser.parse_args()
    
    # Build command
    cmd = f'python {os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Image_Classification", "cifar10.py")} ' \
          f'-a resnet --depth 20 ' \
          f'--data {args.data} ' \
          f'--epochs 300 --schedule 150 225 --gamma 0.1 --wd 5e-4 ' \
          f'--rescale {args.rescale} --lambda_b {args.lambda_b} ' \
          f'--checkpoint {args.checkpoint} ' \
          f'--gpu-id {args.gpu_id} ' \
          f'--classifier_type C'
    
    print(f"Running command: {cmd}")
    os.system(cmd)

if __name__ == '__main__':
    main()
