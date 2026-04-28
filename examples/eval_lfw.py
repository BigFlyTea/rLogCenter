#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Example script for evaluating face verification model on LFW dataset.

This script demonstrates how to evaluate a trained model on the LFW dataset.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate model on LFW dataset')
    parser.add_argument('--model_dir', type=str, required=True,
                        help='path to trained model')
    parser.add_argument('--root_path', type=str, required=True,
                        help='path to LFW dataset (112x112)')
    parser.add_argument('--pair', type=str, required=True,
                        help='path to pairs.txt')
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='GPU ID to use')
    
    args = parser.parse_args()
    
    # Build command
    cmd = f'python {os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Face_Verification", "MYRESNET", "lfw_eval.py")} ' \
          f'--net ir --depth 50 ' \
          f'--model_dir {args.model_dir} ' \
          f'--root_path {args.root_path} ' \
          f'--pair {args.pair} ' \
          f'--gpu-id {args.gpu_id}'
    
    print(f"Running command: {cmd}")
    os.system(cmd)

if __name__ == '__main__':
    main()
