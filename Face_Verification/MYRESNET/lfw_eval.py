import os
import cv2
import numpy as np
import torch
import transforms
#import torchvision.transforms as transforms
import argparse

from PIL import Image
#import net_sphere
from model import Backbone
parser = argparse.ArgumentParser(description='PyTorch sphereface lfw')
parser.add_argument('--net','-n', default='sphere4', type=str, help="which network, [ir, ir_se, mobilefacenet]")
parser.add_argument('--model','-m', default='./sphereface4_19.pth', type=str)
parser.add_argument('--root_path', default='./lfw-112x112/', type=str, metavar='PATH', 
                    help='root path of face images (default: none).')
parser.add_argument('--pair', default='./pairs.txt', type=str, 
                    help='pair file')
parser.add_argument("-depth", "--net_depth", help="how many layers [50,100,152]", default=50, type=int)
parser.add_argument('--drop_ratio', default=0.4, type=float, help='drop_ratio')
#parser.add_argument('--root_path', default='./lfw-112X96', type=str, metavar='PATH', 
#                    help='root path of face images (default: none).')
parser.add_argument('--gpu-id', default='1', type=str, help='id(s) for CUDA_VISIBLE_DEVICES')
parser.add_argument('--model_ext', type=str, default=".pth",
                    help='path to models directory')
parser.add_argument('--model_dir', type=str,
                    help='path to models directory')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
use_cuda = torch.cuda.is_available()

device =  torch.device('cuda')
#transforms.CenterCrop(120),
normalize = transforms.Normalize((0.5, 0.5, 0.5),
                                     (0.5, 0.5, 0.5))
trans = transforms.Compose([
        
        transforms.ToTensor(),
        normalize,
        transforms.ToDevice(device)
    ])
#normalize = transforms.Normalize(mean=[127.5, 127.5, 127.5],
#                                     std=[128.0, 128.0, 128.0])
#trans = transforms.Compose([
#        normalize,
#        transforms.ToTensor(),
#        transforms.ToDevice(device)
#    ])




def bestThreshold(idx, thresholds, pairwise_distances, train_fold, pos_pairs, neg_pairs):
    train_accuracies = []
    best_index = []
    for key, value in enumerate(thresholds):
        num_train_true_pos = (pairwise_distances[np.logical_and(train_fold, pos_pairs)] > value).sum()
        num_train_true_neg = (pairwise_distances[np.logical_and(train_fold, neg_pairs)] < value).sum()
        train_accuracy = (np.float32(num_train_true_pos + num_train_true_neg)) / train_fold.sum()
        train_accuracies.append(train_accuracy)
    #print(accuracys.index(max(accuracys)))
    for index, accuracy in enumerate(train_accuracies):
        if accuracy == max(train_accuracies):
            best_index.append(index)
    best_threshold = np.mean(thresholds[best_index])
    #print('{0} Folds: Best train accuracy={1:.5f} Best_threshold={2:.5f} '.format(idx,max(train_accuracies),best_threshold))
    return best_threshold

def find_best_threshold(idx, thresholds, pairwise_distances, train_fold, pos_pairs, neg_pairs):
    best_threshold = best_acc = 0
    for value in thresholds:
        num_train_true_pos = (pairwise_distances[np.logical_and(train_fold, pos_pairs)] > value).sum()
        num_train_true_neg = (pairwise_distances[np.logical_and(train_fold, neg_pairs)] < value).sum()
        train_accuracy = (np.float32(num_train_true_pos + num_train_true_neg)) / train_fold.sum()
        if train_accuracy >= best_acc:
            best_acc = train_accuracy
            best_threshold = value
    print('{0} Folds: Best train accuracy={1:.5f} Best_threshold={2:.5f} '.format(idx, best_acc,best_threshold))
    return best_threshold

fileObject = open(args.model_dir + '.txt', 'w')
for root, _, file_names in os.walk(args.model_dir):
    pth_accuracy = []
    for file_name in file_names:

        file_path = os.path.join(root, file_name)
        
        print(file_path)
        fileObject.write(file_path)
        fileObject.write('\n')
        if file_path.endswith(args.model_ext):
            checkpoint = torch.load(file_path)

            #net = models.__dict__[args.net](num_classes=10572, is_deploy=True)
            net = Backbone(args.net_depth, args.drop_ratio, args.net, is_deploy=True)
            #net = getattr(net_sphere,args.net)()
            #net.feature = True
            net = torch.nn.DataParallel(net).cuda()
            net.load_state_dict(checkpoint)
            net.cuda()
            net.eval()
            pairs = open(args.pair)
            pairs_lines = pairs.readline()[1:]

            # extract features
            left_features = []
            right_features = []    
            folds = []
            pair_types = []
            for i in range(10):
                for j in range(2):
                    for k in range(300):
                        line = pairs.readline()
                        #print(line)
                        tokens = line.strip().split('\t')
                        if j == 0:
                            left_path = os.path.join(args.root_path, tokens[0], '{:s}_{:0>4s}.jpg'.format(tokens[0], tokens[1]))
                            left_img = np.float32(cv2.imread(left_path))
                            left_img = cv2.cvtColor(left_img, cv2.COLOR_BGR2RGB)
                            #left_img = np.transpose(left_img, (2,0,1))
                            #left_img = Image.open(left_path).convert('RGB')
                            right_path = os.path.join(args.root_path, tokens[0], '{:s}_{:0>4s}.jpg'.format(tokens[0], tokens[2]))
                            #right_img = Image.open(right_path).convert('RGB')
                            right_img = np.float32(cv2.imread(right_path))
                            right_img = cv2.cvtColor(right_img, cv2.COLOR_BGR2RGB)
                            #right_img = np.transpose(right_img, (2,0,1))
                        elif j == 1:
                            left_path = os.path.join(args.root_path, tokens[0], '{:s}_{:0>4s}.jpg'.format(tokens[0], tokens[1]))
                            left_img = np.float32(cv2.imread(left_path))
                            left_img = cv2.cvtColor(left_img, cv2.COLOR_BGR2RGB)
                            #left_img = np.transpose(left_img, (2,0,1))
                            #left_img = Image.open(left_path).convert('RGB')
                            right_path = os.path.join(args.root_path, tokens[2], '{:s}_{:0>4s}.jpg'.format(tokens[2], tokens[3]))
                            right_img = np.float32(cv2.imread(right_path))
                            right_img = cv2.cvtColor(right_img, cv2.COLOR_BGR2RGB)
                            #right_img = np.transpose(right_img, (2,0,1))
                            #right_img = Image.open(right_path).convert('RGB')

                        if cv2.imread(left_path) is not None and cv2.imread(right_path) is not None:
                            '''
                            imglist = [left_img,cv2.flip(left_img,1),right_img,cv2.flip(right_img,1)]
                         
                            for p in range(len(imglist)):
                                imglist[p] = imglist[p].transpose(2, 0, 1).reshape((1,3,120,120))
                                imglist[p] = (imglist[p]-127.5)/128.0

                            img = np.vstack(imglist)
                            img = torch.from_numpy(img).float().cuda()
                      
                            output = net(img).detach().to('cpu').numpy()
                            '''
                            
                            input = torch.cat((trans(left_img).unsqueeze_(0), trans(np.fliplr(left_img)).unsqueeze_(0), trans(right_img).unsqueeze_(0), trans(np.fliplr(right_img)).unsqueeze_(0)), 0)
                            output = net(input,0).detach().to('cpu').numpy()
                            #print(output[0].size)
                            
                            left_features.append(np.hstack([output[0], output[1]]))
                            
                            right_features.append(np.hstack([output[2], output[3]]))
                            folds.append(i)
                            pair_types.append(j)
            left_features = np.array(left_features)
            print(left_features.shape)
            right_features = np.array(right_features)
            folds = np.array(folds)
            pair_types = np.array(pair_types)



            fold_scores = []
            fold_thresholds = []
            for i in range(10):
                # split 10 folds into train & val set
                train_fold = (folds != i)
                val_fold = (folds == i)
                # subtract train mean and  normalize features
                mean = np.vstack([left_features[train_fold], right_features[train_fold]]).mean(axis=0)
                normalized_left_features = left_features - mean
                normalized_right_features = right_features - mean    
                normalized_left_features = normalized_left_features / np.linalg.norm(normalized_left_features, axis=1)[:, None]
                normalized_right_features = normalized_right_features / np.linalg.norm(normalized_right_features, axis=1)[:, None]


                pos_pairs = (pair_types == 0)
                neg_pairs = (pair_types == 1)

                # compute pairwise cosine distances for train and val set
                pairwise_distances = (normalized_left_features*normalized_right_features).sum(axis=1)

                # initialize corresponding thresholds for cosine distance
                train_thresholds = np.arange(-10000, 10001) / 10000.0
                #print(train_thresholds)
                #train_accuracies = [np.zeros_like(train_thresholds)]
                #best_threshold = find_best_threshold(i, train_thresholds, pairwise_distances, train_fold, pos_pairs, neg_pairs)
                best_threshold = bestThreshold(i, train_thresholds, pairwise_distances, train_fold, pos_pairs, neg_pairs)
                #print(best_threshold)
                # compute accuracy for test set
                num_val_true_pos = (pairwise_distances[np.logical_and(val_fold, pos_pairs)] > best_threshold).sum()
                num_val_true_neg = (pairwise_distances[np.logical_and(val_fold, neg_pairs)] < best_threshold).sum()
                fold_score = (np.float32(num_val_true_pos + num_val_true_neg)) / val_fold.sum()
                fold_thresholds.append(best_threshold)
                fold_scores.append(fold_score)
            fold_scores = np.array(fold_scores)
            fold_thresholds = np.array(fold_thresholds)

            print("[Verification Score]")
            #for i in range(len(fold_scores)):
            #    print(" - Fold {0:d} (Threshold={1:.4f}): {2:.3f}".format(i, fold_thresholds[i], fold_scores[i] * 100))
            print(" - AVE: {0:f}".format(fold_scores.mean() * 100))
            pth_accuracy.append(fold_scores.mean() * 100)
            fileObject.write(str(fold_scores.mean() * 100))
            fileObject.write('\n')
    pth_accuracy = np.array(pth_accuracy)
    fileObject.close()
    #np.savetxt("accuracy.txt", pth_accuracy)
    print (" - Best accuracy: {0:f}".format(pth_accuracy.max()))