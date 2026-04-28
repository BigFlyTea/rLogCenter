import os
import cv2
import sys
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
parser.add_argument('--root_dir', default='./test/', type=str, metavar='PATH', 
                    help='root path of face images (default: none).')
parser.add_argument('--data_name', default='ytf_112_linear_3', type=str, 
                    help='name of face images (default: none).')
parser.add_argument('--pair', default='ytf_pairs.txt', type=str, 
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


def cos_sim(v1, v2):
    dot_product = 0.0
    normA = 0.0
    normB = 0.0
    for a, b in zip(v1, v2):
        dot_product += a * b
        normA += a**2
        normB += b**2
    if normA != 0.0 and normB != 0.0:
        cos = dot_product / ((normA*normB)**0.5)
    else:
        cos = 1.0
    sim = 0.5 + 0.5 * cos
    return sim


def norml2_sim(v1, v2):
    normA = 0.0
    normB = 0.0
    for a, b in zip(v1, v2):
        normA += a ** 2
        normB += b ** 2
    normA **= 0.5
    normB **= 0.5
    #print(normA.shape)
    diff = 0.0
    for a, b in zip(v1, v2):
        a /= normA
        b /= normB
        diff += (a - b) ** 2
    if normA != 0.0 and normB != 0.0:
        diff **= 0.5
    else:
        diff = 1.0
    sim = 1.0 - 0.5 * diff
    return sim

def get_feature(net, trans, image_dir, feature_dim = 512):
    
    final_feature = np.zeros(2*feature_dim)
    for name in os.listdir(image_dir):
        image_file = image_dir +'/'+ name
        
        img_feature = np.float32(cv2.imread(image_file))
        img_feature = cv2.cvtColor(img_feature, cv2.COLOR_BGR2RGB)
        input = torch.cat((trans(img_feature).unsqueeze_(0), trans(np.fliplr(img_feature)).unsqueeze_(0)),0)
        #img_feature = trans(img_feature).unsqueeze_(0)
        feature = net(input,0).detach().to('cpu').numpy()
        output = np.hstack([feature[0], feature[1]])
        output = np.squeeze(output)
        final_feature += output/np.linalg.norm(output, ord =2)

    final_feature /= np.linalg.norm(final_feature, ord=2)
    return final_feature

root_dir ='/home/huayue/SPHEREFACE/test/'
image_dir = root_dir + "data/"

image_dirs = set()
pairs = list()
for k, line in enumerate(open(image_dir + args.pair)):
    item = line.strip().split()[2:]
    
    item[0] = image_dir + args.data_name +'/'+ item[0]
    item[1] = image_dir + args.data_name +'/'+ item[1]
    assert len(item) == 3
    pairs.append(tuple(item))
    image_dirs.add(item[0])
    image_dirs.add(item[1])

net = Backbone(args.net_depth, args.drop_ratio, args.net, is_deploy=True)

net = torch.nn.DataParallel(net).cuda()
#pth_accuracy = []
fileObject = open( args.model_dir +'_ytf_'+ '.txt', 'w')
for root, _, file_names in os.walk(args.model_dir):
    pth_accuracy = []
    for file_name in file_names:

        file_path = os.path.join(root, file_name)
        
        print(file_path)
        fileObject.write(file_path)
        fileObject.write('\n')
        if file_path.endswith(args.model_ext):
            checkpoint = torch.load(file_path)       
            net.load_state_dict(checkpoint)
            net.cuda()
            net.eval()
           
            # extract features
            features = dict()
            for k, image_dir in enumerate(image_dirs):
                if not features.has_key(image_dir):
                    features[image_dir.replace(root_dir, "")] = get_feature(net, trans, image_dir)
                #print "processed:", k
                #sys.stdout.flush()

            sims = list()
            threds = list()
            for pair in pairs:
                image_file1, image_file2, tag = pair[:3]
                # person1
                feature1 = features[image_file1.replace(root_dir, "")]
                feature1 = np.squeeze(feature1)
                # person2
                feature2 = features[image_file2.replace(root_dir, "")]
                feature2 = np.squeeze(feature2)
                #print(feature1.shape)
                # sim
                sim = cos_sim(feature1, feature2)
                #sim = norml2_sim(feature1, feature2)
                sims.append((sim, int(tag), image_file1, image_file2))
                threds.append(sim)

            best_accuracy = 0.0
            best_thred = 0.0
            with open(image_dir + "roc_.txt" , "wb") as f:
                for thred in sorted(threds):
                    tp = 0
                    fn = 0
                    tn = 0
                    fp = 0
                    for sim, tag, image_file1, image_file2 in sims:
                        if tag == 1:
                            if sim >= thred:
                                tp += 1
                            else:
                                fn += 1
                                #print "fp", image_file1, image_file2
                        if tag == 0:
                            if sim < thred:
                                tn += 1
                            else:
                                fp += 1
                                #print "fn", image_file1, image_file2
                    tpr = 1.0 * tp / max(tp + fn, 1)
                    fnr = 1.0 * fn / max(tp + fn, 1)
                    tnr = 1.0 * tn / max(tn + fp, 1)
                    fpr = 1.0 * fp / max(tn + fp, 1)
                    accuracy = 1.0 * (tp + tn) / (tp + fp + tn + fn)
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_thred = thred
                    f.write("%.6f %.6f\n" % (tpr, fpr))
                    #print thred, (tp + fp + tn + fn), tpr, tnr, accuracy
                print "best:", len(pairs), best_thred, best_accuracy
        pth_accuracy.append(best_accuracy) 
        fileObject.write(str(best_accuracy * 100))
        fileObject.write('\n')   
    pth_accuracy = np.array(pth_accuracy)
    print (" - Best accuracy: {0:f}".format(pth_accuracy.max()))