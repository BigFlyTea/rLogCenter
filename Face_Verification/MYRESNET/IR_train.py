from __future__ import print_function

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable
torch.backends.cudnn.bencmark = True

import os,sys,cv2,random,datetime
import argparse
import numpy as np


import torchvision.transforms as transforms
from load_imglist import ImageList
import model


parser = argparse.ArgumentParser(description='PyTorch sphereface')
parser.add_argument('--net','-n', default='sphereface36', type=str , help="which network, [ir, ir_se, mobilefacenet]")

parser.add_argument("-depth", "--net_depth", help="how many layers [50,100,152]", default=50, type=int)
parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
parser.add_argument('--drop_ratio', default=0.4, type=float, help='drop_ratio')
parser.add_argument('-b','--batch_size', default=256, type=int, help='')
parser.add_argument('--root_path', default='', type=str, metavar='PATH',
                    help='path to root path of images (default: none)')
parser.add_argument('--train_list', default='./data/CASIA-WebFace-112x112.txt', type=str, metavar='PATH',
                   help='path to training list (default: none)')

parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 16)')
parser.add_argument('-c', '--checkpoint', default='checkpoint', type=str, metavar='PATH',
                    help='path to save checkpoint (default: checkpoint)')
parser.add_argument('--gpu-id', default='1', type=str, help='id(s) for CUDA_VISIBLE_DEVICES')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--epochs', default=30, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--num_class', type=int, default=10572,
                    help='number of people(class)')
parser.add_argument('--classifier_type', type=str, default='MCP',
                    help='Which classifier for train. (MCP, AL, L, C, AC)')
parser.add_argument('--rescale', type=float, default=0.5, help='rescaling deep features with a scale constant.')
parser.add_argument('--lambda_b', type=float, default=1e-5, help='lambda balance the softmax loss and rLogCenter.')
parser.add_argument('--center_loss', type=bool, default=False, help='whether to use center loss.')
parser.add_argument('--finetune', type=str, default='', help='whether to use finetune method.')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
use_cuda = torch.cuda.is_available()


from torch.autograd.function import Function

class CenterLoss(nn.Module):
    def __init__(self, feat_dim, num_classes):
        super(CenterLoss, self).__init__()
        self.centers = nn.Parameter(torch.Tensor(num_classes, feat_dim))
        nn.init.kaiming_uniform_(self.centers.data).renorm(2,1,1e-5).mul_(1e5)
        self.centerlossfunc = CenterlossFunc.apply
        self.feat_dim = feat_dim

    def forward(self, feat, label):
        batch_size = feat.size(0)
        feat = feat.view(batch_size, -1)
        # To check the dim of centers and features
        if feat.size(1) != self.feat_dim:
            raise ValueError("Center's dim: {0} should be equal to input feature's dim: {1}".format(self.feat_dim,feat.size(1)))
        return self.centerlossfunc(feat, label, self.centers)


class CenterlossFunc(Function):
    @staticmethod
    def forward(ctx, feature, label, centers):
        ctx.save_for_backward(feature, label, centers)
        centers_batch = centers.index_select(0, label.long())
        dis = (feature - centers_batch).pow(2)
        loss = dis.sum() / (2.0*args.batch_size)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        feature, label, centers = ctx.saved_tensors
        centers_batch = centers.index_select(0, label.long())
        diff = centers_batch - feature
       
        # init every iteration
        counts = centers.new(centers.size(0)).fill_(1)
        ones = centers.new(label.size(0)).fill_(1)
        grad_centers = centers.new(centers.size()).fill_(0)

        counts = counts.scatter_add_(0, label.long(), ones)
        grad_centers.scatter_add_(0, label.unsqueeze(1).expand(feature.size()).long(), diff)
        grad_centers = grad_centers/(1.0+counts.view(-1, 1))
        return - grad_output.data * diff/args.batch_size, None, grad_centers

        
    def cuda(self, device_id=None):
        """Moves all model parameters and buffers to the GPU.

        Arguments:
            device_id (int, optional): if specified, all parameters will be
                copied to that device
        """
        self.use_cuda = True
        return self._apply(lambda t: t.cuda(device_id))




def printoneline(*argv):
    s = ''
    for arg in argv: s += str(arg) + ' '
    s = s[:-1]
    sys.stdout.write('\r'+s)
    sys.stdout.flush()

def save_model(model,filename, checkpoint):
    filepath = os.path.join(checkpoint, filename)
    state = model.state_dict()
    for key in state: state[key] = state[key].clone().cpu()
    torch.save(state, filepath)

def save_checkpoint(state, filename, checkpoint='checkpoint'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)
    

def dt():
    return datetime.datetime.now().strftime('%H:%M:%S')

def mkdir_p(path):
    '''make dir if not exist'''
    try:
        os.makedirs(path)
    except OSError as exc:  # Python >2.5
        if exc.errno == errno.EEXIST and os.path.isdir(path):
            pass
        else:
            raise

def main():

    if not os.path.isdir(args.checkpoint):
        mkdir_p(args.checkpoint)

     #transforms.RandomCrop(112,96),
     #transforms.RandomCrop(112),
    start_epoch = args.start_epoch
    normalize = transforms.Normalize((0.5, 0.5, 0.5),
                                     (0.5, 0.5, 0.5))
    train_loader = torch.utils.data.DataLoader(
        ImageList(root=args.root_path, fileList=args.train_list, 
            transform=transforms.Compose([ 
          
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),normalize])),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True)

    classifier = {
        'XMCP': model.XMarginCosineProduct(512, args.num_class, m=0.2).cuda(),
        'MCP': model.MarginCosineProduct(512, args.num_class, s=30.0 , m=0.35).cuda(),
        'AM': model.Am_softmax(512, args.num_class, s=30.0 , m=0.35).cuda(),
        'AL' : model.AngleLinear(512, args.num_class, m=3).cuda(),
        'AC' : model.Arcface(512, args.num_class, s=30.0, m=0.5).cuda(),
        'L' : torch.nn.Linear(512, args.num_class, bias=True).cuda(),
       
        'C'  : model.cos_theta(512, args.num_class).cuda()
    }[args.classifier_type]

    net = model.Backbone(args.net_depth, args.drop_ratio, args.net)

    net = torch.nn.DataParallel(net).cuda()
    if args.finetune:
        #checkpoint = torch.load('./ir50/112_4e-5-0.5_2/ir_15.pth')
        #checkpoint = torch.load('./ir50/112_m2_2/ir_11.pth')
        #checkpoint = torch.load('./ir50/112_m2_2/ir_12.pth')
        checkpoint = torch.load(args.finetune)
        net.load_state_dict(checkpoint)
    centerloss = CenterLoss(10572,10572).cuda()
    centerloss2 = CenterLoss(512,10572).cuda()
    #criterion = nn.CrossEntropyLoss().cuda()
    criterion = nn.NLLLoss().cuda()
    objective = [criterion, centerloss, centerloss2]
    optimzer4center = optim.SGD(centerloss.parameters(), lr
            =0.5,weight_decay =5e-3)
    optimzer4center2 = optim.SGD(centerloss2.parameters(), lr =0.5)
    '''
    if args.resume:
        # Load checkpoint.
        print('==> Resuming from checkpoint..')
        assert os.path.isfile(args.resume), 'Error: no checkpoint directory found!'
        args.checkpoint = os.path.dirname(args.resume)
        checkpoint = torch.load(args.resume)
        start_epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
    '''

    print('start: time={}'.format(dt()))
    for epoch in range(start_epoch, args.epochs):
        if epoch in [0, 10,14, 16]:
            if epoch!=0: args.lr *= 0.1
            optimizer = optim.SGD([{'params': net.parameters()},{'params':
                classifier.parameters()}], lr=args.lr, momentum=0.9, weight_decay=5e-4)
            #optimizer = SutskeverSGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
            #optimzer4center = optim.SGD(centerloss.parameters(), lr=args.lr, momentum=0.9)
        train(train_loader, net, objective, [optimizer, optimzer4center, optimzer4center2], epoch, classifier)
        save_model(net, '{}_{}.pth'.format(args.net,epoch), args.checkpoint)
        '''
        save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': net.state_dict(),
                'optimizer' : optimizer.state_dict(),
            },'{}_{}.pth'.format(args.net,epoch), checkpoint=args.checkpoint)
        '''
    print('finish: time={}\n'.format(dt()))



def train(train_loader, net, objective, optimizer, epoch, classifier):
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    batch_idx = 0

    for i, (input, target) in enumerate(train_loader):
 
        if use_cuda: inputs, targets = input.cuda(), target.cuda()
        inputs, targets = Variable(inputs), Variable(targets)

        
        output = net(inputs , targets)
        if isinstance(classifier, torch.nn.Linear):
            outputs = classifier(output)
        else:
            outputs = classifier(output, targets)
        out = F.log_softmax(args.rescale*outputs, dim =1)
        #loss = criterion(outputs, targets)
        #loss = objective[0](out, targets)
        if args.center_loss:
            loss = objective[0](out, targets) + args.lambda_b*objective[2](output,targets)
            softmax_loss = objective[0](out, targets).data.item()
            center_loss = objective[2](output,targets).data.item()
            optimizer[0].zero_grad() 
            optimizer[2].zero_grad() 
            loss.backward()
            optimizer[0].step()
            optimizer[2].step()
        elif args.classifier_type == 'C':
            #print('rlogcenter loss')
            loss = objective[0](out, targets) + args.lambda_b*objective[1](out,targets)
            softmax_loss = objective[0](out, targets).data.item()
            center_loss = objective[1](out,targets).data.item()
            optimizer[0].zero_grad() 
            optimizer[1].zero_grad() 
            loss.backward()
            optimizer[0].step()
            optimizer[1].step()
        else:
            #print('jijiij')
            loss = objective[0](out, targets)
            softmax_loss = objective[0](out, targets).data.item()
            center_loss = objective[1](out,targets).data.item()
            optimizer[0].zero_grad() 
            loss.backward()
            optimizer[0].step()


        train_loss += loss.data.item()
        outputs = outputs  # 0=cos_theta 1=phi_theta
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum()

        #printoneline(dt(),'Te=%d Loss=%.4f | AccT=%.4f%% (%d/%d) %.4f %.2f %d'
        #    % (epoch,train_loss/(batch_idx+1), 100.0*correct/total, correct, total, 
        #    lossd, objective[0].lamb, objective[0].it))
        printoneline(dt(),'Te=%d Loss=%.4f | AccT=%.4f%% (%d/%d) softmaxloss: %.4f  center loss: %4.f'
            % (epoch,train_loss/(batch_idx+1), 100.0*correct/total, correct, total, 
            softmax_loss, center_loss))
        batch_idx += 1
    print('')


if __name__ == '__main__':
    main()

