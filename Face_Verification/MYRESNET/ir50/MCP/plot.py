
import numpy as np
import matplotlib.pyplot as plt
import argparse
import heapq
parser = argparse.ArgumentParser(description='rLogCenter')
parser.add_argument('--filepath', default='', type=str, metavar='PATH', help='path to root path of txt (default: none)')
args = parser.parse_args()
dic = {}
key = []
result = []
filename = args.filepath

print(args.filepath)
#with open('112_4e-5_0.5_lr0.1_wd5e-5.txt','r') as f:
with open(args.filepath+'.txt','r') as f:
	for line in f:
		result.append(list(line.strip('\n').split('\t')))
#print(result)

i=0
j=1
x = []
y = []
pre_delete = '[\'./ir50/MCP/'+args.filepath+'/ir_'
pre_delete2 = '[\''
post_deleter = '.pth\']'
post_deleter2 = '\']'
while j < len(result):
	#print(type(result[i]))
	pre = str(result[i]).replace(pre_delete, '')
	pre2 = str(result[j]).replace(pre_delete2, '')
	#print(pre)
	post = pre.replace(post_deleter, '')
	post2 = pre2.replace(post_deleter2, '')
	#print((str(24)))
	#print((post2))
	#print((result[j]))
	dic[int(post)] = float(post2)
	#x.append(int(post))
	#y.append(post2)
	i += 2
	j += 2
sort_dic = sorted(dic.items(), key = lambda item: item[0])
data = np.array(sort_dic)	
#print(np.array(sort_dic).shape)
#print(x)
#print(y)
#print(data[:,1])
plt.plot(data[:,0], data[:,1], label=args.filepath, marker='.', lw=1.0, mec ='C0')
max_n = 4

#re1 = map(data[:,0],heapq.nlargest(max_n, data[:,1]))
max_acc = heapq.nlargest(max_n, data[:,1])
#max_index = heapq.nlargest(max_n,range(len(data)), data.take)
#print(max_ind)
#print(np.array(re1))
#print(data[max_index, 1])
for x, y in zip(data[:,0], data[:,1]):
	if y in max_acc:
		plt.text(x, y+0.0, str(np.around(y,2)), fontsize = 8, verticalalignment = 'baseline')
		plt.plot(x,y,marker='*')
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.legend()
plt.grid()
plt.savefig(args.filepath+'.png')
plt.show()


