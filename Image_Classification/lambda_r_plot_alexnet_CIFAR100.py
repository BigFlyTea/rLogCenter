import matplotlib
import matplotlib.pyplot as plt
import numpy as np

font1 = {'family' : 'Times New Roman',
'weight' : 'normal',
'size'   : 12,
}
# Data for plotting
# uncomment the following to plot sensitve of r
t = np.arange(0.1, 1.1, 0.1)
s = [48.02,51.27,52.23,52.19,52.23,51.17,51.15,50.77,51.00,50.7]


#uncomment the following to plot the sensitive of lambda
#t = [0.0,0.00007,0.00008,0.00009, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001]
#s = [44.93,49.95,50.6, 50.09,51.90, 52.27, 51.81, 51.25, 51.91, 51.09, 50.58, 50.67, 49.57, 48.88]
# Note that using plt.subplots below is equivalent to using
# fig = plt.figure() and then ax = fig.add_subplot(111)
fig, ax = plt.subplots()
ax.plot(t, s, marker='o')

plt.xlabel('${\lambda}$', fontdict=font1)
plt.ylabel('classification accuracy(%)', fontdict=font1)
#plt.title('the sensitiveness of ${\lambda}$',fontdict=font1)
#ax.set(xlabel='lambda', ylabel='classification accuracy(%)',
#       title='the sensitiveness of $lambda$', font=font1)
ax.grid()

fig.savefig("lambda_cifar100.png")
plt.show()
