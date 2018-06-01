[toc]

# Yatharth running

![](http://o6qns6y6x.bkt.clouddn.com/18-6-1/51779257.jpg)

# 对存在跌倒的步行姿态分析

![](http://o6qns6y6x.bkt.clouddn.com/18-6-1/99164978.jpg)

```python
# ======================================读取任意数据,产生非规格化数据======================================
import numpy as np
from numpy import convolve
import matplotlib.pyplot as plt
from scipy.interpolate import spline
import math
from scipy.fftpack import *
import scipy
from scipy import signal  




time, x, y, z,v, maxX,maxY,maxZ,maxV = np.loadtxt('/Users/paul/AndroidStudioProjects/activityAnalyze/tt20180522165452.csv',delimiter ='\t',unpack =True)


# This is ttFall!!!


mpre = x*x+y*y+z*z
m = np.sqrt(mpre)
m_smooth = np.zeros(len(m))
m_smooth = m;

#5点平滑的滤波
for i ,val in enumerate(m_smooth[2 : (len(m_smooth) -2)]):
    m_smooth[i] = (m_smooth[i-2] + m_smooth[i-1] +m_smooth[i] + m_smooth[i+1] + m_smooth[i+2])/5
    m = m_smooth
    
'''展示时间域的图片'''
plt.figure(figsize=(12,4))
plt.plot(m)
plt.title('avrage acc')

plt.show()

'''#短时傅立叶变换 ；效果很不好
#减小fftsize from 256 to 32, hop is step is 16
def stft(x, fftsize=32, overlap=2):   
    hop =(int) (fftsize / overlap)
    w = scipy.hanning(fftsize+1)[:-1]
    return np.array([np.fft.fft(w*x[i:i+fftsize]) for i in range(0, len(x)-fftsize, hop)])

stft_signal = stft(m)
energy_signal = []

for i, amp in enumerate(stft_signal):
    energy_signal.append(np.sum(np.power(abs(stft_signal[i]),2)))
    #将傅立叶变换后的信号取平方了，然后不断累加。'''

### 高通后进行fft

b,a = signal.butter(3,0.10,'high')  
sf = signal.filtfilt(b,a,m)  

plt.figure(figsize=(12,4))
pl.plot(sf)
pl.title('High Pass Filter')
pl.axis('tight')  


'''展示频域图像，经过了高通后。  fft的'''
plt.figure(figsize=(12,4))
plt.plot(np.fft.fft(sf))
plt.xlabel('Freq')
plt.ylabel('Energy')
plt.title('stft ttFall ')
plt.show()


#减小fftsize(这就像是一个窗口) from 256 to 32
def feature(x, fftsize=32, overlap=2):
    meanamp = []
    maxamp = []
    minamp = []
    stdamp = []
    energyamp = []
    hop =(int)( fftsize / overlap)
    for i in range(0, len(x)-fftsize, hop):
        meanamp.append(np.array(np.mean(x[i:i+fftsize])))
        maxamp.append(np.array(np.max(x[i:i+fftsize])))
        minamp.append(np.array(np.min(x[i:i+fftsize])))
        stdamp.append(np.array(np.std(x[i:i+fftsize])))
        energyamp.append(np.array(np.sum(np.power(x[i:i+fftsize],2))))                  
    return meanamp ,maxamp ,minamp,stdamp,energyamp
    #返回的仍旧是时域的 特征： 平均幅度，最大幅度，最小幅度，标准差幅度，平方幅度（也就是能量幅度）

valmean ,valmax,valmin,valstd,valenergy= feature(m)
saveFile = open ('/Users/paul/AndroidStudioProjects/activityAnalyze/features_unnormal_ttFall.csv','w+')
for i ,val in enumerate(valmean):
    saveFile.write(str(valmean[i]) + ',' +str(valmax[i]) + ',' + str(valmin[i]) + ',' + str(valstd[i]) + ',' + str(valenergy[i])+','+ str(energy_signal[i]) + ',' + str(2) )
    saveFile.write('\n')
saveFile.close()

    
    
#======================================规格化任意数据======================================

data_path = '/Users/paul/AndroidStudioProjects/activityAnalyze/features_unnormal_ttFall.csv'

file_data = np.loadtxt(data_path,delimiter=',')

data =[]
final_data= []
target_data = []

valmean_nor = ((file_data[:,0]) - min(file_data[:,0]))/(max(file_data[:,0]) - min(file_data[:,0]))
valmax_nor = ((file_data[:,1]) - min(file_data[:,1]))/(max(file_data[:,1]) - min(file_data[:,1]))
valmin_nor = ((file_data[:,2]) - min(file_data[:,2]))/(max(file_data[:,2]) - min(file_data[:,2]))
valstd_nor = ((file_data[:,3]) - min(file_data[:,3]))/(max(file_data[:,3]) - min(file_data[:,3]))
valenergy_nor = ((file_data[:,4]) - min(file_data[:,4]))/(max(file_data[:,4]) - min(file_data[:,4]))
energy_signal_nor = ((file_data[:,5]) - min(file_data[:,5]))/(max(file_data[:,5]) - min(file_data[:,5]))

saveFile = open ('/Users/paul/AndroidStudioProjects/activityAnalyze/abtri_features_normalized_by_tt.csv','w+')
for i ,val in enumerate(valmean_nor):
    saveFile.write(str(valmean_nor[i]) + ',' +str(valmax_nor[i]) + ',' + str(valmin_nor[i]) + ',' + str(valstd_nor[i]) + ',' + str(valenergy_nor[i])+','+ str(energy_signal_nor[i]) + ',' + str(file_data[i][6]))
    saveFile.write('\n')
saveFile.close()


```




# 预处理，仅仅是显示一些时域，频域波形（这里显示的频域或许有些问题，较新的里面有更正）

```
import numpy as np
from numpy import convolve
import matplotlib.pyplot as plt
from scipy.interpolate import spline
import math
from scipy.fftpack import *
import scipy

#time, x, y, z = np.loadtxt('E:/IIIT delhi/Activity/yatharth running.csv',delimiter =',',unpack =True)
#time, x, y, z = np.loadtxt('E:/IIIT delhi/Activity/shrey running.csv',delimiter =',',unpack =True)
#time, x, y, z = np.loadtxt('E:\IIIT delhi\Activity\surya running.csv',delimiter =',',unpack =True)
#time, x, y, z = np.loadtxt('E:/IIIT delhi/Activity/sulabh running.csv',delimiter =',',unpack =True)

#time, x, y, z = np.loadtxt('E:/IIIT delhi/Activity/yatharth walking.csv',delimiter =',',unpack =True)
#time, x, y, z = np.loadtxt('E:/IIIT delhi/Activity/shrey walking.csv',delimiter =',',unpack =True)
#time, x, y, z = np.loadtxt('E:/IIIT delhi/Activity/sulabh walking.csv',delimiter =',',unpack =True)
#time, x, y, z = np.loadtxt('E:\IIIT delhi\Activity\surya walking.csv',delimiter =',',unpack =True)

#time, x, y, z = np.loadtxt('E:/IIIT delhi/Activity/sushant Walking.csv',delimiter =',',unpack =True)
#time, x, y, z = np.loadtxt('E:/IIIT delhi/Activity/sushant walking.csv',delimiter =',',unpack =True)
'''this file contains: time ,x ,y,z values each line;'''
time, x, y, z = np.loadtxt('/Users/paul/AndroidStudioProjects/activityAnalyze/yatharth walking.csv',delimiter =',',unpack =True)


# This is Walking!!!


mpre = x*x+y*y+z*z
m = np.sqrt(mpre)
m_smooth = np.zeros(len(m))
m_smooth = m;

#5点平滑的滤波
for i ,val in enumerate(m_smooth[2 : (len(m_smooth) -2)]):
    m_smooth[i] = (m_smooth[i-2] + m_smooth[i-1] +m_smooth[i] + m_smooth[i+1] + m_smooth[i+2])/5
    m = m_smooth
    
    
'''#展示时域的图像,z轴的数据已经减去10的哦。
plt.figure(figsize=(12,4))
plt.plot(m[0:1000])
plt.title('avrage acc')'''

plt.show()

#短时傅立叶变换
def stft(x, fftsize=256, overlap=2):   
    hop =(int) (fftsize / overlap)
    w = scipy.hanning(fftsize+1)[:-1]
    
    return np.array([np.fft.rfft(w*x[i:i+fftsize]) for i in range(0, len(x)-fftsize, hop)])

stft_signal = stft(m)
energy_signal = []

for i, amp in enumerate(stft_signal):
    energy_signal.append(np.sum(np.power(abs(stft_signal[i]),2)))
    #将傅立叶变换后的信号取平方了，然后不断累加。


'''展示频域图像，经过了stft的'''
plt.figure(figsize=(12,4))
plt.plot(energy_signal[0:400])
plt.xlabel('Freq')
plt.ylabel('Energy')
plt.title('stft Walking ')
plt.show()



def feature(x, fftsize=256, overlap=2):
    meanamp = []
    maxamp = []
    minamp = []
    stdamp = []
    energyamp = []
    hop =(int)( fftsize / overlap)
    for i in range(0, len(x)-fftsize, hop):
        meanamp.append(np.array(np.mean(x[i:i+fftsize])))
        maxamp.append(np.array(np.max(x[i:i+fftsize])))
        minamp.append(np.array(np.min(x[i:i+fftsize])))
        stdamp.append(np.array(np.std(x[i:i+fftsize])))
        energyamp.append(np.array(np.sum(np.power(x[i:i+fftsize],2))))
             
                  
    return meanamp ,maxamp ,minamp,stdamp,energyamp
    #返回的仍旧是时域的 特征： 平均幅度，最大幅度，最小幅度，标准差幅度，平方幅度（也就是能量幅度）
    

 
valmean ,valmax,valmin,valstd,valenergy= feature(m)
diff = np.subtract(valmax,valmin)

'''展示time domian图像，未经过了stft的'''
plt.subplot(511)
plt.plot(valmean[0:400])
plt.xlabel('time')
plt.ylabel('valmean')

plt.subplot(512)
plt.plot(valmax[0:400])
plt.xlabel('time')
plt.ylabel('valmax')

plt.subplot(513)
plt.plot(valstd[0:400])
plt.xlabel('time')
plt.ylabel('valstd')

plt.subplot(514)
plt.plot(valmin[0:400])
plt.xlabel('time')
plt.ylabel('valmin')

plt.subplot(515)
plt.plot(valenergy[0:400])
plt.xlabel('time')
plt.ylabel('valenergy')

plt.show()



for i ,val in enumerate(valmean):
    saveFile = open ('/Users/paul/AndroidStudioProjects/activityAnalyze/features_unnormal_final_byTT0.csv','a')
    saveFile.write(str(valmean[i]) + ',' +str(valmax[i]) + ',' + str(valmin[i]) + ',' + str(valstd[i]) + ',' + str(valenergy[i])+','+ str(energy_signal[i]) + ',' + str(0) )
    saveFile.write('\n')
 

```

![](http://o6qns6y6x.bkt.clouddn.com/18-6-1/57942949.jpg)


# 通过一个步行的训练去验证跑步的数据

希望结果是：50%以上的否定。

结果是100%的肯定（混淆了跑步和步行）