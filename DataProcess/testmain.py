import numpy as np
import time
from matplotlib import pyplot as plt

aa = 10*np.log10(2)


# ---------------毫米波雷达系统参数-------------------
Fc = 77e9       #中心频率（Hz）
c = 3e8         #光速（m/s）
Pt = 54         #发射功率（dBm）
Gt = 22         #发射天线增益（dBi）
Gr = 22         #接收天线增益（dBi）
sig = 1         #目标的雷达截面积（m2）
L = 10          #系统损耗损耗（dB）
NF = 4          #接收通道噪声系数(dB) - LNA+混频器链路典型值
Bw = 1e9        #信号带宽(Hz)
Pd = 0.9        #检测概率
Pf = 1e-6       #虚警率
lamda = c/Fc    #波长(m)
row,col = 6,6           #水平，垂直波束个数
snrmin = 13     #最小信噪比(dB) - Pd = 0.9,Pf = 1e-6时，匹配滤波后最小信噪比（工程经验值）
# 单个波束扫描持续时间（s）（脉冲持续时间）
dtperBeam = 2/3*1e-4
accNum = 128    #相干累积次数
accT = accNum*dtperBeam*col*row     #相干累积时间
Gacc = 10*np.log10(accNum)  #相干累积增益（dBm）
#最小接收功率(dBm) Prmin = 10*log10(k*T0*B*10**(NF/10)*10**(snrmin/10)/0.001)
Prmin = 10*np.log10(1.38*1e-23*290*Bw*10**(NF/10)*10**(snrmin/10)/0.001)


maxR = dtperBeam * c/2



azimuth_min,azimuth_max = -45,45
elevation_min,elevation_max = -45,45

sub_beamgain = np.array([[-12,-6,-3,-6,-12],
                        [-6,-3,-1.5,-3,-6],
                        [-3,-1.5,0,-1.5,-3],
                        [-6,-3,-1.5,-3,-6],
                        [-12,-6,-3,-6,-12]])

beamarryGain = np.zeros((row*5,col*5))
for i in range(row):
    for j in range(col):
        startrow = i*5
        startcol = j*5
        beamarryGain[startrow:startrow+5,startcol:startcol+5] = sub_beamgain


# 波束增益图
# rowidx = np.linspace(azimuth_min,azimuth_max,row*5)
# colidx = np.linspace(elevation_min,elevation_max,col*5)
#
# X,Y = np.meshgrid(rowidx,colidx)
# plt.pcolormesh(X,Y,beamarryGain,cmap = 'jet')
# plt.colorbar()
# plt.show()

# 带targetInfo，存入有效信息
# targetNum = 10000
# targetInfo = np.zeros((targetNum,5))
# for i in range(targetNum):
#     rangeTmp = np.random.uniform(0,1000)
#     # rangeTmp = 1000
#     rowTmp = np.random.randint(0,row*5)
#     colTmp = np.random.randint(0,col*5)
#     targetInfo[i,0],targetInfo[i,1],targetInfo[i,2] = rangeTmp,rowTmp,colTmp
#     tmpGain = beamarryGain[rowTmp,colTmp]       #收发波束增益相同
#     #计算实际接收功率
#     Pr = Pt+Gt+Gr+20*np.log10(lamda)-40*np.log10(rangeTmp)+10*np.log10(sig)-L-30*np.log10(4-np.pi)+tmpGain+tmpGain+Gacc
#     targetInfo[i,3] = Pr
#     targetInfo[i,4] = Pr > Prmin
#     print(f'Target{i} Info: Range:{rangeTmp}(m)     Pr:{Pr}(dBm)    Prmin:{Prmin}(dBm)    Detection:{targetInfo[i,4]}')

#不加TAS，挨个扫频
rangeStep = np.linspace(0,600,50)
targetNum = 1e6
detectNum = 0
detectRate = np.zeros(50)
PrTmp = Pt+Gt+Gr+20*np.log10(lamda)+10*np.log10(sig)-L-30*np.log10(4-np.pi)
for n in range(len(rangeStep)):
    detectNum = 0
    start_time = time.perf_counter()
    for i in range(int(targetNum)):
        rangeTmp = np.random.uniform(0,400+rangeStep[n])
        rowTmp = np.random.randint(0,row*5)
        colTmp = np.random.randint(0,col*5)
        tmpGain = beamarryGain[rowTmp,colTmp]
        Pr = -40*np.log10(rangeTmp)+tmpGain+tmpGain+PrTmp+10*np.log10(accNum)
        detectNum += int(Pr>Prmin)
    end_time = time.perf_counter()
    # 计算运行时长（单位：秒）
    duration = end_time - start_time
    print(f"运行时间：{duration:.6f}秒")  # 保留6位小数
    detectRate[n] = detectNum/targetNum

plt.figure()
plt.plot(rangeStep+400,detectRate)
plt.xlabel('Range(m)')
plt.ylabel('DetectionRate')
plt.title('Scanning without Tas')
plt.grid()
plt.show()

#TAS扫描跟踪流程
detectNum = 0
maxTargetNum = 5
targetInfo = np.zeros((maxTargetNum,3))
# 初始化目标信息
for i in range(maxTargetNum):
    rangeTmp = np.random.uniform(0, 400 + 123) #123后续改成rangeStep[n]
    rowTmp = np.random.randint(0, row * 5)
    colTmp = np.random.randint(0, col * 5)
    tmpGain = beamarryGain[rowTmp,colTmp]
    targetInfo[i,0] = -40*np.log10(rangeTmp)+tmpGain*2+PrTmp+10*np.log10(accNum)
    if targetInfo[i,0] > Prmin:
        targetInfo[i,1] = 1
        if targetInfo[i,0]-3>Prmin:
            targetInfo[i,2] = 1
        else:
            targetInfo[i,2] = 0
    else:
        targetInfo[i,1] = 0
        if targetInfo[i, 0] + 3 > Prmin:
            targetInfo[i, 2] = 1
        else:
            targetInfo[i, 2] = 0

# 更新状态信息
detectNum += np.sum(targetInfo[:, 1])
for n in range(4):
    for i in range(maxTargetNum):
        if targetInfo[i,1] == 1 and targetInfo[]
