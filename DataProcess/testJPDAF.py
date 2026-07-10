import numpy as np
from matplotlib import pyplot as plt
import TargetAndTrack
from Algorithm.JPDAF import JPDAFTracker
from scipy.stats import chi2  # 用于计算验证门阈值
from Algorithm import KF

# -------------------------- 参数设置 --------------------------
dt = 0.1  # 时间步长（s）
T = 50    # 总仿真时间（s）
n = int(T / dt)  # 总步数

# 过程噪声（加速度噪声）
sigma_a = 0.01  # 加速度标准差（m/s²）
# 观测噪声
sigma_r = 20  # 距离测量标准差（m）
sigma_az = 0.1  # 方位角度测量标准差（rad）
sigma_el = 0.1  # 俯仰角度测量标准差（rad）
sigma = np.array([sigma_a,sigma_r,sigma_az,sigma_el])
# 杂波参数
lambda_c = 10  # 杂波密度（每步平均杂波数）
gate_threshold = chi2.ppf(0.97, 3)  # 3维观测的验证门阈值（95%置信度）


# 观测噪声协方差矩阵R
R = np.diag([sigma_r**2, sigma_az**2,sigma_el**2])

# 生成目标初始化信息
targetNum = 5
posMax = 500
vMax = 30
aMax = 1
targetList = np.empty(targetNum,dtype=TargetAndTrack.targetObj)
# generate targets in targetList
for i in range(targetNum):
    xTmp = np.random.uniform(-posMax,posMax)
    yTmp = np.random.uniform(-posMax,posMax)
    zTmp = np.random.uniform(-posMax,posMax)
    vxTmp = np.random.uniform(-vMax, vMax)
    vyTmp = np.random.uniform(-vMax, vMax)
    vzTmp = np.random.uniform(-vMax, vMax)
    axTmp = np.random.uniform(-aMax, aMax)
    ayTmp = np.random.uniform(-aMax, aMax)
    azTmp = np.random.uniform(-aMax, aMax)
    xTmp,yTmp,zTmp = 0,0,0
    # vxTmp,vyTmp,vzTmp = 20,20,20
    # axTmp = 0.5
    # ayTmp = 0.3
    # azTmp = 0.5
    targetList[i] = TargetAndTrack.targetObj(xTmp,yTmp,zTmp,vxTmp,vyTmp,vzTmp,axTmp,ayTmp,azTmp)

# generate track in trackList
trackNum = targetNum
realtrackList = np.empty(trackNum,dtype=TargetAndTrack.trackObj)
meastrackList = np.empty(trackNum,dtype=TargetAndTrack.trackObj)
measclutarckList = np.empty(trackNum,dtype=TargetAndTrack.trackObj)
esttrackList = np.empty(trackNum,dtype=TargetAndTrack.trackObj)

for i in range(trackNum):
    realtrackList[i] = TargetAndTrack.trackObj(n)
    meastrackList[i] = TargetAndTrack.trackObj(n)
    esttrackList[i] = TargetAndTrack.trackObj(n)
    realtrackList[i].TrackGenbyTarget(targetList[i],T,dt,sigma)
    meastrackList[i].measureTrackGen(realtrackList[i], sigma)

measurements_sequence = TargetAndTrack.generateMeasurements(meastrackList,n,targetNum,lambda_c,posMax)
tracker = JPDAFTracker(targetList, dt, T, sigma, gate_threshold)
tracker.run(measurements_sequence)

# 绘图格式转化
measurements_sequence = [vec for sublist in measurements_sequence for vec in sublist]
measclutterTrack = TargetAndTrack.trackObj(len(measurements_sequence))
measclutterTrack.TrackGenbyMeasurement(np.array(measurements_sequence),len(measurements_sequence))


fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
corlor = ['r','b','y','black']
for i in range(trackNum):
    ax.plot(realtrackList[i].trackX,realtrackList[i].trackY,realtrackList[i].trackZ
            ,c = 'r', linestyle='--', label=f'Target{i+1}-realTrack',linewidth=1)
    # ax.scatter(meastrackList[i].trackX, meastrackList[i].trackY, meastrackList[i].trackZ, c='b', marker='o',alpha = 0.1)
    ax.plot(tracker.x_est[i, :, 0], tracker.x_est[i, :, 1], tracker.x_est[i, :, 2],
                c='g', linestyle='--', label=f'Target{i+1}-estTrack',linewidth=1)
ax.scatter(measclutterTrack.trackX,measclutterTrack.trackY,measclutterTrack.trackZ,c = 'y',marker='o',alpha = 0.2)
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('3DTrack(JPDAF)')
# ax.legend()
ax.grid()
plt.tight_layout()
plt.show()


aa = 0

