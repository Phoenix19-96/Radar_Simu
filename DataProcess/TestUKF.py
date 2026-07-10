import numpy as np
from matplotlib import pyplot as plt
import TargetAndTrack
from Algorithm import UKF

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
# 观测噪声协方差矩阵R
R = np.diag([sigma_r**2, sigma_az**2,sigma_el**2])

# 生成目标初始化信息
targetNum = 3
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
    # xTmp,yTmp,zTmp = 100,100,100
    # vxTmp,vyTmp,vzTmp = 20,20,20
    # axTmp = 0.5
    # ayTmp = 0.3
    # azTmp = 0.5
    targetList[i] = TargetAndTrack.targetObj(xTmp,yTmp,zTmp,vxTmp,vyTmp,vzTmp,axTmp,ayTmp,azTmp)

# generate track in trackList
trackNum = targetNum
realtrackList = np.empty(trackNum,dtype=TargetAndTrack.trackObj)
meastrackList = np.empty(trackNum,dtype=TargetAndTrack.trackObj)
esttrackList = np.empty(trackNum,dtype=TargetAndTrack.trackObj)
for i in range(trackNum):
    realtrackList[i] = TargetAndTrack.trackObj(n)
    meastrackList[i] = TargetAndTrack.trackObj(n)
    esttrackList[i] = TargetAndTrack.trackObj(n)
    realtrackList[i].TrackGenbyTarget(targetList[i],T,dt,sigma)
    meastrackList[i].measureTrackGen(realtrackList[i], sigma)
    xEst = UKF.UKF3d(targetList[i],meastrackList[i],dt,T,sigma)
    esttrackList[i].TrackGenbyEst(xEst,n)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
for i in range(trackNum):
    ax.plot(realtrackList[i].trackX,realtrackList[i].trackY,realtrackList[i].trackZ,c = 'r', label='真实轨迹' if i == 0 else '')
    ax.scatter(meastrackList[i].trackX, meastrackList[i].trackY, meastrackList[i].trackZ, c = 'b', marker = 'o',alpha = 0.1, label='观测值' if i == 0 else '')
    ax.plot(esttrackList[i].trackX,esttrackList[i].trackY,esttrackList[i].trackZ,c = 'g', label='UKF估计轨迹' if i == 0 else '')
    # ax.scatter(esttrackList[i].trackX,esttrackList[i].trackY,esttrackList[i].trackZ,c = 'g',marker='*',alpha = 0.1)

ax.set_xlabel('X 坐标 (m)')
ax.set_ylabel('Y 坐标 (m)')
ax.set_zlabel('Z 坐标 (m)')
ax.legend()
plt.tight_layout()
plt.show()

# 计算并显示估计误差
print("UKF估计误差分析：")
for i in range(trackNum):
    pos_error = np.sqrt(
        (realtrackList[i].trackX - esttrackList[i].trackX)**2 +
        (realtrackList[i].trackY - esttrackList[i].trackY)**2 +
        (realtrackList[i].trackZ - esttrackList[i].trackZ)**2
    )
    print(f"目标 {i+1}：")
    print(f"  平均位置误差：{np.mean(pos_error):.2f} m")
    print(f"  最大位置误差：{np.max(pos_error):.2f} m")
    print(f"  最小位置误差：{np.min(pos_error):.2f} m")



