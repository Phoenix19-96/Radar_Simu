import numpy as np

class targetObj:
    # v - m/s  a - m/s2
    def __init__(self,x,y,z,vx,vy,vz,ax,ay,az):
        self.x = x
        self.y = y
        self.z = z
        self.vx = vx
        self.vy = vy
        self.vz = vz
        self.ax = ax
        self.ay = ay
        self.az = az


class trackObj:
    def __init__(self,n):
        self.trackX = np.zeros(n)
        self.trackY = np.zeros(n)
        self.trackZ = np.zeros(n)
        self.r = np.zeros(n)
        self.az = np.zeros(n)
        self.el = np.zeros(n)
    def TrackGenbyTarget(self,targetObj,T,dt,sigma):
        sigma_a,_,_,_ = sigma
        n = int(T/dt)
        dt2 = dt ** 2
        self.trackX[0] = targetObj.x
        self.trackY[0] = targetObj.y
        self.trackZ[0] = targetObj.z
        vx_pre = targetObj.vx
        vy_pre = targetObj.vy
        vz_pre = targetObj.vz
        for k in range(1,n):
            noise_ax = np.random.normal(0, sigma_a)
            noise_ay = np.random.normal(0, sigma_a)
            noise_az = np.random.normal(0, sigma_a)
            axTmp = targetObj.ax + noise_ax
            ayTmp = targetObj.ay + noise_ay
            azTmp = targetObj.az + noise_az
            self.trackX[k] = self.trackX[k - 1] + vx_pre * dt + axTmp * dt2
            self.trackY[k] = self.trackY[k - 1] + vy_pre * dt + ayTmp * dt2
            self.trackZ[k] = self.trackZ[k - 1] + vz_pre * dt + azTmp * dt2
            vx_pre = vx_pre + axTmp*dt
            vy_pre = vy_pre + ayTmp*dt
            vz_pre = vz_pre + azTmp*dt
        for k in range(n):
            self.r[k] = np.sqrt(self.trackX[k] ** 2 + self.trackY[k] ** 2 + self.trackZ[k] ** 2)
            self.az[k] = np.atan2(self.trackY[k],self.trackX[k])
            rho = np.sqrt(self.trackX[k] ** 2 + self.trackY[k] ** 2)
            if rho == 0:
                # 特殊情况：点在z轴上，方位角无意义，俯仰角根据z的方向确定
                self.el[k] = np.pi / 2 if self.trackZ[k] > 0 else (-np.pi / 2 if self.trackZ[k] < 0 else 0.0)
            else:
                self.el[k] = np.atan2(self.trackZ[k], rho)

    def measureTrackGen(self,trueTrackObj,sigma):
        _,sigma_r,sigma_az,sigma_el = sigma
        if(np.size(trueTrackObj)!=np.size(self)):
            print("Size between trueTrackObj and targetObjMeas are different.")
        else:
            n = np.size(trueTrackObj.r)
            for i in range(n):
                r_noise = np.random.normal(0, sigma_r)
                az_noise = np.random.normal(0,sigma_az)
                el_noise = np.random.normal(0,sigma_el)
                self.r[i] = trueTrackObj.r[i] + r_noise
                self.az[i] = trueTrackObj.az[i] + az_noise
                self.el[i] = trueTrackObj.el[i] + el_noise
                rho = self.r[i] * np.cos(self.el[i])
                self.trackX[i] = rho * np.cos(self.az[i])
                self.trackY[i] = rho * np.sin(self.az[i])
                self.trackZ[i] = self.r[i] * np.sin(self.el[i])

        return 0
    def TrackGenbyEst(self,xEst,n):
        # self.trackX = xEst[:,0]
        # self.trackY = xEst[:,3]
        # self.trackZ = xEst[:,6]
        self.trackX = xEst[:,0]
        self.trackY = xEst[:,1]
        self.trackZ = xEst[:,2]
        for k in range(n):
            self.r[k] = np.sqrt(self.trackX[k] ** 2 + self.trackY[k] ** 2 + self.trackZ[k] ** 2)
            self.az[k] = np.atan2(self.trackY[k],self.trackX[k])
            rho = np.sqrt(self.trackX[k] ** 2 + self.trackY[k] ** 2)
            if rho == 0:
                # 特殊情况：点在z轴上，方位角无意义，俯仰角根据z的方向确定
                self.el[k] = np.pi / 2 if self.trackZ[k] > 0 else (-np.pi / 2 if self.trackZ[k] < 0 else 0.0)
            else:
                self.el[k] = np.atan2(self.trackZ[k], rho)
    def TrackGenbyMeasurement(self,measurements_sequence,n):
        self.r = measurements_sequence[:,0]
        self.az = measurements_sequence[:,1]
        self.el = measurements_sequence[:,2]
        for i in range(n):
            rho = self.r[i] * np.cos(self.el[i])
            self.trackX[i] = rho * np.cos(self.az[i])
            self.trackY[i] = rho * np.sin(self.az[i])
            self.trackZ[i] = self.r[i] * np.sin(self.el[i])

#对已有观测轨迹增加杂波点
def TrackwithClusterGen(measTrackObj,lamda_c, posMax):

    # 生成杂波（均匀分布在观测空间）
    n_clutter = np.random.poisson(lamda_c)  # 杂波数量服从泊松分布
    n = np.size(measTrackObj.r)
    meascluTrackObj = trackObj(n*(n_clutter+1))
    for i in range(n):
        meascluTrackObj.r[i*(n_clutter+1)],meascluTrackObj.az[i*(n_clutter+1)],meascluTrackObj.el[i*(n_clutter+1)] \
            = measTrackObj.r[i] ,measTrackObj.az[i],measTrackObj.el[i]
        meascluTrackObj.trackX[i*(n_clutter+1)],meascluTrackObj.trackY[i*(n_clutter+1)],meascluTrackObj.trackZ[i*(n_clutter+1)] \
            = measTrackObj.trackX[i] ,measTrackObj.trackY[i],measTrackObj.trackZ[i]
        for j in range(n_clutter):
            # 杂波距离范围：0~posMaxm，角度范围：theta(-π,π)，phi(-π/2,π/2)
            r_clutter = np.random.uniform(0, posMax)
            az_clutter = np.random.uniform(-np.pi, np.pi)
            el_clutter = np.random.uniform(-np.pi / 2, np.pi / 2)
            rho = r_clutter * np.cos(el_clutter)
            x_clutter = rho * np.cos(az_clutter)
            y_clutter = rho * np.sin(az_clutter)
            z_clutter = r_clutter*np.sin(el_clutter)
            meascluTrackObj.r[i * (n_clutter+1)+j+1], meascluTrackObj.az[i * (n_clutter+1)+j+1], meascluTrackObj.el[i *(n_clutter+1)+j+1] \
                = r_clutter,az_clutter,el_clutter
            meascluTrackObj.trackX[i*(n_clutter+1)+j+1],meascluTrackObj.trackY[i*(n_clutter+1)+j+1],meascluTrackObj.trackZ[i*(n_clutter+1)+j+1] \
                = x_clutter,y_clutter,z_clutter
    return meascluTrackObj

# 生成所有时刻的观测序列(含杂波)
def generateMeasurements(meastrackList,nSteps,targetsNum,lamda_c,posMax):
    measurements_sequence = []
    for k in range(nSteps):
        #生成带杂波的观测数据
        measurements = []
        for i in range(targetsNum):
            rTmp = meastrackList[i].r[k]
            azTmp = meastrackList[i].az[k]
            elTmp = meastrackList[i].el[k]
            z = np.array([rTmp,azTmp,elTmp])
            measurements.append(z)

        # 生成杂波（均匀分布在观测空间）
        n_clutter = np.random.poisson(lamda_c)  # 杂波数量服从泊松分布
        for _ in range(n_clutter):
            # 杂波距离范围：0~posMaxm，角度范围：theta(-π,π)，phi(-π/2,π/2)
            r_clutter = np.random.uniform(0, posMax)
            az_clutter = np.random.uniform(-np.pi, np.pi)
            el_clutter = np.random.uniform(-np.pi / 2, np.pi / 2)
            z = np.array([r_clutter,az_clutter,el_clutter])
            measurements.append(z)
        measurements_sequence.append(measurements)
    return measurements_sequence