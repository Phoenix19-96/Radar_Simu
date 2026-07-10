import numpy as np

class SysConfig:
    def __init__(self,dt_tx,dt_rx):
        # 系统扫频参数
        self.fc = 77e9                      # 雷达中心频率
        self.BandWidth = 60e6               # 雷达扫频带宽
        self.c = 3e8                        # 光速
        self.lambda_ = self.c/self.fc       # 波长
        self.snr_dB = 10                    # 信噪比
        self.snr = 10**(self.snr_dB/10)     # 信噪比线性值

        self.Tc = 8.333e-6                  # 回波持续时间
        self.fs = 122.88e6                  # 采样率
        self.Ts = 1 / self.fs               # 采样时间间隔
        self.Ns = np.round(self.Tc*self.fs).astype(int)                      # 采样点数
        self.slope = self.BandWidth/self.Tc                                  # 扫频斜率
        self.Nc = 128                       # 慢时间累积帧个数

        # 天线阵列参数
        self.Ntx = 4  # 发送天线数量
        self.Nrx = 4  # 接收天线数量
        self.dt_tx = dt_tx * self.lambda_  # 发送天线间距
        self.dt_rx = dt_rx * self.lambda_  # 接收天线间距
        self.dt_std = 0.01 * self.lambda_  # 接收天线间距误差标准差

        # ddm模式相关配置
        self.emptyband = 2
        self.txphaseshift = np.array([2 * np.pi * 0 / (self.Ntx + self.emptyband),2 * np.pi * 1 / (self.Ntx + self.emptyband),2 * np.pi * 2 / (self.Ntx + self.emptyband),2 * np.pi * 3 / (self.Ntx + self.emptyband)])
        self.ddmsubband = (self.Ntx + self.emptyband)
        self.Ncddm = int(self.Nc/self.ddmsubband)
        # 虚拟孔径阵列
        self.Nvirtual = self.Ntx * self.Nrx  # 虚拟阵元数量
        self.Nanglebin = self.Nvirtual * 4   # 角度维分辨率，暂时置于SysConfig内，后续转移到测角算法配置中

        #距离维和速度维分辨率
        self.rstep_bin = self.c/2/self.BandWidth
        self.vstep_bin = self.lambda_/self.Tc/2/self.Nc
        self.max_range = self.rstep_bin*self.Ns/2
        self.max_velocity = self.lambda_/self.Tc/4
        self.max_velocity_subband = self.max_velocity/(self.ddmsubband/2)

        # 生成天线位置
        self.tx_positions = self.generate_tx_positions()
        self.rx_positions = self.generate_rx_positions()
        self.virtual_positions = self.generate_virtual_positions()



    def generate_tx_positions(self):
        """生成发送天线位置"""
        positions = np.zeros(self.Ntx)
        for i in range(self.Ntx):
            positions[i] = i * self.dt_tx
        return positions

    def generate_rx_positions(self):
        """生成接收天线位置，包含高斯分布随机误差"""
        positions = np.zeros(self.Nrx)
        for i in range(self.Nrx):
            # 每个阵元的位置包含高斯分布的随机误差
            random_error = np.random.normal(0, self.dt_std)
            # positions[i] = i * self.dt_rx + random_error
            positions[i] = i * self.dt_rx
        return positions

    def generate_virtual_positions(self):
        """生成虚拟孔径阵列位置"""
        positions = np.zeros(self.Nvirtual)
        idx = 0
        for i in range(self.Ntx):
            for j in range(self.Nrx):
                positions[idx] = self.tx_positions[i] + self.rx_positions[j]
                idx += 1
        return positions

class SimulationConfig:
    def __init__(self,SysConfig):
        self.frameNum = 10
        self.t_perFrame = SysConfig.Tc * SysConfig.Nc
        self.t_sim = self.frameNum * self.t_perFrame