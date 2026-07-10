import numpy as np
from Config.SysConfig import SysConfig
from Config.SysConfig import SimulationConfig

def generateTrackList(targetList,simuCfg,sysCfg):
    """
    生成目标轨迹列表
    参数:
        targetList: 目标列表
        syscfg: 系统配置
    返回:
        trackList: 目标轨迹列表
    """
    for target in targetList:
        target.generateTrack(simuCfg,sysCfg)
        target.getTargetRVP(simuCfg,sysCfg)
    return 0

def generate_received_signal(targetList,simucfg:SimulationConfig,syscfg:SysConfig,frameIdx):
    """
    生成LFM信号
    参数:
        targetList: 目标列表
        simucfg: 仿真配置
        syscfg: 系统配置
    返回:
        lfm: 各个天线接收到的单frameLFM信号
    """
    # 初始化接收信号矩阵 (采样点数,chirp数,接收阵元个数)
    received_signal = np.empty((syscfg.Ns,syscfg.Nc,syscfg.Nrx),dtype=complex)

    # DDM模式下，每个接收天线收到来自4个发射天线的发送数据，接收数据是4根发射天线的叠加
    for rxIdx in range(syscfg.Nrx):
        # 生成每根发射天线的数据
        for txIdx in range(syscfg.Ntx):
            # 对目标进行遍历
            for target in targetList:
                aa = 0
        

