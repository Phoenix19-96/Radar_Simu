import numpy as np
import matplotlib.pyplot as plt
from Config.SysConfig import SysConfig, SimulationConfig
from Target.Target import Target3D
import lib.source as source



# 主链路函数
def radar_mainlink(sysCfg,simuCfg):
    """主链路函数"""
    # 根据目标和系统配置生成目标轨迹
    targetNum = 2
    targetList = []
    
    targetList.append(Target3D(50, 100, 0, -5/3.6, 0, 0, 0, 0, 0 ,0))    # 目标1
    targetList.append(Target3D(50, 200, 0, -5/3.6, 0, 0, 0, 0, 0 ,5))    # 目标2
    if targetNum != len(targetList):
        raise ValueError("目标数量与目标列表长度不一致")
    # 生成目标轨迹列表
    source.generateTrackList(targetList, simuCfg,sysCfg)
    # 以frame为循环进行仿真 
    for frameIdx in range(sysCfg.Nc*simuCfg.frameNum):
        aa = 0


if __name__ == '__main__':
    # 系统配置
    sysCfg = SysConfig(1,1)
    simuCfg = SimulationConfig(sysCfg)
    # 主链路函数
    radar_mainlink(sysCfg,simuCfg)