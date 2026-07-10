import numpy as np
from Config.SysConfig import SysConfig
from Config.SysConfig import SimulationConfig

class AntennaProcess:
    def __init__(self,sysCfg:SysConfig,simuCfg:SimulationConfig):
        self.sysCfg = sysCfg
        self.simuCfg = simuCfg
    
    