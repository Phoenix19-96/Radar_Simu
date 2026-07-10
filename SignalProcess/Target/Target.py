import numpy as np
from Config.SysConfig import SysConfig
from Config.SysConfig import SimulationConfig
class Target2D:
    def __init__(self,r,velocity,angle,RCS):
        #生成二维目标信息
        self.range = r  #单程距离
        self.v = velocity
        self.angle = angle
        self.RCS = RCS

class Target3D:
    """
    三维目标类
    参数:
        x: 目标初始位置x坐标，单位m
        y: 目标初始位置y坐标，单位m
        z: 目标初始位置z坐标，单位m
        vx: 目标初始速度x分量，单位m/s
        vy: 目标初始速度y分量，单位m/s
        vz: 目标初始速度z分量，单位m/s
        ax: 目标初始加速度x分量，单位m/s^2
        ay: 目标初始加速度y分量，单位m/s^2
        az: 目标初始加速度z分量，单位m/s^2
        RCS: 目标RCS，单位m^2
        t: 目标初始时间，单位s
    备注:
        1.雷达位置置于(0,0,0)，朝向y轴正方向，x方向为水平方向，z方向为垂直方向
    """
    def __init__(self,x,y,z,vx,vy,vz,ax,ay,az,RCS,t=0):
        #生成三维目标信息
        self.RCS = RCS
        #目标状态更新时间
        self.tStart = t
        #目标起始状态信息
        self.StartState = np.array([x+t*vx+t*t*ax/2,y+t*vy+t*t*ay/2,z+t*vz+t*t*az/2,vx+t*ax/2,vy+t*ay/2,vz+t*az/2,ax,ay,az])
        #目标轨迹信息
        self.Track = np.array([])

    def generateTrack(self,simuCfg:SimulationConfig,sysCfg:SysConfig):
        Track = np.empty((9,simuCfg.frameNum*sysCfg.Nc))
        for i in range(simuCfg.frameNum*sysCfg.Nc):
            dt = i * sysCfg.Tc
            deltaX = self.StartState[3]*dt + self.StartState[6]*dt*dt/2
            deltaY = self.StartState[4]*dt + self.StartState[7]*dt*dt/2
            deltaZ = self.StartState[5]*dt + self.StartState[8]*dt*dt/2
            deltaVx = self.StartState[6]*dt
            deltaVy = self.StartState[7]*dt
            deltaVz = self.StartState[8]*dt
            Track[:,i] = np.array([self.StartState[0]+deltaX,self.StartState[1]+deltaY,self.StartState[2]+deltaZ,self.StartState[3]+deltaVx,self.StartState[4]+deltaVy,self.StartState[5]+deltaVz,self.StartState[6],self.StartState[7],self.StartState[8]])
        self.Track = Track
    
    def getTargetRVP(self,simuCfg:SimulationConfig,syscfg:SysConfig):
        rvpMap = np.empty((4,syscfg.Nc*simuCfg.frameNum))
        for i in range(syscfg.Nc*simuCfg.frameNum):
            x = self.Track[0,i]
            y = self.Track[1,i]
            z = self.Track[2,i]
            vx = self.Track[3,i]
            vy = self.Track[4,i]
            vz = self.Track[5,i]
            
            Range = np.sqrt(x**2 + y**2 + z**2)
            Velocity = (x*vx + y*vy + z*vz) / Range
            Azimth = np.arctan2(y, x)
            Elevation = np.arctan2(z, np.sqrt(x**2 + y**2))
            rvpMap[:,i] = np.array([Range,Velocity,Azimth,Elevation])
        self.rvpMap = rvpMap
