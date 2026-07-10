import numpy as np
from scipy.special import iv  # 零阶修正贝塞尔函数
from scipy.integrate import quad

def calc_Pd(eta, Pfa):
    VT_over_N0 = -np.log(Pfa)  # 阈值V_T/N0
    # 积分函数：信号+噪声的PDF（y = x/N0）
    integrand = lambda y: np.exp(-(y + eta)) * iv(0, 2 * np.sqrt(eta * y))
    # 积分区间[VT_over_N0, ∞)，计算Pd
    Pd, _ = quad(integrand, VT_over_N0, np.inf)
    return Pd

# 给定Pfa和目标Pd，反求最小eta（SNR线性值）
def find_min_SNR(Pfa, target_Pd):
    from scipy.optimize import fsolve
    # 定义方程：calc_Pd(eta) - target_Pd = 0
    equation = lambda eta: calc_Pd(eta, Pfa) - target_Pd
    # 初始猜测（根据经验设置，如10~30）
    eta_init = 20
    eta_min = fsolve(equation, eta_init)[0]
    return eta_min, 10*np.log10(eta_min)  # 返回线性值和dB值

# 示例：Pfa=1e-6，Pd=0.9
Pfa = 1e-6
target_Pd = 0.9
eta_min_linear, eta_min_dB = find_min_SNR(Pfa, target_Pd)
print(f"最小单脉冲SNR（线性）：{eta_min_linear:.2f}")
print(f"最小单脉冲SNR（dB）：{eta_min_dB:.2f} dB")