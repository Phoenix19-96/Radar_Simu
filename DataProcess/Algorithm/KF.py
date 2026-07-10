import numpy as np
from TargetAndTrack import trackObj
def EKF3d(targetObjTmp, trackObjTmp, dt, T, sigma):
    sigma_a, sigma_r, sigma_az, sigma_el = sigma
    N = int(T / dt)
    # -------------------------- EKF初始化 -------------------------
    # 过程噪声协方差矩阵Q（基于连续噪声离散化）
    dt2 = dt ** 2
    dt3 = dt ** 3
    dt4 = dt ** 4
    dt5 = dt ** 5
    # 单个方向（如x）的噪声子矩阵（3×3）
    Q_block = sigma_a ** 2 * np.array([
        [dt5 / 20, dt4 / 8, dt3 / 6],
        [dt4 / 8, dt3 / 3, dt2 / 2],
        [dt3 / 6, dt2 / 2, dt]
    ])
    # 构造9×9的Q矩阵（块对角矩阵，x/y/z方向子矩阵相同）
    Q = np.zeros((9, 9))
    Q[0:3, 0:3] = Q_block  # x方向：px, vx, ax
    Q[3:6, 3:6] = Q_block  # y方向：py, vy, ay
    Q[6:9, 6:9] = Q_block  # z方向：pz, vz, az
    # 观测噪声协方差矩阵R
    R = np.diag([sigma_r ** 2, sigma_az ** 2, sigma_el ** 2])
    # 构建状态转移矩阵F（9×9，变加速模型）
    dt_half = dt / 2

    F = np.array([[1,0,0,dt,0,0,dt_half*dt,0,0],
                  [0,1,0,0,dt,0,0,dt_half*dt,0],
                  [0,0,1,0,0,dt,0,0,dt_half*dt],
                  [0,0,0,1,0,0,dt,0,0],
                  [0,0,0,0,1,0,0,dt,0],
                  [0,0,0,0,0,1,0,0,dt],
                  [0,0,0,0,0,0,1,0,0],
                  [0,0,0,0,0,0,0,1,0],
                  [0,0,0,0,0,0,0,0,1]
                  ])


    # 初始化估计状态和协方差
    x_est = np.zeros((N, 9))  # 估计状态
    # x_est[0] = np.array([trackObjTmp.trackX[0],targetObjTmp.vx,targetObjTmp.ax,trackObjTmp.trackY[0],targetObjTmp.vy,targetObjTmp.ay,trackObjTmp.trackZ[0],targetObjTmp.vz,targetObjTmp.az])     # 初始估计（带误差）,速度和加速度采用测量值
    x_est[0] = np.array(
        [trackObjTmp.trackX[0],trackObjTmp.trackY[0],trackObjTmp.trackZ[0],
         targetObjTmp.vx,targetObjTmp.vy,targetObjTmp.vz,
         targetObjTmp.ax,targetObjTmp.ay,targetObjTmp.az])

    P_est = np.zeros((N, 9, 9))  # 估计协方差矩阵
    P_est[0] = np.diag([
        0.1 ** 2, 0.1 ** 2, 0.1 * 2,
        0.05 ** 2, 0.05 ** 2, 0.05 ** 2,
        0.05 ** 2, 0.05 ** 2, 0.05 ** 2])  # 初始协方差

    # ---------------------------读取观测量--------------------------
    z = np.zeros((N, 3))
    for i in range(N):
        z[i] = np.array([trackObjTmp.r[i], trackObjTmp.az[i], trackObjTmp.el[i]])
    # -------------------------- EKF迭代 --------------------------
    for k in range(1, N):
        # -------------------- 预测步骤 --------------------
        # 1. 提取上一时刻估计
        x_prev = x_est[k - 1]
        P_prev = P_est[k - 1]
        # 2. 预测状态
        x_pred = F @ x_prev.T
        # 3. 预测协方差
        P_pred = F @ P_prev @ F.T + Q
        # -------------------- 更新步骤 --------------------
        # 1. 观测预测 z_pred = h(x_pred)（仅与位置相关）
        px_p, py_p, pz_p = x_pred[0], x_pred[1], x_pred[2]
        r_pred = np.sqrt(px_p ** 2 + py_p ** 2 + pz_p ** 2)
        theta_pred = np.arctan2(py_p, px_p)
        phi_pred = np.arctan2(pz_p, np.sqrt(px_p ** 2 + py_p ** 2))
        z_pred = np.array([r_pred, theta_pred, phi_pred])
        # 2. 观测雅克比矩阵H（3×9，仅位置对观测有影响）
        if r_pred < 1e-6:
            H = np.zeros((3, 9))
        else:
            sqrt_xy = np.sqrt(px_p ** 2 + py_p ** 2)
            if sqrt_xy < 1e-6:
                H = np.zeros((3, 9))
            else:
                H = np.array([
                    # 距离r对px, py, pz的偏导（后6列全0）
                    [px_p / r_pred, py_p / r_pred, pz_p / r_pred, 0, 0, 0, 0, 0, 0],
                    # 方位角theta对px, py的偏导
                    [-py_p / (px_p ** 2 + py_p ** 2), px_p / (px_p ** 2 + py_p ** 2), 0, 0, 0, 0, 0, 0, 0],
                    # 仰角phi对px, py, pz的偏导
                    [-px_p * pz_p / (r_pred ** 2 * sqrt_xy), -py_p * pz_p / (r_pred ** 2 * sqrt_xy),
                     sqrt_xy / (r_pred ** 2), 0, 0, 0, 0, 0, 0]
                ])
        # 3. 残差 y = z_measured - z_pred（处理角度周期性）
        y = z[k] - z_pred
        y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi  # 方位角归一化到[-π, π]
        y[2] = np.clip(y[2], -np.pi / 2, np.pi / 2)  # 仰角限制在[-π/2, π/2]
        # y[2] = (y[2] + np.pi) % (2 * np.pi) - np.pi
        # 4. 残差协方差 S = H @ P_pred @ H.T + R
        S = H @ P_pred @ H.T + R

        # 5. 卡尔曼增益 K = P_pred @ H.T @ S^{-1}（用伪逆避免奇异）
        K = P_pred @ H.T @ np.linalg.pinv(S)

        # 6. 更新状态估计
        x_update = x_pred + K @ y.T

        # 7. 更新协方差矩阵
        I = np.eye(9)
        P_update = (I - K @ H) @ P_pred

        # 保存结果
        x_est[k] = x_update
        P_est[k] = P_update

    return x_est

    #------------------------Data association（数据关联算法）--------------------------------
    # 数据关联是指：
    # 计算当前帧中，从检测器检测到的每一个观测值与前一帧跟踪器中可能的各种跟踪目标之间的关联概率，通过概率的匹配度去关联前后帧之间的信息。
    # 确定传感器接收到的量测和目标源之间的对应关系，这种关系在传感器观测过程和目标跟踪环境中存在着各种不确定性和随机性。
    # 在目标检测的基础上寻找最优的关联目标对。