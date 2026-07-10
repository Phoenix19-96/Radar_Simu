import numpy as np
from TargetAndTrack import trackObj

def UKF3d(targetObjTmp, trackObjTmp, dt, T, sigma):
    sigma_a, sigma_r, sigma_az, sigma_el = sigma
    N = int(T / dt)
    
    # -------------------------- UKF初始化 -------------------------    
    # 状态维度
    n_x = 9
    # 观测维度
    n_z = 3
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
    Q[0:3, 0:3] = Q_block  # x方向：px, py, pz
    Q[3:6, 3:6] = Q_block  # y方向：vx, vy, vz
    Q[6:9, 6:9] = Q_block  # z方向：ax, ay, az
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
    
    # UKF参数设置
    alpha = 1e-3  # 比例因子，通常取1e-3
    beta = 2.0     # 非负权重参数，对于高斯分布，最优值为2
    kappa = 0.0    # 次优尺度参数，通常取0
    lambda_ = alpha ** 2 * (n_x + kappa) - n_x  # 缩放参数
    
    # 计算权重
    Wm = np.zeros(2 * n_x + 1)
    Wc = np.zeros(2 * n_x + 1)
    Wm[0] = lambda_ / (n_x + lambda_)
    Wc[0] = lambda_ / (n_x + lambda_) + (1 - alpha ** 2 + beta)
    for i in range(1, 2 * n_x + 1):
        Wm[i] = 1 / (2 * (n_x + lambda_))
        Wc[i] = Wm[i]
    
    # 初始化估计状态和协方差
    x_est = np.zeros((N, 9))  # 估计状态
    x_est[0] = np.array(
        [trackObjTmp.trackX[0],trackObjTmp.trackY[0],trackObjTmp.trackZ[0],
         targetObjTmp.vx,targetObjTmp.vy,targetObjTmp.vz,
         targetObjTmp.ax,targetObjTmp.ay,targetObjTmp.az])
    
    P_est = np.zeros((N, 9, 9))  # 估计协方差矩阵
    P_est[0] = np.diag([
        0.1 ** 2, 0.1 ** 2, 0.1 ** 2,
        0.05 ** 2, 0.05 ** 2, 0.05 ** 2,
        0.05 ** 2, 0.05 ** 2, 0.05 ** 2])  # 初始协方差
    
    # ---------------------------读取观测量--------------------------
    z = np.zeros((N, 3))
    for i in range(N):
        z[i] = np.array([trackObjTmp.r[i], trackObjTmp.az[i], trackObjTmp.el[i]])
    
    # -------------------------- UKF迭代 --------------------------
    for k in range(1, N):
        # -------------------- 预测步骤 --------------------
        # 1. 提取上一时刻估计
        x_prev = x_est[k - 1]
        P_prev = P_est[k - 1]
        
        # 2. 生成Sigma点
        def generate_sigma_points(x, P, lambda_, n_x):
            sigma_points = np.zeros((2 * n_x + 1, n_x))
            sigma_points[0] = x
            
            # 计算平方根矩阵
            sqrt_P = np.linalg.cholesky((n_x + lambda_) * P)
            
            for i in range(n_x):
                sigma_points[i + 1] = x + sqrt_P[:, i]
                sigma_points[i + 1 + n_x] = x - sqrt_P[:, i]
            
            return sigma_points
        
        sigma_pts = generate_sigma_points(x_prev, P_prev, lambda_, n_x)
        
        # 3. 预测Sigma点
        sigma_pts_pred = np.zeros_like(sigma_pts)
        for i in range(2 * n_x + 1):
            sigma_pts_pred[i] = F @ sigma_pts[i].T
        
        # 4. 计算预测状态和协方差
        x_pred = np.sum(Wm[:, np.newaxis] * sigma_pts_pred, axis=0)
        
        P_pred = np.zeros((n_x, n_x))
        for i in range(2 * n_x + 1):
            diff = sigma_pts_pred[i] - x_pred
            P_pred += Wc[i] * np.outer(diff, diff)
        P_pred += Q
        
        # -------------------- 更新步骤 --------------------
        # 1. 转换Sigma点到观测空间
        sigma_pts_obs = np.zeros((2 * n_x + 1, n_z))
        for i in range(2 * n_x + 1):
            px_p, py_p, pz_p = sigma_pts_pred[i, 0], sigma_pts_pred[i, 1], sigma_pts_pred[i, 2]
            r_pred = np.sqrt(px_p ** 2 + py_p ** 2 + pz_p ** 2)
            theta_pred = np.arctan2(py_p, px_p)
            phi_pred = np.arctan2(pz_p, np.sqrt(px_p ** 2 + py_p ** 2))
            sigma_pts_obs[i] = np.array([r_pred, theta_pred, phi_pred])
        
        # 2. 计算观测预测和协方差
        z_pred = np.sum(Wm[:, np.newaxis] * sigma_pts_obs, axis=0)
        
        P_zz = np.zeros((n_z, n_z))
        for i in range(2 * n_x + 1):
            diff_obs = sigma_pts_obs[i] - z_pred
            # 处理角度周期性
            diff_obs[1] = (diff_obs[1] + np.pi) % (2 * np.pi) - np.pi
            diff_obs[2] = np.clip(diff_obs[2], -np.pi / 2, np.pi / 2)
            P_zz += Wc[i] * np.outer(diff_obs, diff_obs)
        P_zz += R
        
        # 3. 计算交叉协方差
        P_xz = np.zeros((n_x, n_z))
        for i in range(2 * n_x + 1):
            diff_x = sigma_pts_pred[i] - x_pred
            diff_obs = sigma_pts_obs[i] - z_pred
            # 处理角度周期性
            diff_obs[1] = (diff_obs[1] + np.pi) % (2 * np.pi) - np.pi
            diff_obs[2] = np.clip(diff_obs[2], -np.pi / 2, np.pi / 2)
            P_xz += Wc[i] * np.outer(diff_x, diff_obs)
        
        # 4. 卡尔曼增益
        K = P_xz @ np.linalg.pinv(P_zz)
        
        # 5. 残差计算
        y = z[k] - z_pred
        y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi  # 方位角归一化到[-π, π]
        y[2] = np.clip(y[2], -np.pi / 2, np.pi / 2)  # 仰角限制在[-π/2, π/2]
        
        # 6. 更新状态估计
        x_update = x_pred + K @ y.T
        
        # 7. 更新协方差矩阵
        P_update = P_pred - K @ P_zz @ K.T
        
        # 保存结果
        x_est[k] = x_update
        P_est[k] = P_update
    
    return x_est
