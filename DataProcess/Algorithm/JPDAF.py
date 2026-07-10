import numpy as np
#from scipy.stats import chi2

class JPDAFTracker:
    def __init__(self,targetList,dt,T,sigma,gateThr):
        self.targetsNum = np.size(targetList)
        self.dt = dt
        sigma_a,sigma_r,sigma_az,sigma_el = sigma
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
        self.Q = Q
        self.R = R
        self.gateThr = gateThr
        nSteps = int(T/dt)
        #初始化每个目标的状态估计和协方差
        self.x = np.zeros((self.targetsNum,9))
        self.P = np.zeros((self.targetsNum,9,9))
        for i in range(self.targetsNum):
            # self.x[i] = [targetList[i].x,targetList[i].y,targetList[i].z,
            #              targetList[i].vx,targetList[i].vy,targetList[i].vz,
            #              targetList[i].ax,targetList[i].ay,targetList[i].az]
            aa = targetList[i].x+np.random.uniform(-10,10)
            self.x[i] = [targetList[i].x+np.random.uniform(-10,10),targetList[i].y+np.random.uniform(-10,10),targetList[i].z+np.random.uniform(-10,10),
                         targetList[i].vx+np.random.uniform(-1,1),targetList[i].vy+np.random.uniform(-1,1),targetList[i].vz+np.random.uniform(-1,1),
                         targetList[i].ax+np.random.uniform(-0.1,0.1),targetList[i].ay+np.random.uniform(-0.1,0.1),targetList[i].az+np.random.uniform(-0.1,0.1)]
            self.P[i] = np.diag([
                         0.1 ** 2, 0.1 ** 2, 0.1 * 2,
                         0.05 ** 2, 0.05 ** 2, 0.05 ** 2,
                         0.05 ** 2, 0.05 ** 2, 0.05 ** 2])  # 初始协方差

        self.x_est = np.zeros((self.targetsNum,nSteps,9))
        self.x_est[:,0] = self.x    #初始化

    def predict(self):
        # 对每个目标执行EKF预测步骤
        dt = self.dt
        dt_half = dt / 2
        # 状态转移矩阵F（9×9）
        F = np.array([[1, 0, 0, dt, 0, 0, dt_half * dt, 0, 0],
                      [0, 1, 0, 0, dt, 0, 0, dt_half * dt, 0],
                      [0, 0, 1, 0, 0, dt, 0, 0, dt_half * dt],
                      [0, 0, 0, 1, 0, 0, dt, 0, 0],
                      [0, 0, 0, 0, 1, 0, 0, dt, 0],
                      [0, 0, 0, 0, 0, 1, 0, 0, dt],
                      [0, 0, 0, 0, 0, 0, 1, 0, 0],
                      [0, 0, 0, 0, 0, 0, 0, 1, 0],
                      [0, 0, 0, 0, 0, 0, 0, 0, 1]
                      ])
        for i in range(self.targetsNum):
            # 预测状态：x_pred = F @ x_prev
            self.x[i] = F @ self.x[i]
            # 预测协方差：P_pred = F @ P_prev @ F.T + Q
            self.P[i] = F @ self.P[i] @ F.T + self.Q


    def get_observation_jacobian(self, x_pred):
        # 计算观测雅克比矩阵H（3×9）
        px_p, py_p, pz_p = x_pred[0], x_pred[1], x_pred[2]
        r_pred = np.sqrt(px_p**2 + py_p**2 + pz_p**2)
        if r_pred < 1e-6:
            H = np.zeros((3, 9))
        else:
            sqrt_xy = np.sqrt(px_p**2 + py_p**2)
            if sqrt_xy < 1e-6:
                H =  np.zeros((3, 9))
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
        return H

    def compute_gate(self, x_pred, P_pred, z):
        # 计算观测z是否在目标的验证门内（马氏距离 <= 阈值）
        px_p, py_p, pz_p = x_pred[0], x_pred[1], x_pred[2]
        # 预测观测
        r_pred = np.sqrt(px_p ** 2 + py_p ** 2 + pz_p ** 2)
        theta_pred = np.arctan2(py_p, px_p)
        phi_pred = np.arctan2(pz_p, np.sqrt(px_p ** 2 + py_p ** 2))
        z_pred = np.array([r_pred, theta_pred, phi_pred])

        # 残差（处理角度周期性）
        y = z - z_pred
        y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi  # 方位角归一化
        y[2] = np.clip(y[2], -np.pi / 2, np.pi / 2)  # 仰角限制

        # 观测雅克比矩阵
        H = self.get_observation_jacobian(x_pred)
        # 残差协方差
        S = H @ P_pred @ H.T + self.R
        # 马氏距离平方
        mahalanobis2 = y.T @ np.linalg.pinv(S) @ y
        return mahalanobis2 <= self.gateThr, y, H, S

    def compute_association_probabilities(self, measurements):
        n_meas = len(measurements)
        # 1. 计算每个目标的验证门内观测
        gate_matrix = np.zeros((self.targetsNum, n_meas), dtype=bool)  # 目标i是否与观测j关联
        y_matrix = np.zeros((self.targetsNum, n_meas, 3))  # 残差
        H_matrix = np.zeros((self.targetsNum, n_meas, 3, 9))  # 雅克比矩阵
        S_matrix = np.zeros((self.targetsNum, n_meas, 3, 3))  # 残差协方差

        for i in range(self.targetsNum):
            for j in range(n_meas):
                in_gate, y, H, S = self.compute_gate(self.x[i], self.P[i], measurements[j])
                gate_matrix[i, j] = in_gate
                if in_gate:
                    y_matrix[i, j] = y
                    H_matrix[i, j] = H
                    S_matrix[i, j] = S

        # 2. 计算似然函数（关联概率的基础）
        likelihood = np.zeros((self.targetsNum, n_meas + 1))  # 最后一列是"无关联"（杂波）
        for i in range(self.targetsNum):
            # 对每个观测j的似然
            for j in range(n_meas):
                if gate_matrix[i, j]:
                    S = S_matrix[i, j]
                    y = y_matrix[i, j]
                    # 高斯似然：exp(-0.5*y^T S^{-1} y) / sqrt(det(2πS))
                    det_S = np.linalg.det(S)
                    if det_S < 1e-12:
                        likelihood[i, j] = 0
                    else:
                        exponent = -0.5 * y.T @ np.linalg.pinv(S) @ y
                        likelihood[i, j] = np.exp(exponent) / np.sqrt((2 * np.pi) ** 3 * det_S)
                else:
                    likelihood[i, j] = 0
            # "无关联"的似然（假设为常数，与杂波密度相关）
            likelihood[i, n_meas] = 1.0  # 简化：杂波似然为1

        # 3. 简化计算关联概率（假设每个观测最多关联一个目标）
        beta = np.zeros((self.targetsNum, n_meas + 1))  # beta[i][j]：目标i与观测j关联的概率
        for i in range(self.targetsNum):
            # 目标i的所有可能关联（观测j或无关联）
            valid_j = [j for j in range(n_meas) if gate_matrix[i, j]] + [n_meas]
            sum_likelihood = np.sum(likelihood[i, valid_j])
            if sum_likelihood < 1e-12:
                # 无有效关联，概率全给"无关联"
                beta[i, n_meas] = 1.0
            else:
                for j in valid_j:
                    beta[i, j] = likelihood[i, j] / sum_likelihood
        return beta, y_matrix, H_matrix, S_matrix

    def update(self, measurements, beta, y_matrix, H_matrix, S_matrix):
        n_meas = len(measurements)
        for i in range(self.targetsNum):
            # 初始化更新后的状态和协方差（加权平均）
            x_update = self.x[i] * beta[i, n_meas]  # 无关联的权重
            P_update = self.P[i] * beta[i, n_meas]

            # 加权融合所有验证门内的观测
            for j in range(n_meas):
                if beta[i, j] < 1e-12:
                    continue  # 关联概率太小，忽略
                # 卡尔曼增益 K = P_pred @ H.T @ S^{-1}
                H = H_matrix[i, j]
                S = S_matrix[i, j]
                K = self.P[i] @ H.T @ np.linalg.pinv(S)
                # 加权更新状态
                x_update += beta[i, j] * (self.x[i] + K @ y_matrix[i, j])
                # 加权更新协方差
                P_kj = (np.eye(9) - K @ H) @ self.P[i]
                P_update += beta[i, j] * (P_kj + (x_update - (self.x[i] + K @ y_matrix[i, j])) @
                                          (x_update - (self.x[i] + K @ y_matrix[i, j])).T)

            # 更新目标状态和协方差
            self.x[i] = x_update
            self.P[i] = P_update

    def run(self, measurements_sequence):
        n_steps = len(measurements_sequence)
        for k in range(1, n_steps):
            # 1. 预测
            self.predict()
            # 2. 获取当前观测
            measurements = measurements_sequence[k]
            # 3. 计算关联概率
            beta, y_matrix, H_matrix, S_matrix = self.compute_association_probabilities(measurements)
            # 4. 更新
            self.update(measurements, beta, y_matrix, H_matrix, S_matrix)
            # 保存估计结果
            self.x_est[:, k] = self.x
