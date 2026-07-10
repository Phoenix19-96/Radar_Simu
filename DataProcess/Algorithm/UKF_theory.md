# 无迹卡尔曼滤波（Unscented Kalman Filter, UKF）算法文档

## 1. 算法概述

无迹卡尔曼滤波（UKF）是一种非线性滤波算法，用于估计非线性系统的状态。与扩展卡尔曼滤波（EKF）不同，UKF不需要对非线性函数进行线性化，而是通过选择一组**Sigma点**来近似状态的概率分布，然后将这些点通过非线性函数传播，最后通过加权平均得到状态估计和协方差。

### 1.1 UKF的优势

- 不需要计算雅可比矩阵，避免了线性化误差
- 对于强非线性系统具有更高的估计精度
- 保持了卡尔曼滤波的最优性和递推性
- 实现相对简单，计算复杂度与EKF相当

## 2. 状态空间模型

UKF适用于以下形式的非线性状态空间模型：

### 2.1 状态方程

$$
\mathbf{x}_{k} = f(\mathbf{x}_{k-1}, \mathbf{u}_{k-1}, \mathbf{w}_{k-1})
$$

其中：
- $\mathbf{x}_k$ 是 $k$ 时刻的状态向量
- $\mathbf{u}_k$ 是 $k$ 时刻的控制输入
- $\mathbf{w}_k$ 是过程噪声，假设为零均值高斯分布：$\mathbf{w}_k \sim \mathcal{N}(0, \mathbf{Q}_k)$
- $f(\cdot)$ 是非线性状态转移函数

### 2.2 观测方程

$$
\mathbf{z}_{k} = h(\mathbf{x}_{k}, \mathbf{v}_{k})
$$

其中：
- $\mathbf{z}_k$ 是 $k$ 时刻的观测向量
- $\mathbf{v}_k$ 是观测噪声，假设为零均值高斯分布：$\mathbf{v}_k \sim \mathcal{N}(0, \mathbf{R}_k)$
- $h(\cdot)$ 是非线性观测函数

## 3. UKF算法流程

### 3.1 初始化

- 状态估计：$\hat{\mathbf{x}}_{0|0} = E[\mathbf{x}_0]$
- 状态协方差：$\mathbf{P}_{0|0} = E[(\mathbf{x}_0 - \hat{\mathbf{x}}_{0|0})(\mathbf{x}_0 - \hat{\mathbf{x}}_{0|0})^T]$

### 3.2 UKF参数设置

UKF的性能取决于三个参数：

- $\alpha$：比例因子，通常取 $10^{-3}$，用于控制Sigma点的分布范围
- $\beta$：非负权重参数，对于高斯分布，最优值为 $2$
- $\kappa$：次优尺度参数，通常取 $0$

基于以上参数，计算缩放参数 $\lambda$：

$$
\lambda = \alpha^2 (n + \kappa) - n
$$

其中 $n$ 是状态向量的维度。

### 3.3 权重计算

计算均值权重 $W_m$ 和协方差权重 $W_c$：

$$
W_m^{(0)} = \frac{\lambda}{n + \lambda}
$$

$$
W_c^{(0)} = \frac{\lambda}{n + \lambda} + (1 - \alpha^2 + \beta)
$$

$$
W_m^{(i)} = W_c^{(i)} = \frac{1}{2(n + \lambda)}, \quad i = 1, 2, \ldots, 2n
$$

### 3.4 Sigma点生成

对于 $n$ 维状态向量，生成 $2n + 1$ 个Sigma点：

$$
\mathcal{X}_{k-1|k-1}^{(0)} = \hat{\mathbf{x}}_{k-1|k-1}
$$

$$
\mathcal{X}_{k-1|k-1}^{(i)} = \hat{\mathbf{x}}_{k-1|k-1} + (\sqrt{(n + \lambda)\mathbf{P}_{k-1|k-1}})_i, \quad i = 1, 2, \ldots, n
$$

$$
\mathcal{X}_{k-1|k-1}^{(i+n)} = \hat{\mathbf{x}}_{k-1|k-1} - (\sqrt{(n + \lambda)\mathbf{P}_{k-1|k-1}})_i, \quad i = 1, 2, \ldots, n
$$

其中 $(\sqrt{\mathbf{M}})_i$ 表示矩阵 $\mathbf{M}$ 的第 $i$ 列平方根。

### 3.5 预测步骤

1. **传播Sigma点**：

   $$
   \mathcal{X}_{k|k-1}^{(i)} = f(\mathcal{X}_{k-1|k-1}^{(i)}, \mathbf{u}_{k-1}, 0), \quad i = 0, 1, \ldots, 2n
   $$

2. **预测状态均值**：

   $$
   \hat{\mathbf{x}}_{k|k-1} = \sum_{i=0}^{2n} W_m^{(i)} \mathcal{X}_{k|k-1}^{(i)}
   $$

3. **预测状态协方差**：

   $$
   \mathbf{P}_{k|k-1} = \sum_{i=0}^{2n} W_c^{(i)} (\mathcal{X}_{k|k-1}^{(i)} - \hat{\mathbf{x}}_{k|k-1})(\mathcal{X}_{k|k-1}^{(i)} - \hat{\mathbf{x}}_{k|k-1})^T + \mathbf{Q}_k
   $$

### 3.6 更新步骤

1. **将预测的Sigma点转换到观测空间**：

   $$
   \mathcal{Z}_{k|k-1}^{(i)} = h(\mathcal{X}_{k|k-1}^{(i)}, 0), \quad i = 0, 1, \ldots, 2n
   $$

2. **预测观测均值**：

   $$
   \hat{\mathbf{z}}_{k|k-1} = \sum_{i=0}^{2n} W_m^{(i)} \mathcal{Z}_{k|k-1}^{(i)}
   $$

3. **预测观测协方差**：

   $$
   \mathbf{P}_{zz,k} = \sum_{i=0}^{2n} W_c^{(i)} (\mathcal{Z}_{k|k-1}^{(i)} - \hat{\mathbf{z}}_{k|k-1})(\mathcal{Z}_{k|k-1}^{(i)} - \hat{\mathbf{z}}_{k|k-1})^T + \mathbf{R}_k
   $$

4. **计算交叉协方差**：

   $$
   \mathbf{P}_{xz,k} = \sum_{i=0}^{2n} W_c^{(i)} (\mathcal{X}_{k|k-1}^{(i)} - \hat{\mathbf{x}}_{k|k-1})(\mathcal{Z}_{k|k-1}^{(i)} - \hat{\mathbf{z}}_{k|k-1})^T
   $$

5. **计算卡尔曼增益**：

   $$
   \mathbf{K}_k = \mathbf{P}_{xz,k} \mathbf{P}_{zz,k}^{-1}
   $$

6. **更新状态估计**：

   $$
   \hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k (\mathbf{z}_k - \hat{\mathbf{z}}_{k|k-1})
   $$

7. **更新协方差估计**：

   $$
   \mathbf{P}_{k|k} = \mathbf{P}_{k|k-1} - \mathbf{K}_k \mathbf{P}_{zz,k} \mathbf{K}_k^T
   $$

## 4. 关键公式推导

### 4.1 Sigma点生成的原理

UKF的核心思想是通过一组确定性的Sigma点来近似状态的概率分布。这些Sigma点的选择遵循以下原则：

1. **均值保持**：Sigma点的加权平均等于状态均值
2. **协方差保持**：Sigma点的加权协方差等于状态协方差
3. **高阶矩近似**：尽可能多地捕获状态分布的高阶矩信息

对于高斯分布，选择 $2n + 1$ 个Sigma点可以精确捕获到均值和协方差，并且能够近似到三阶矩。

### 4.2 权重设计的推导

权重设计的目标是使得Sigma点的加权平均和协方差能够准确近似状态分布。对于高斯分布，最优权重设计如下：

- 对于均值权重，所有Sigma点的权重之和为1
- 对于协方差权重，除了考虑Sigma点与均值的偏差外，还需要考虑分布的高阶矩

参数 $\beta$ 用于调整高阶矩的权重，对于高斯分布，$\beta=2$ 是最优选择。参数 $\alpha$ 用于控制Sigma点的分布范围，较小的 $\alpha$ 会使Sigma点更集中在均值附近。

### 4.3 非线性函数的传播

UKF通过直接将Sigma点代入非线性函数来传播状态分布，而不需要像EKF那样对非线性函数进行线性化。这种方法避免了线性化误差，对于强非线性系统具有更高的估计精度。

## 5. 实现细节（基于UKF.py）

### 5.1 状态空间模型

在UKF.py中，实现了3D变加速模型，状态向量为：

$$
\mathbf{x} = [x, y, z, v_x, v_y, v_z, a_x, a_y, a_z]^T
$$

状态转移矩阵 $\mathbf{F}$ 为：

$$
\mathbf{F} = \begin{bmatrix}
1 & 0 & 0 & dt & 0 & 0 & \frac{dt^2}{2} & 0 & 0 \\
0 & 1 & 0 & 0 & dt & 0 & 0 & \frac{dt^2}{2} & 0 \\
0 & 0 & 1 & 0 & 0 & dt & 0 & 0 & \frac{dt^2}{2} \\
0 & 0 & 0 & 1 & 0 & 0 & dt & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & 0 & 0 & dt & 0 \\
0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 & dt \\
0 & 0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 \\
\end{bmatrix}
$$

观测向量为距离、方位角和俯仰角：

$$
\mathbf{z} = [r, \theta, \phi]^T
$$

观测函数 $h(\mathbf{x})$ 为：

$$
h(\mathbf{x}) = \begin{bmatrix}
\sqrt{x^2 + y^2 + z^2} \\
\arctan2(y, x) \\
\arctan2(z, \sqrt{x^2 + y^2})
\end{bmatrix}
$$

### 5.2 Sigma点生成实现

在UKF.py中，使用Cholesky分解来生成Sigma点：

```python
def generate_sigma_points(x, P, lambda_, n_x):
    sigma_points = np.zeros((2 * n_x + 1, n_x))
    sigma_points[0] = x
    
    # 计算平方根矩阵
    sqrt_P = np.linalg.cholesky((n_x + lambda_) * P)
    
    for i in range(n_x):
        sigma_points[i + 1] = x + sqrt_P[:, i]
        sigma_points[i + 1 + n_x] = x - sqrt_P[:, i]
    
    return sigma_points
```

### 5.3 预测步骤实现

```python
# 生成Sigma点
sigma_pts = generate_sigma_points(x_prev, P_prev, lambda_, n_x)

# 预测Sigma点
sigma_pts_pred = np.zeros_like(sigma_pts)
for i in range(2 * n_x + 1):
    sigma_pts_pred[i] = F @ sigma_pts[i].T

# 计算预测状态和协方差
x_pred = np.sum(Wm[:, np.newaxis] * sigma_pts_pred, axis=0)

P_pred = np.zeros((n_x, n_x))
for i in range(2 * n_x + 1):
    diff = sigma_pts_pred[i] - x_pred
    P_pred += Wc[i] * np.outer(diff, diff)
P_pred += Q
```

### 5.4 更新步骤实现

```python
# 转换Sigma点到观测空间
sigma_pts_obs = np.zeros((2 * n_x + 1, n_z))
for i in range(2 * n_x + 1):
    px_p, py_p, pz_p = sigma_pts_pred[i, 0], sigma_pts_pred[i, 1], sigma_pts_pred[i, 2]
    r_pred = np.sqrt(px_p ** 2 + py_p ** 2 + pz_p ** 2)
    theta_pred = np.arctan2(py_p, px_p)
    phi_pred = np.arctan2(pz_p, np.sqrt(px_p ** 2 + py_p ** 2))
    sigma_pts_obs[i] = np.array([r_pred, theta_pred, phi_pred])

# 计算观测预测和协方差
z_pred = np.sum(Wm[:, np.newaxis] * sigma_pts_obs, axis=0)

P_zz = np.zeros((n_z, n_z))
for i in range(2 * n_x + 1):
    diff_obs = sigma_pts_obs[i] - z_pred
    # 处理角度周期性
    diff_obs[1] = (diff_obs[1] + np.pi) % (2 * np.pi) - np.pi
    diff_obs[2] = np.clip(diff_obs[2], -np.pi / 2, np.pi / 2)
    P_zz += Wc[i] * np.outer(diff_obs, diff_obs)
P_zz += R

# 计算交叉协方差
P_xz = np.zeros((n_x, n_z))
for i in range(2 * n_x + 1):
    diff_x = sigma_pts_pred[i] - x_pred
    diff_obs = sigma_pts_obs[i] - z_pred
    # 处理角度周期性
    diff_obs[1] = (diff_obs[1] + np.pi) % (2 * np.pi) - np.pi
    diff_obs[2] = np.clip(diff_obs[2], -np.pi / 2, np.pi / 2)
    P_xz += Wc[i] * np.outer(diff_x, diff_obs)

# 卡尔曼增益
K = P_xz @ np.linalg.pinv(P_zz)

# 残差计算
y = z[k] - z_pred
y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi  # 方位角归一化到[-π, π]
y[2] = np.clip(y[2], -np.pi / 2, np.pi / 2)  # 仰角限制在[-π/2, π/2]

# 更新状态估计
x_update = x_pred + K @ y.T

# 更新协方差矩阵
P_update = P_pred - K @ P_zz @ K.T
```

## 6. 算法性能与应用

### 6.1 UKF的优势

- **高精度**：对于强非线性系统，UKF的估计精度通常高于EKF
- **无需线性化**：避免了线性化误差，适合处理复杂非线性系统
- **易于实现**：不需要计算雅可比矩阵，实现相对简单
- **适用于非高斯分布**：通过调整权重，可以处理非高斯分布的状态

### 6.2 UKF的局限性

- **计算复杂度**：计算量与EKF相当，对于高维系统可能较为耗时
- **参数敏感性**：算法性能对参数 $\alpha, \beta, \kappa$ 较为敏感
- **存储需求**：需要存储 $2n + 1$ 个Sigma点，对于高维系统存储需求较大

### 6.3 应用场景

UKF广泛应用于以下领域：

- **目标跟踪**：如雷达、声纳目标跟踪
- **导航与定位**：如GPS/INS组合导航
- **机器人技术**：如机器人状态估计和SLAM
- **航空航天**：如飞行器姿态估计
- **金融工程**：如期权定价和风险管理

## 7. UKF与EKF的比较

| 特性 | UKF | EKF |
|------|-----|-----|
| 非线性处理方式 | 无迹变换 | 线性化（雅可比矩阵） |
| 估计精度 | 高 | 中（对于强非线性系统较低） |
| 计算复杂度 | $O(n^3)$ | $O(n^3)$ |
| 实现难度 | 中（无需计算雅可比） | 高（需要推导和计算雅可比） |
| 对系统模型的要求 | 只需要知道非线性函数 | 需要知道非线性函数及其导数 |
| 适用系统 | 线性和非线性系统 | 主要适用于弱非线性系统 |

## 8. 总结

无迹卡尔曼滤波是一种强大的非线性滤波算法，通过无迹变换来近似非线性函数的概率分布，避免了线性化误差。UKF具有高精度、易于实现等优点，适用于各种非线性系统的状态估计问题。

在实际应用中，UKF的性能取决于参数选择和状态空间模型的准确性。合理调整参数 $\alpha, \beta, \kappa$ 可以提高算法的估计精度和稳定性。

UKF的实现相对简单，不需要复杂的数学推导，适合工程应用。通过与其他滤波算法（如EKF、粒子滤波）的比较和融合，可以进一步提高状态估计的性能。

## 参考文献

1. Julier, S. J., & Uhlmann, J. K. (1997). A new extension of the Kalman filter to nonlinear systems. In Signal Processing, Sensor Fusion, and Target Recognition VI (Vol. 3068, pp. 182-193). International Society for Optics and Photonics.
2. Julier, S. J., & Uhlmann, J. K. (2004). Unscented filtering and nonlinear estimation. Proceedings of the IEEE, 92(3), 401-422.
3. Wan, E. A., & Van Der Merwe, R. (2000). The unscented Kalman filter for nonlinear estimation. In Proceedings of the IEEE 2000 Adaptive Systems for Signal Processing, Communications, and Control Symposium (AS-SPCC) (pp. 153-158). IEEE.
4. Simon, D. (2006). Optimal state estimation: Kalman, H infinity, and nonlinear approaches. John Wiley & Sons.
