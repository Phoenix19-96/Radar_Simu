import numpy as np
from matplotlib import pyplot as plt
from Algorithm import DBSCAN

# -------------------------- 测试目标数据生成 --------------------------
def generate_test_data(n_targets=3, n_samples_per_target=50, noise_level=0.1):
    """
    生成测试目标数据
    
    参数:
    n_targets: 目标数量
    n_samples_per_target: 每个目标的样本数
    noise_level: 噪声水平
    
    返回:
    data: 生成的数据，形状为(n_samples, 3)，其中列分别为距离、速度、角度
    true_labels: 真实的目标标签
    """
    # 初始化目标参数
    targets = []
    for i in range(n_targets):
        # 随机生成目标的距离、速度、角度
        distance = np.random.uniform(100, 1000)  # 距离：100-1000 m
        velocity = np.random.uniform(-50, 50)     # 速度：-50-50 m/s
        angle = np.random.uniform(-np.pi, np.pi)  # 角度：-π到π rad
        targets.append([distance, velocity, angle])
    
    # 生成样本数据
    n_samples = n_targets * n_samples_per_target
    data = np.zeros((n_samples, 3))
    true_labels = np.zeros(n_samples, dtype=int)
    
    for i in range(n_samples):
        target_idx = i // n_samples_per_target
        target = targets[target_idx]
        
        # 生成带噪声的样本
        data[i, 0] = target[0] + np.random.normal(0, noise_level * target[0])  # 距离噪声
        data[i, 1] = target[1] + np.random.normal(0, noise_level * 10)         # 速度噪声
        data[i, 2] = target[2] + np.random.normal(0, noise_level * 0.5)        # 角度噪声
        
        true_labels[i] = target_idx
    
    return data, true_labels

# -------------------------- 数据预处理 --------------------------
def preprocess_data(data):
    """
    预处理输入数据，特别是角度的处理
    
    参数:
    data: 输入数据，形状为(n_samples, 3)，其中第三列为角度（弧度）
    
    返回:
    processed_data: 预处理后的数据
    """
    processed_data = np.copy(data)
    
    # 角度归一化到[-π, π]
    processed_data[:, 2] = (processed_data[:, 2] + np.pi) % (2 * np.pi) - np.pi
    
    return processed_data

# -------------------------- 特征归一化 --------------------------
def normalize_features(data):
    """
    对特征进行归一化处理
    
    参数:
    data: 输入数据，形状为(n_samples, 3)
    
    返回:
    normalized_data: 归一化后的数据
    means: 各特征的均值
    stds: 各特征的标准差
    """
    means = np.mean(data, axis=0)
    stds = np.std(data, axis=0)
    normalized_data = (data - means) / stds
    return normalized_data, means, stds

# -------------------------- 主测试函数 --------------------------
def main():
    # 生成测试数据
    print("生成测试数据...")
    data, true_labels = generate_test_data(n_targets=3, n_samples_per_target=50, noise_level=0.1)
    
    # 数据预处理
    print("数据预处理...")
    processed_data = preprocess_data(data)
    
    # 特征归一化
    print("特征归一化...")
    normalized_data, means, stds = normalize_features(processed_data)
    
    # DBSCAN聚类
    print("DBSCAN聚类...")
    dbscan = DBSCAN.DBSCAN(eps=0.5, min_samples=5)
    dbscan.fit(normalized_data)
    clusters = dbscan.get_clusters()
    
    # 打印聚类结果
    print("\n聚类结果：")
    for cluster_id, indices in clusters.items():
        if cluster_id == -1:
            print(f"噪声点数量: {len(indices)}")
        else:
            print(f"簇 {cluster_id} 包含 {len(indices)} 个样本")
    
    # 可视化聚类结果
    print("\n可视化聚类结果...")
    visualize_results(data, dbscan.labels_)
    
    print("\n测试完成！")

# -------------------------- 结果可视化 --------------------------
def visualize_results(data, labels):
    """
    可视化聚类结果
    
    参数:
    data: 原始数据，形状为(n_samples, 3)
    labels: 聚类标签
    """
    # 获取唯一的簇标签
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    # 生成颜色映射
    colors = plt.cm.rainbow(np.linspace(0, 1, n_clusters))
    
    # 创建3D散点图
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制每个簇的点
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:
            # 噪声点用黑色表示
            ax.scatter(data[mask, 0], data[mask, 1], data[mask, 2], 
                      c='black', marker='x', label='Noise')
        else:
            # 其他簇用不同颜色表示
            ax.scatter(data[mask, 0], data[mask, 1], data[mask, 2], 
                      c=colors[i], marker='o', label=f'Cluster {label}')
    
    # 设置坐标轴标签
    ax.set_xlabel('距离 (m)')
    ax.set_ylabel('速度 (m/s)')
    ax.set_zlabel('角度 (rad)')
    
    # 添加图例
    ax.legend()
    
    # 设置标题
    ax.set_title('DBSCAN聚类结果')
    
    # 显示图形
    plt.tight_layout()
    plt.show()

# -------------------------- 运行测试 --------------------------
if __name__ == "__main__":
    main()
