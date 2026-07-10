import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        """
        DBSCAN算法初始化
        
        参数:
        eps: 邻域半径
        min_samples: 形成簇的最小样本数
        """
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None
        
    def fit(self, X):
        """
        对输入数据进行DBSCAN聚类
        
        参数:
        X: 输入数据，形状为(n_samples, n_features)，其中n_features=3（距离、速度、角度）
        
        返回:
        self: 聚类后的模型
        """
        n_samples = X.shape[0]
        self.labels_ = -1 * np.ones(n_samples, dtype=int)  # 初始化为-1（噪声）
        cluster_id = 0  # 簇ID计数器
        
        # 计算所有点之间的距离矩阵
        distance_matrix = euclidean_distances(X)
        
        for i in range(n_samples):
            if self.labels_[i] != -1:
                continue  # 已经处理过的点跳过
            
            # 查找i点的eps邻域内的所有点
            aa = np.where(distance_matrix[i] <= self.eps)
            neighbors = np.where(distance_matrix[i] <= self.eps)[0]
            
            if len(neighbors) < self.min_samples:
                self.labels_[i] = -1  # 标记为噪声
            else:
                # 形成新簇
                self._expand_cluster(X, i, neighbors, cluster_id, distance_matrix)
                cluster_id += 1
        
        return self
    
    def _expand_cluster(self, X, core_point, neighbors, cluster_id, distance_matrix):
        """
        扩展簇
        
        参数:
        X: 输入数据
        core_point: 核心点索引
        neighbors: 核心点的邻域点索引
        cluster_id: 当前簇ID
        distance_matrix: 距离矩阵
        """
        # 将核心点添加到簇中
        self.labels_[core_point] = cluster_id
        
        # 用于扩展的邻域点列表
        expand_queue = list(neighbors)
        
        while expand_queue:
            current_point = expand_queue.pop(0)
            
            # 如果当前点是噪声点，将其添加到簇中
            if self.labels_[current_point] == -1:
                self.labels_[current_point] = cluster_id
            
            # 如果当前点已经属于其他簇，跳过
            elif self.labels_[current_point] != -1:
                continue
            
            # 查找当前点的eps邻域内的所有点
            current_neighbors = np.where(distance_matrix[current_point] <= self.eps)[0]
            
            # 如果当前点是核心点，将其邻域点添加到扩展队列
            if len(current_neighbors) >= self.min_samples:
                expand_queue.extend(list(current_neighbors))
    
    def get_clusters(self):
        """
        获取聚类结果
        
        返回:
        clusters: 字典，键为簇ID，值为该簇包含的点索引列表
        """
        clusters = {}
        for i, label in enumerate(self.labels_):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(i)
        return clusters

# 辅助函数：数据预处理，特别是角度的处理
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
