import numpy as np
import matplotlib.pyplot as plt

class RadarDFTAngle:
    def __init__(self):
        # 雷达基本参数
        self.fc = 77e9  # 工作频率77GHz
        self.B = 500e6  # 增加信号带宽到500MHz，提高距离分辨率
        self.c = 3e8  # 光速
        self.lambda_ = self.c / self.fc  # 波长
        
        # 天线阵列参数
        self.Nt = 3  # 发送天线数量
        self.Nr = 4  # 接收天线数量
        self.dt = 2 * self.lambda_  # 发送天线间距
        self.dr_nominal = self.lambda_ / 2  # 接收天线名义间距
        self.dr_std = 0.01 * self.lambda_  # 接收天线间距误差标准差
        
        # 虚拟孔径阵列
        self.Nv = self.Nt * self.Nr  # 虚拟阵元数量
        
        # 目标参数
        self.targets = [
            {'range': 100, 'angle': -10, 'velocity': 10, 'RCS': 1},  # 目标1: 距离100m，角度-10度，速度10m/s，RCS1
            {'range': 150, 'angle': 5, 'velocity': -5, 'RCS': 1}     # 目标2: 距离150m，角度5度，速度-5m/s，RCS1
        ]
        
        # 波形参数
        self.fs = 2 * self.B  # 采样频率
        self.Ns = 256  # 按照要求设置为256 chirp samples
        # 调整Ts以增加最大可测距离，确保能覆盖200m以上
        self.Ts = 2.0e-6  # 脉冲宽度2us，最大可测距离约300m
        self.Nc = 128  # 按照要求设置为128 frames for velocity estimation
        self.Tc = 50e-6  # 帧周期50us
        
        # 生成发送波形
        self.chirp = self.generate_lfm()
        
        # 生成天线位置
        self.tx_positions = self.generate_tx_positions()
        self.rx_positions = self.generate_rx_positions()
        self.virtual_positions = self.generate_virtual_positions()
        
        # 角度测量参数
        self.angle_resolution = 0.5  # 角度分辨率（度）
        self.angle_search_range = (-60, 60)  # 角度搜索范围（度）
        self.angle_bins = int((self.angle_search_range[1] - self.angle_search_range[0]) / self.angle_resolution) + 1
        self.angles = np.linspace(self.angle_search_range[0], self.angle_search_range[1], self.angle_bins)
    
    def generate_lfm(self):
        """生成线性调频信号"""
        t = np.linspace(0, self.Ts, self.Ns, endpoint=False)
        k = self.B / self.Ts  # 调频率
        chirp = np.exp(1j * 2 * np.pi * (0.5 * k * t**2))
        return chirp
    
    def generate_tx_positions(self):
        """生成发送天线位置"""
        positions = np.zeros(self.Nt)
        for i in range(self.Nt):
            positions[i] = i * self.dt
        return positions
    
    def generate_rx_positions(self):
        """生成接收天线位置，包含高斯分布随机误差"""
        positions = np.zeros(self.Nr)
        for i in range(self.Nr):
            # 每个阵元的位置包含高斯分布的随机误差
            random_error = np.random.normal(0, self.dr_std)
            positions[i] = i * self.dr_nominal + random_error
        return positions
    
    def generate_virtual_positions(self):
        """生成虚拟孔径阵列位置"""
        positions = np.zeros(self.Nv)
        idx = 0
        for i in range(self.Nt):
            for j in range(self.Nr):
                positions[idx] = self.tx_positions[i] + self.rx_positions[j]
                idx += 1
        return positions
    
    def calculate_steering_vector(self, angle):
        """计算导向矢量"""
        angle_rad = np.radians(angle)
        steering = np.exp(-1j * 2 * np.pi / self.lambda_ * self.virtual_positions * np.sin(angle_rad))
        return steering
    
    def simulate_reception(self):
        """仿真接收信号，考虑每一帧之间目标运动带来的距离变化导致的时延变化"""
        # 初始化接收信号矩阵 (虚拟阵元数 x 帧数 x 采样点数)
        received_signal = np.zeros((self.Nv, self.Nc, self.Ns), dtype=np.complex128)
        
        # 生成时间轴
        t = np.linspace(0, self.Ts, self.Ns, endpoint=False)
        k = self.B / self.Ts  # 调频率
        
        for target in self.targets:
            # 计算目标角度对应的导向矢量
            steering = self.calculate_steering_vector(target['angle'])
            
            for frame_idx in range(self.Nc):
                # 计算当前帧的时间
                t_frame = frame_idx * self.Tc
                
                # 计算当前帧的距离：考虑目标运动
                current_range = target['range'] + target['velocity'] * t_frame
                
                # 计算延迟时间
                delayed = 2 * current_range / self.c
                
                # 生成带有载频和延迟的chirp信号
                chirp = np.exp(1j * (2 * np.pi * (self.fc * (t - delayed) + 0.5 * k * (t - delayed)**2)))
                
                # 为每个虚拟阵元添加接收信号
                for i in range(self.Nv):
                    received_signal[i, frame_idx, :] += target['RCS'] * chirp * steering[i]
        
        return received_signal
    
    def process_range_velocity(self, received_signal):
        """处理接收信号，生成Range-Velocity矩阵，采用加窗和匹配滤波的方法"""
        # 初始化Range-Velocity矩阵 (虚拟阵元数 x 速度维 x 距离维)
        range_velocity = np.zeros((self.Nv, self.Nc, self.Ns), dtype=np.complex128)
        
        # 生成距离维和速度维的窗口函数
        range_window = np.hamming(self.Ns)  # 距离维汉明窗
        velocity_window = np.hamming(self.Nc)  # 速度维汉明窗
        
        # 生成参考chirp信号用于匹配滤波
        t = np.linspace(0, self.Ts, self.Ns, endpoint=False)
        k = self.B / self.Ts  # 调频率
        # 生成无载频的参考chirp信号，用于匹配滤波
        reference_chirp = np.exp(1j * np.pi * k * t**2)
        
        # 对每个虚拟阵元进行处理
        for i in range(self.Nv):
            # 获取当前虚拟阵元的所有帧信号 (帧数 x 采样点数)
            current_virtual_signal = received_signal[i, :, :]
            
            # 1. 对每个帧进行匹配滤波处理
            matched_result = np.zeros_like(current_virtual_signal, dtype=np.complex128)
            
            for frame_idx in range(self.Nc):
                # 获取当前帧信号
                frame_signal = current_virtual_signal[frame_idx, :]
                
                # 匹配滤波：使用FFT实现快速卷积
                frame_fft = np.fft.fft(frame_signal)
                ref_fft = np.fft.fft(reference_chirp)
                matched_fft = frame_fft * np.conj(ref_fft)
                matched_time = np.fft.ifft(matched_fft)
                
                # 应用距离窗口
                matched_result[frame_idx, :] = matched_time * range_window
            
            # 2. 距离FFT：对匹配滤波结果进行FFT，获得距离维信息
            range_fft = np.fft.fftshift(np.fft.fft(matched_result, axis=1))  # 维度：帧数 x 距离维
            
            # 3. 速度FFT：对128帧进行FFT累积
            # 应用速度窗口
            windowed_range_fft = range_fft * velocity_window[:, np.newaxis]
            # 速度FFT
            velocity_fft = np.fft.fft(windowed_range_fft, axis=0)  # 维度：速度维 x 距离维
            
            # 转置为速度维 x 距离维，并存储
            range_velocity[i, :, :] = velocity_fft
        
        # 调整维度顺序为距离维 x 速度维 x 虚拟阵元数，以符合256*128*12的要求
        range_velocity = np.transpose(range_velocity, (2, 1, 0))
        
        return range_velocity
    
    def detect_targets(self, range_velocity):
        """检测目标，同时估计距离、速度和角度，不使用真实目标信息"""
        # 计算距离参数
        max_range = self.c * self.Ts / 2  # 最大可测距离
        range_resolution = max_range / self.Ns  # 距离分辨率
        
        # 计算速度参数
        velocity_resolution = self.lambda_ / (2 * self.Nc * self.Tc)  # 速度分辨率
        max_velocity = self.lambda_ / (4 * self.Tc)  # 最大可测速度
        
        # 1. 合并所有虚拟阵元的信号，取平均值提高信噪比
        rv_avg = np.mean(np.abs(range_velocity), axis=2)
        
        # 2. 基于阈值的目标检测，结合局部最大值
        rows, cols = rv_avg.shape
        
        # 设置检测阈值
        threshold = np.mean(rv_avg) + 3 * np.std(rv_avg)  # 基于均值和标准差的阈值
        
        # 寻找超过阈值的点
        above_threshold = np.where(rv_avg > threshold)
        
        # 如果没有足够的点，降低阈值
        if len(above_threshold[0]) < 2:
            threshold = np.mean(rv_avg) + 2 * np.std(rv_avg)
            above_threshold = np.where(rv_avg > threshold)
        
        # 如果还是没有足够的点，使用局部最大值检测
        if len(above_threshold[0]) < 2:
            from scipy.signal import find_peaks
            
            # 在每一行寻找局部峰值
            all_peaks = []
            for i in range(rows):
                peaks, _ = find_peaks(rv_avg[i, :], prominence=0.1)
                for peak_col in peaks:
                    all_peaks.append((i, peak_col, rv_avg[i, peak_col]))
            
            # 在每一列寻找局部峰值
            for j in range(cols):
                peaks, _ = find_peaks(rv_avg[:, j], prominence=0.1)
                for peak_row in peaks:
                    all_peaks.append((peak_row, j, rv_avg[peak_row, j]))
            
            # 转换为numpy数组以便处理
            if all_peaks:
                all_peaks_np = np.array(all_peaks)
                # 去除重复的坐标
                unique_coords = np.unique(all_peaks_np[:, :2], axis=0)
                # 重新提取对应的幅度
                rv_peaks = [(int(coord[0]), int(coord[1]), rv_avg[int(coord[0]), int(coord[1])]) for coord in unique_coords]
            else:
                # 如果还是没有检测到，使用最强点检测
                max_idx = np.argmax(rv_avg)
                range_idx = max_idx // cols
                velocity_idx = max_idx % cols
                rv_peaks = [(range_idx, velocity_idx, rv_avg[range_idx, velocity_idx])]
        else:
            # 从超过阈值的点中提取坐标和幅度
            rv_peaks = [(int(range_idx), int(velocity_idx), rv_avg[range_idx, velocity_idx]) 
                      for range_idx, velocity_idx in zip(above_threshold[0], above_threshold[1])]
        
        # 对检测到的峰值进行排序，只保留前2个最强的目标
        rv_peaks.sort(key=lambda x: x[2], reverse=True)
        rv_peaks = rv_peaks[:2]  # 只保留前2个目标
        
        # 3. 对每个检测到的峰值进行角度估计
        detected_targets = []
        
        for peak_idx, (range_idx, velocity_idx, amplitude) in enumerate(rv_peaks):
            # 获取所有虚拟阵元在该距离-速度单元的值
            signal_at_target = range_velocity[range_idx, velocity_idx, :]
            
            # 执行角度维FFT
            angle_fft = np.fft.fftshift(np.fft.fft(signal_at_target))
            
            # 生成空间频率网格
            spatial_freqs = np.fft.fftshift(np.fft.fftfreq(self.Nv, d=self.virtual_positions[1]-self.virtual_positions[0]))
            
            # 初始化角度谱
            angle_spectrum = np.zeros(self.angle_bins, dtype=np.complex128)
            
            for i, angle in enumerate(self.angles):
                # 计算当前角度对应的空间频率
                desired_spatial_freq = np.sin(np.radians(angle)) / self.lambda_
                
                # 找到最接近的空间频率索引
                idx = np.argmin(np.abs(spatial_freqs - desired_spatial_freq))
                angle_spectrum[i] = angle_fft[idx]
            
            # 寻找角度谱中的峰值
            angle_amplitude = np.abs(angle_spectrum)
            angle_peak_idx = np.argmax(angle_amplitude)
            estimated_angle = self.angles[angle_peak_idx]
            angle_peak_amplitude = angle_amplitude[angle_peak_idx]
            angle_peak_complex = angle_spectrum[angle_peak_idx]
            
            # 正确计算实际距离和速度
            # 计算距离
            max_range = self.c * self.Ts / 2  # 最大可测距离
            range_resolution = max_range / self.Ns  # 距离分辨率
            measured_range = range_idx * range_resolution
            
            # 计算速度：考虑FFT的对称性和多普勒效应
            # 速度分辨率
            velocity_resolution = self.lambda_ / (2 * self.Nc * self.Tc)
            # 将velocity_idx转换为速度bin，考虑FFT的对称性
            velocity_bin = velocity_idx - self.Nc // 2
            # 计算实际速度
            measured_velocity = velocity_bin * velocity_resolution
            
            # 保存检测结果
            detected_targets.append({
                'detected_idx': peak_idx + 1,
                'measured_range': measured_range,
                'measured_velocity': measured_velocity,
                'measured_angle': estimated_angle,
                'range_idx': range_idx,
                'velocity_idx': velocity_idx,
                'peak_amplitude': amplitude,
                'angle_peak_amplitude': angle_peak_amplitude,
                'angle_peak_complex': angle_peak_complex,
                'angle_spectrum': angle_spectrum
            })
        
        return detected_targets
    
    def validate_results(self, detected_targets):
        """校验检测结果，计算测量误差"""
        # 计算距离和速度的分辨率
        range_resolution = self.c / (2 * self.B)  # 距离分辨率 (m/bin)
        doppler_resolution = 1 / (self.Nc * self.Tc)  # 多普勒分辨率 (Hz/bin)
        
        validation_results = []
        
        # 为每个真实目标找到最接近的检测目标
        for target_idx, true_target in enumerate(self.targets):
            min_error = float('inf')
            best_match = None
            
            for det_target in detected_targets:
                # 计算距离误差
                range_error = abs(det_target['measured_range'] - true_target['range'])
                # 计算速度误差
                velocity_error = abs(det_target['measured_velocity'] - true_target['velocity'])
                # 综合误差
                total_error = range_error + velocity_error
                
                if total_error < min_error:
                    min_error = total_error
                    best_match = det_target
            
            if best_match:
                # 计算角度误差
                angle_error = best_match['measured_angle'] - true_target['angle']
                
                validation_results.append({
                    'target_idx': target_idx + 1,
                    'true_range': true_target['range'],
                    'measured_range': best_match['measured_range'],
                    'range_error': best_match['measured_range'] - true_target['range'],
                    'range_error_abs': abs(best_match['measured_range'] - true_target['range']),
                    'true_velocity': true_target['velocity'],
                    'measured_velocity': best_match['measured_velocity'],
                    'velocity_error': best_match['measured_velocity'] - true_target['velocity'],
                    'velocity_error_abs': abs(best_match['measured_velocity'] - true_target['velocity']),
                    'true_angle': true_target['angle'],
                    'measured_angle': best_match['measured_angle'],
                    'angle_error': angle_error,
                    'angle_error_abs': abs(angle_error),
                    'peak_amplitude': best_match['peak_amplitude'],
                    'angle_peak_amplitude': best_match['angle_peak_amplitude']
                })
        
        return validation_results
    
    def plot_range_velocity_spectrum(self, range_velocity):
        """绘制距离-速度谱图"""
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 合并所有虚拟阵元的信号，取平均值提高信噪比
        rv_avg = np.mean(np.abs(range_velocity), axis=2)
        
        # 计算距离和速度轴
        max_range = self.c * self.Ts / 2  # 最大可测距离
        range_resolution = max_range / self.Ns  # 距离分辨率
        range_axis = np.arange(self.Ns) * range_resolution  # 距离轴
        
        velocity_resolution = self.lambda_ / (2 * self.Nc * self.Tc)  # 速度分辨率
        velocity_axis = np.arange(self.Nc) - self.Nc // 2  # 速度轴（考虑FFT对称性）
        velocity_axis = velocity_axis * velocity_resolution  # 转换为实际速度
        
        # 绘制距离-速度谱
        plt.figure(figsize=(12, 8))
        
        # 使用对数刻度显示幅度
        rv_db = 20 * np.log10(rv_avg + 1e-10)
        
        # 绘制热力图
        im = plt.imshow(rv_db, aspect='auto', cmap='jet', 
                       extent=[velocity_axis[0], velocity_axis[-1], 
                               range_axis[0], range_axis[-1]])
        
        plt.title('距离-速度谱')
        plt.xlabel('速度(m/s)')
        plt.ylabel('距离(m)')
        plt.colorbar(im, label='幅度(dB)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_angle_spectrum(self, detected_targets):
        """绘制角度谱图"""
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 绘制每个目标的角度谱
        plt.figure(figsize=(12, 6))
        
        for i, target_info in enumerate(detected_targets):
            plt.subplot(1, len(detected_targets), i+1)
            angle_amplitude = 20*np.log10(np.abs(target_info['angle_spectrum']) + 1e-10)
            plt.plot(self.angles, angle_amplitude)
            plt.title(f'检测目标{target_info["detected_idx"]}的角度谱')
            plt.xlabel('角度(度)')
            plt.ylabel('幅度(dB)')
            plt.legend(['角度谱'])
            plt.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def run_simulation(self):
        """运行完整仿真"""
        # 生成接收信号
        received_signal = self.simulate_reception()
        
        # 处理测距测速
        range_velocity = self.process_range_velocity(received_signal)
        
        # 绘制距离-速度谱
        self.plot_range_velocity_spectrum(range_velocity)
        
        # 检测目标（距离、速度、角度）
        detected_targets = self.detect_targets(range_velocity)
        
        # 校验检测结果
        validation_results = self.validate_results(detected_targets)
        
        # 绘制角度谱
        self.plot_angle_spectrum(detected_targets)
        
        return received_signal, range_velocity, detected_targets, validation_results

if __name__ == '__main__':
    # 创建雷达仿真实例
    radar = RadarDFTAngle()
    
    # 运行仿真
    received_signal, range_velocity, detected_targets, validation_results = radar.run_simulation()
    
    # 打印目标真实信息
    print("目标真实信息:")
    for i, target in enumerate(radar.targets, 1):
        print(f"目标{i}: 距离={target['range']}m, 角度={target['angle']}°, 速度={target['velocity']}m/s")
    
    # 打印检测结果
    print("\n检测结果:")
    for target_info in detected_targets:
        print(f"\n检测目标 {target_info['detected_idx']}:")
        print(f"  测量距离: {target_info['measured_range']:.2f} m")
        print(f"  测量速度: {target_info['measured_velocity']:.2f} m/s")
        print(f"  测量角度: {target_info['measured_angle']:.2f}°")
    
    # 打印校验结果（误差）
    print("\n误差分析:")
    for result in validation_results:
        print(f"\n目标 {result['target_idx']}:")
        print(f"  距离误差: {result['range_error']:.2f} m (绝对值: {result['range_error_abs']:.2f} m)")
        print(f"  速度误差: {result['velocity_error']:.2f} m/s (绝对值: {result['velocity_error_abs']:.2f} m/s)")
        print(f"  角度误差: {result['angle_error']:.2f}° (绝对值: {result['angle_error_abs']:.2f}°)")
    
    # 计算并打印平均误差
    if validation_results:
        avg_range_error = np.mean([r['range_error_abs'] for r in validation_results])
        avg_velocity_error = np.mean([r['velocity_error_abs'] for r in validation_results])
        avg_angle_error = np.mean([r['angle_error_abs'] for r in validation_results])
        
        print(f"\n平均测量误差:")
        print(f"  平均距离误差: {avg_range_error:.2f} m")
        print(f"  平均速度误差: {avg_velocity_error:.2f} m/s")
        print(f"  平均角度误差: {avg_angle_error:.2f}°")
    
    print("\n仿真完成!")