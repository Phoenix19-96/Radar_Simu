import numpy as np
import matplotlib.pyplot as plt
from Config.SysConfig import SysConfig


def calculate_steering_vector(syscfg, angle):
    """计算导向矢量"""
    angle_rad = np.radians(angle)
    steer_vec = np.exp(1j * 2 * np.pi / syscfg.lambda_ * syscfg.virtual_positions * np.sin(angle_rad))
    return steer_vec

def plot_rvmap_received_signal(syscfg,received_signal):
    """绘制接收信号的rv谱"""
    num_rx_antennas = syscfg.Nrx
    fig, axes = plt.subplots(1, num_rx_antennas, figsize=(15, 5))
    fig.suptitle('RV Spectrum for All Receive Antennas', fontsize=16)

    for rx_idx in range(num_rx_antennas):
        im = axes[rx_idx].imshow(
            20 * np.log10(abs(received_signal[:, :, rx_idx]) / np.max(abs(received_signal[:, :, rx_idx]))), \
            aspect='auto', cmap='jet', origin='lower',
            extent=[-syscfg.max_velocity, syscfg.max_velocity, 0, syscfg.max_range])
        axes[rx_idx].set_title(f'Receive Antenna {rx_idx + 1}')
        axes[rx_idx].set_xlabel('Velocity (m/s)')
        axes[rx_idx].set_ylabel('Range (m)')
        plt.colorbar(im, ax=axes[rx_idx])

    plt.tight_layout()
    plt.show()
def plot_rvmap_received_signal_ddma(syscfg,received_signal_deddma):
    """绘制接收信号解DDMA之后的rv谱"""
    num_virtual_antennas = syscfg.Nvirtual
    # Calculate subplot grid layout, e.g., 4 columns
    cols = 1
    rows = (num_virtual_antennas + cols - 1) // cols
    fig, axes = plt.subplots(4, 4, figsize=(15, 5*4))
    fig.suptitle('RV Spectrum for All Virtual Antennas After DDMA Demodulation', fontsize=16)
    # Convert axes to 1D array for indexing
    axes = axes.ravel()
    for virt_idx in range(syscfg.Nvirtual):
        im = axes[virt_idx].imshow(20*np.log10(abs(received_signal_deddma[:,:,virt_idx])/np.max(abs(received_signal_deddma[:,:,virt_idx]))),\
                                   aspect='auto', cmap='jet', origin='lower',extent=[0, syscfg.max_velocity_subband, 0, syscfg.max_range])
        axes[virt_idx].set_title(f'Virtual Antenna {virt_idx+1}')
        axes[virt_idx].set_xlabel('Velocity (m/s)')
        axes[virt_idx].set_ylabel('Range (m)')
        plt.colorbar(im, ax=axes[virt_idx])
    # Hide unused subplots
    for idx in range(num_virtual_antennas, len(axes)):
        axes[idx].set_visible(False)
    plt.tight_layout()
    plt.show()


def os_cfar_1d(spectrum,n_ref,n_guard,k,p_fa):
    """一维os_cfar检测算法"""
    # 1. 验证输入参数有效性
    if len(spectrum.shape) != 1:
        raise ValueError("输入spectrum必须为一维numpy数组")
    if n_ref < 2 or n_guard < 0 or k < 1 or k > n_ref:
        raise ValueError("参数异常：n_ref≥2，n_guard≥0，1≤k≤n_ref")
    if p_fa <= 0 or p_fa >= 1:
        raise ValueError("虚警概率p_fa必须在(0,1)区间内")

    # 2. 计算窗口各部分长度（对称窗口）
    n_ref_left = n_ref // 2
    n_ref_right = n_ref - n_ref_left  # 保证总参考单元数为n_ref
    n_guard_left = n_guard // 2
    n_guard_right = n_guard - n_guard_left  # 保证总保护单元数为n_guard
    # cfar_window_len = n_ref_left + n_guard_left + 1 + n_guard_right + n_ref_right

    # 3. 初始化检测结果和门限值数组
    signal_len = len(spectrum)
    detection_result = []
    threshold = np.zeros(signal_len)

    # 4. 计算OS-CFAR门限系数α
    alpha = (p_fa ** (-1 / n_ref) - 1) * (k / (n_ref - k + 1))

    # 5. 滑动窗口遍历所有检测单元（边界部分参考单元不足，不检测或补零）
    for i in range(signal_len):
        # 确定窗口左右边界
        window_left = i - n_ref_left - n_guard_left
        window_right = i + n_ref_right + n_guard_right

        # 边界处理：当窗口超出信号范围时，参考单元补0
        if window_left < 0 or window_right >=signal_len:
            threshold[i] = 0
            continue

        # 提取窗内所有的数据
        window_data = spectrum[window_left:window_right+1]
        # 分离参考单元、保护单元、检测单元：排除保护单元和当前检测单元
        # 左侧参考单元：window_data[0:n_ref_left]
        # 左侧保护单元：window_data[n_ref_left:n_ref_left+n_guard_left]
        # 检测单元：window_data[n_ref_left+n_guard_left]（即spectrum[i]）
        # 右侧保护单元：window_data[n_ref_left+n_guard_left+1 : n_ref_left+n_guard_left+1+n_guard_right]
        # 右侧参考单元：window_data[n_ref_left+n_guard_left+1+n_guard_right : ]


        aa = window_data[:n_ref_left]
        bb = window_data[n_ref_left + n_guard_left +1 + n_guard_right:]
        ref_cells = np.concatenate([
            window_data[:n_ref_left],
            window_data[n_ref_left + n_guard_left +1 + n_guard_right:]
        ])

        # 6. 参考单元排序（升序），选取第k个有序统计量（索引为k-1，因为Python索引从0开始）
        ref_cells_sorted = np.sort(ref_cells)
        os_statistic = ref_cells_sorted[k-1]  # 第k个元素（升序排列）

        #7. 计算检测门限
        threshold[i] = alpha * os_statistic

        # 8. 目标检测判断
        if spectrum[i] > threshold[i]:
            detection_result.append(i)

    return detection_result



def run_simulation():
    """运行完整仿真"""
    TargetList = [
        {'range':150,'azimth':20,'velocity':3,'RCS':1},
        {'range':100,'azimth':10,'velocity':2,'RCS':1}
    ]
    syscfg = SysConfig(0.5,0.5)

    print("System Config Information:")
    print(f"\n max_range:{syscfg.max_range}")
    print(f"\n max_velocity:{syscfg.max_velocity}")
    print(f"\n rstep_bin:{syscfg.rstep_bin}")
    print(f"\n vstep_bin:{syscfg.vstep_bin}")

    # 初始化接收信号矩阵 (采样点数,帧数,接收阵元个数)
    received_signal = np.empty((syscfg.Ns,syscfg.Nc,syscfg.Nrx),dtype=complex)
    t = np.linspace(-syscfg.Ts/2,syscfg.Ts/2,syscfg.Ns)
    k = syscfg.BandWidth/syscfg.Ts
    pilot = np.exp(1j * (2 * np.pi * (syscfg.fc*t+ 0.5 * k * t ** 2) ))

    # DDM模式下，每个接收天线收到来自4个发射天线的发送数据,接收数据是4根发天线的叠加
    for rxantIdx in range(syscfg.Nrx):
        # 生成每根发天线的数据
        for txantIdx in range(syscfg.Ntx):
            # 对目标进行遍历
            for target in TargetList:
                steer_vec = calculate_steering_vector(syscfg,target['azimth'])
                # 计算各帧的信号，DDM需要根据不同天线在不同帧上补偿不同的发射相位值
                for frame_idx in range(syscfg.Nc):
                    # 计算补偿的相位值
                    phaseshift = syscfg.txphaseshift[txantIdx] * frame_idx
                    # 计算当前帧的时间
                    t_frame = frame_idx * syscfg.Tc
                    # 计算当前帧的距离：考虑目标运动
                    current_range = target['range'] - target['velocity'] * t_frame
                    # 计算延迟时间
                    delayed = 2 * current_range / syscfg.c
                    # 生成带有载频，延迟和发射移位的chirp信号
                    chirp = np.exp(1j * (2 * np.pi * (syscfg.fc * (t - delayed) + 0.5 * k * (t - delayed) ** 2)+phaseshift+np.pi/7*2))
                    received_signal[:,frame_idx,rxantIdx] += target['RCS'] * chirp * steer_vec[rxantIdx + syscfg.Nrx*txantIdx]
                    # received_signal[:, frame_idx, rxantIdx] += target['RCS'] * chirp

    # 对于接收到的信号整体加噪声
    for rxantIdx in range(syscfg.Nrx):
        for frame_idx in range(syscfg.Nc):
            # 通过系统snr添加噪声
            tmpsignal = received_signal[:,frame_idx,rxantIdx]
            signal_power = np.mean(abs(tmpsignal)**2)
            noise_power = signal_power / (10**(syscfg.snr_dB/10))
            noise = np.random.normal(0,np.sqrt(noise_power),syscfg.Ns) + 1j*np.random.normal(0,np.sqrt(noise_power),syscfg.Ns)
            tmpsignal += noise
            # 添加噪声后，采用导频相关的方式计算r谱
            received_signal[:,frame_idx,rxantIdx] = np.fft.ifft(np.fft.fft(tmpsignal) * np.conjugate(np.fft.fft(pilot))*np.hamming(syscfg.Ns))
    # 多普勒维FFT
    for rxantIdx in range(syscfg.Nrx):
        for chirp_idx in range(syscfg.Ns):
            received_signal[chirp_idx,:,rxantIdx] = np.fft.fftshift(np.fft.fft(received_signal[chirp_idx,:,rxantIdx]))
            # received_signal[chirp_idx, :, rxantIdx] = np.fft.fft(received_signal[chirp_idx, :, rxantIdx])
    # 绘制所有接收天线的RV谱
    # plot_rvmap_received_signal(syscfg, received_signal)
    received_signal_deddma = np.empty((syscfg.Ns,syscfg.Ncddm,syscfg.Nvirtual),dtype=complex)
    # DDMA解调
    for rxantIdx in range(syscfg.Nrx):
        for frame_idx in range(syscfg.Ncddm):
            s = np.zeros(syscfg.ddmsubband)
            # 计算s1,s2,...,s6
            for subband_idx in range(syscfg.ddmsubband):
                s[subband_idx] = np.sum(np.abs(received_signal[:,frame_idx+subband_idx*syscfg.Ncddm,rxantIdx]))
            # 计算z1,z2,...,z6
            z1 = s[0] + s[1] + s[2] + s[3]
            z2 = s[1] + s[2] + s[3] + s[4]
            z3 = s[2] + s[3] + s[4] + s[5]
            z4 = s[3] + s[4] + s[5] + s[0]
            z5 = s[4] + s[5] + s[0] + s[1]
            z6 = s[5] + s[0] + s[1] + s[2]
            z = np.array([z1,z2,z3,z4,z5,z6])
            zidx = np.argmax(z)
            for txantIdx in range(syscfg.Ntx):
                subbandIndex = np.mod(zidx+txantIdx,6)
                received_signal_deddma[:,frame_idx,rxantIdx+syscfg.Nrx*txantIdx] = received_signal[:,frame_idx+subbandIndex*syscfg.Ncddm,rxantIdx]
    # 绘制DDMA解调之后所有虚拟天线上的RV谱
    plot_rvmap_received_signal_ddma(syscfg, received_signal_deddma)

    received_signal_deddma_cfar = np.empty((syscfg.Ns,syscfg.Ncddm,syscfg.Nanglebin),dtype=complex)
    detect_result = []
    # 遍历每个rangeBin，在角度维做补零FFT
    for range_idx in range(syscfg.Ns):
        #每个range_bin上，先在天线域做FFT，变换到角度维
        cfardataTmp = np.fft.fftshift(np.fft.fft(received_signal_deddma[range_idx,:,:],syscfg.Nanglebin,axis = 1),axes = 1)
        received_signal_deddma_cfar[range_idx,:,:] = cfardataTmp
        detect_resultTmp = {}
        for angle_idx in range(syscfg.Nanglebin):
            # 对于每个angle_bin,在Doppler维做一维cfar，结果保存在detect_resultTmp中
            detect_resultTmp[angle_idx] = os_cfar_1d(received_signal_deddma_cfar[range_idx,:,angle_idx],16,4,12,1e-5)

        #Local Maxima进行2D筛选
        for angle_idx in range(syscfg.Nanglebin):
            for doppler_idx in detect_resultTmp[angle_idx]:
                # 剔除角度维边界和doppler维边界
                if (angle_idx > 0 and angle_idx < syscfg.Nanglebin-1)and(doppler_idx>0 and doppler_idx<syscfg.Ncddm-1):
                    # 判断当前点的能量是否大于2D平面上下左右4个bin的能量
                    if (abs(cfardataTmp[doppler_idx,angle_idx]) > abs(cfardataTmp[doppler_idx-1,angle_idx]) and abs(cfardataTmp[doppler_idx,angle_idx]) > abs(cfardataTmp[doppler_idx+1,angle_idx])) \
                        and (abs(cfardataTmp[doppler_idx, angle_idx]) > abs(cfardataTmp[doppler_idx, angle_idx-1]) and abs(cfardataTmp[doppler_idx,angle_idx]) > abs(cfardataTmp[doppler_idx,angle_idx+1])):
                        detect_result.append([range_idx,doppler_idx,angle_idx])


    print(f"\nDetected TargetNum = {len(detect_result)}")




    aa = 0



    # plt.figure()
    # plt.imshow(20 * np.log10(
    #     abs(received_signal_deddma_cfar[164, :, :]) / np.max(abs(received_signal_deddma_cfar[163, :, :]))), \
    #                       aspect='auto', cmap='jet', origin='lower',extent=[-90,90,0,syscfg.max_velocity_subband ])
    # plt.show()

if __name__ == '__main__':
    run_simulation()

    print("Running Finished!")