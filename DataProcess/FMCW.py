import numpy as np
from matplotlib import pyplot as plt


fc = 76.1e9
Bw = 30e6
N = 2048
Fs = 65e6
T = N/Fs
n = np.linspace(0,N-1,N)*T/N
st = np.empty(N,dtype=complex)
f = np.arange(-Fs/2,Fs/2,Fs/N)+fc
idx = 0
for t in n:
    k = Bw/32e-6
    st[idx] = np.exp(1j*(2*np.pi*fc*t+np.pi*k*t**2))
    # st[idx] = np.cos(2 * np.pi * fc * t + np.pi * k * t ** 2)
    idx+=1

# plt.figure()
# plt.subplot(211)
# plt.plot(abs(st))
# plt.subplot(212)
# plt.plot(np.angle(st))
# plt.show()

# sf = np.fft.fft(st)
sf = np.fft.fftshift(np.fft.fft(st))

plt.figure()
plt.plot(f,abs(sf))
plt.show()


aa = 0
#连续波


