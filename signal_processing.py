import matplotlib.pyplot as plt
import numpy as np
import math

# Цветовая тема
plt.rcParams.update({
    'axes.facecolor': '#1e1e1e',
    'figure.facecolor': '#1e1e1e',
    'text.color': 'white',
    'axes.labelcolor': 'white',
    'xtick.color': 'white',
    'ytick.color': 'white',
    'grid.color': "#747474",
    'font.size': 9,
    'savefig.facecolor': '#1e1e1e',
})

def apply_dark_theme(fig):
    fig.canvas.get_tk_widget().configure(bg='#1e1e1e')
    fig.canvas.manager.window.configure(bg='#1e1e1e')

_original_figure = plt.figure

def figure(*args, **kwargs):
    fig = _original_figure(*args, **kwargs)
    apply_dark_theme(fig)
    return fig

plt.figure = figure

def sin_generator(frequency:float, seconds:float = 1, fs:float = 1000, phase:float = 0):
    num_samples = int(seconds * fs)
    t = np.linspace(0, seconds, num_samples, endpoint=False)
    return np.sin(2 * np.pi * frequency * t + phase)

def edge_crop(signal, frequency: float, fs: float = 3000, cut:int = 4):
    period = fs / frequency
    num_periods = int((len(signal) - 2 * cut * period) // period)
    if num_periods % 2 != 0:
        num_periods -= 1
    crop_samples = int(num_periods * period)
    start = int(cut * period)
    s = signal[start : start + crop_samples]
    return s

def fir_lpf_blackman_harris(L: int = 21, f_c: float = 0.25):
    m = L - 1
    n = np.arange(L)
    x = n - m / 2.0

    h = np.zeros(L)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = np.sin(2 * np.pi * f_c * x) / (np.pi * x)
    h[x == 0] = 2 * f_c

    window = (0.35875 
              - 0.48829 * np.cos(2 * np.pi * n / m) 
              + 0.14128 * np.cos(4 * np.pi * n / m) 
              - 0.01168 * np.cos(6 * np.pi * n / m))
    
    h = h * window
    return h

def interpolate(sin_signal, target_f, fs:float = 1000):
    up_coef = 3
    new_fs = fs * up_coef
    h_len = 101
    cutoff =  0.5 / up_coef # target_f / fs / up_coef

    upsampled = np.zeros(len(sin_signal) * up_coef)
    upsampled[::up_coef] = sin_signal

    show("Upsampled time", edge_crop(upsampled, target_f, new_fs))
    spectrum("Upsampled", edge_crop(upsampled, target_f, new_fs, 6), new_fs)
    h = fir_lpf_blackman_harris(h_len, cutoff)
    h *= up_coef / np.sum(h)
    show("H", h, is_time=False)
    spectrum("H Spectrum", h, new_fs)

    return np.convolve(upsampled, h, mode='same')

def sync(x, y):
    delay = np.correlate(x, y, mode='full')
    max_corr_index = np.argmax(delay)
    delay_samples = max_corr_index - (len(y) - 1)
    y_sync = np.roll(y, delay_samples)
    return x, y_sync

def decimate(sin_signal, coef: int = 3, fs: float = 1000):
    cutoff = 0.5 / coef
    h = fir_lpf_blackman_harris(101, cutoff)
    filtered = np.convolve(sin_signal, h, mode='same')
    return filtered[::coef]

def show(label:str, signal, fs=1000, samples:int = 0,is_time:bool = True):
    plt.figure(figsize = [12, 4], dpi=100)
    if (is_time):
        time = np.arange(len(signal)) / fs
        plt.plot(time, signal, label=f"{label}")
        plt.xlabel("Time [sec]")
    else:
        plt.plot(signal, label=f"{label}")
        plt.xlabel("Samples")
    if (samples != 0):
        plt.xlim([0, samples/fs])
    plt.grid()
    plt.ylabel("Magnitude")
    plt.tight_layout()
    plt.savefig(f'docs/{label}')

    return

def spectrum(label:str, signal, fs:float=1000):
    N = len(signal)
    F = (np.fft.fftshift(np.fft.fft(signal)) / N) * 2
    X = np.fft.fftshift(np.fft.fftfreq(len(signal), 1/fs))

    dB = 20 * np.log10(np.abs(F) + 1e-12)

    plt.figure(figsize = [12, 4], dpi=100)
    plt.plot(X, dB, label=f"{label}")

    plt.grid()
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.tight_layout()
    plt.savefig(f'docs/{label}')

    return

def measure_error(f, fs=1000):
    global show, spectrum
    _show, _spectrum = show, spectrum
    show = lambda *a, **kw: None
    spectrum = lambda *a, **kw: None
    sin = sin_generator(f, fs=fs)
    decimated = decimate(sin, coef=3, fs=fs)
    interpolated = interpolate(decimated, f, fs=fs/3)
    ref = edge_crop(sin_generator(f, fs=fs), f, fs)
    interp_crop = edge_crop(interpolated, f, fs)
    show, spectrum = _show, _spectrum

    if len(ref) == 0 or len(interp_crop) == 0:
        return np.nan
    
    min_len = min(len(ref), len(interp_crop))
    ref, interp_crop = ref[:min_len], interp_crop[:min_len]
    ref, interp_crop = sync(ref, interp_crop)
    
    error = ref - interp_crop
    return np.sqrt(np.mean(error**2))

freqs = np.arange(10, 480, 10)
errors = [measure_error(f) for f in freqs]

plt.figure(figsize=[12, 5], dpi=100)
plt.plot(freqs, errors, linewidth=2)
plt.axvline(x=500/3, linestyle='--', label=f'Найквист после децимации ({500/3:.0f} Гц)')
plt.xlabel("Частота [Гц]")
plt.ylabel("RMS ошибка")
plt.title("Ошибка интерполяции после децимации vs частота")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig('docs/Error_vs_Frequency')

f_base = 100
fs_base = 1000
fs_dec = fs_base / 3
periods_cutoff = 12

sin = sin_generator(f_base, seconds=3)
dec = decimate(sin)
inter = interpolate(dec, f_base, fs_dec)

dec = edge_crop(dec, f_base)
sin = edge_crop(sin, f_base, fs_base, periods_cutoff)
inter = edge_crop(inter, f_base, fs_base, periods_cutoff)

sin, inter = sync(sin, inter)

error = sin - inter

show("Errors", error, samples=100)

spectrum("Original sin spectrum", sin)
spectrum("Interpolated sin spectrum", inter)
spectrum("Decimated sin spectrum", edge_crop(dec, f_base), fs_dec)

show("Decimated sin", dec, samples=100)
show("Original sin", sin, samples=100)
show("Interpolated sin", inter, samples=100)

# plt.show()