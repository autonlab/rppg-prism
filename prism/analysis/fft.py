import numpy as np
from numpy.typing import NDArray
import pandas as pd
import scipy.signal
from prism.analysis.helpers import detrend
from scipy.signal import butter, filtfilt

def _power_spectrum_fft(
    signal: NDArray[np.float64],
    sampling_rate: float,
    max_resolution: float = 0.01,  # Hz
) -> pd.DataFrame:
    n_points = int(np.ceil(sampling_rate / max_resolution))
    n_points = 2**(n_points - 1).bit_length()
    freq, power = scipy.signal.welch(
        signal,
        fs=sampling_rate,
        nfft=n_points,
        detrend='linear',
        window='boxcar',
        nperseg=int(0.5 * len(signal)),
    )
    return pd.DataFrame({
        'freq': freq,
        'power': power,
    })

def _power_spectrum_czt(
    signal: NDArray[np.float64],
    frame_rate: float,
    max_resolution: float = 0.01,  # Hz
    frequency_begin: float = 0.5, # CZT
    frequency_end: float = 3.75, # CZT
) -> pd.DataFrame:
    signal = signal - np.mean(signal)
    n_points = int(np.ceil(60 * frame_rate / max_resolution))
    n_points = 2 ** (n_points - 1).bit_length()
    window = scipy.signal.windows.boxcar(len(signal))
    signal_windowed = signal * window 
    
    bandwidth = frequency_end - frequency_begin
    
    w = np.exp(-1j * 2 * np.pi * bandwidth / (n_points * frame_rate))
    a = np.exp(1j * 2 * np.pi * frequency_begin / frame_rate)
    
    spectrum = scipy.signal.czt(signal_windowed, m=n_points, w=w, a=a)
    power = np.abs(spectrum) ** 2
    freq = np.linspace(frequency_begin, frequency_end, n_points, endpoint=False)
    
    return pd.DataFrame({
        'freq': freq,
        'power': power,
    })

def _power_spectrum_periodogram(
    signal: NDArray[np.float64],
    sampling_rate: float,
    detrend_lambda: float = 100.0,
    apply_bandpass: bool = True,
    band: tuple[float, float] = (0.6, 3.3),
) -> pd.DataFrame:
    """Compute the periodogram after Whittaker detrending.

    The optional Butterworth bandpass defaults to 0.6 to 3.3 Hz.
    """
    sig = detrend(signal, lambda_value=detrend_lambda)
    if apply_bandpass:
        [b, a] = butter(1, [band[0] / (sampling_rate/2), band[1] / (sampling_rate/2)], btype='bandpass')
        sig = filtfilt(b, a, np.double(sig))
    nfft = 2**14
    freqs, power = scipy.signal.periodogram(sig, fs=sampling_rate, nfft=nfft, detrend=False)
    return pd.DataFrame({
        "freq": freqs,
        "power": power
    })

def _power_spectrum_hss(
    signal: NDArray[np.float64],
    sampling_rate: float,
    max_resolution: float = 0.01,
    num_harmonics: int = 4,
    min_bpm: float = 40,
    max_bpm: float = 250,
    weights: list = [1, 0.9, 0.8, 0.7],
) -> pd.DataFrame:
    df_ps = _power_spectrum_fft(signal, sampling_rate, max_resolution)
    freq = df_ps["freq"].values
    power = df_ps["power"].values

    power = power / np.max(power)
    power = np.clip(power, 1e-20, None)
    min_hz = min_bpm / 60
    max_hz = max_bpm / 60
    f0_candidates = np.arange(min_hz, max_hz, max_resolution)
    f0_matrix = f0_candidates[:, None] * np.arange(1, num_harmonics + 1)[None, :]
    valid_mask = (f0_matrix >= freq.min()) & (f0_matrix <= freq.max())
    interpolated_power = np.interp(f0_matrix, freq, power, left=0.0, right=0.0)
    weights_arr = np.array(weights)[None, :] 
    hss_scores = np.sum(interpolated_power * weights_arr * valid_mask, axis=1)

    return pd.DataFrame({
        'freq': f0_candidates,
        'power': hss_scores,
    })

def power_spectrum(
    signal: NDArray[np.float64],
    sampling_rate: float,
    max_resolution: float = 0.01,
    method: str = 'FFT',
    **kwargs,
) -> pd.DataFrame:
    """Wraps the power spectrum calculation methods.

    Parameters
    ----------
    signal : NDArray[np.float64]
        The input signal for which the power spectrum is to be calculated.
    sampling_rate : float
        The sampling rate of the signal in Hz.
    max_resolution : float, optional
        The maximum frequency resolution in Hz, by default 0.01.
    method : str, optional
        One of 'FFT', 'CZT', 'HSS' or 'FFT-TLBX'. The default is 'FFT'.
    frequency_begin : float, default 0.5
        The starting frequency in Hz for the CZT method.
    frequency_end : float, default 3.75
        The ending frequency in Hz for the CZT method.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing columns 'freq' and 'power', where 'freq' is the frequency in Hz and 'power' is the power at that frequency.
    """
    if method == 'FFT':
        return _power_spectrum_fft(signal, sampling_rate, max_resolution)
    elif method == 'CZT':
        frequency_begin = kwargs.get('frequency_begin', 0.5)
        frequency_end = kwargs.get('frequency_end', 3.75)
        return _power_spectrum_czt(signal, sampling_rate, max_resolution, frequency_begin, frequency_end)

    elif method == 'HSS':
        return _power_spectrum_hss(
            signal,
            sampling_rate,
            max_resolution,
            num_harmonics=kwargs.get('num_harmonics', 4),
            min_bpm=kwargs.get('min_bpm', 40),
            max_bpm=kwargs.get('max_bpm', 250),
            weights=kwargs.get('weights', [1, 0.9, 0.8, 0.7])
        )
    elif method == "FFT-TLBX":
        return _power_spectrum_periodogram(
            signal,
            sampling_rate,
            detrend_lambda=kwargs.get("detrend_lambda", 100.0),
            apply_bandpass=kwargs.get("apply_bandpass", True),
            band=kwargs.get("band", (0.6, 3.3)),
        )
    else:
        return pd.DataFrame({
            'freq': np.array([]),
            'power': np.array([]),
        })

def best_frequency(
    signal: NDArray[np.float64],
    sampling_rate: float,
    max_resolution: float = 0.01,
    method: str = 'FFT',
    **kwargs,
) -> float:
    ps = power_spectrum(signal, sampling_rate, max_resolution, method, **kwargs)
    return float(ps.loc[ps['power'].idxmax(), 'freq'])

def get_heart_rates(
    signal: NDArray[np.float64],
    sampling_rate: float,
    step: float,
    width: float,
    timestamp_anchor: float = 1.0,
    max_resolution: float = 0.01,
    method: str = 'FFT',
    next_prediction_range: tuple[float, float] = (-1/6, 1/6),
    **kwargs,
) -> pd.DataFrame:
    """Calculate heart rates as a function of time.

    Parameters
    ----------
    signal : NDArray[np.float64]
        The input signal for which heart rates are to be calculated.
    sampling_rate : float
        The sampling rate of the signal in Hz.
    step : float
        The step size in seconds for moving the window.
    width : float
        The width of the window in seconds for calculating heart rates.
    timestamp_anchor : float, default 1.0
        Fractional offset alpha that determines the timestamp assigned to each
        heart rate estimate. For a window of width `w` starting at time `t0`, the output timestamp is:
            t = t0 + alpha * w

        where `alpha` is in [0, 1].
    max_resolution : float, default 0.01
        The maximum allowed frequency resolution in Hz for the power spectrum calculation.
    method : str, default 'FFT'
        One of 'FFT', 'CZT', 'HSS' or 'FFT-TLBX'.
    next_prediction_range : tuple[float, float], default (-1/6, 1/6)
        Frequency offsets in Hz from the previous estimate that bound the next search.
    **kwargs : dict
        Additional keyword arguments to pass to the power spectrum calculation method.
    """
    timestamps = np.linspace(0, (len(signal) - 1) / sampling_rate, len(signal))
    df = pd.DataFrame({
        'timestamp': timestamps,
        'value': signal,
    })

    heart_rates = []
    for t_start in np.arange(0, timestamps[-1] - width, step):
        t_stop = t_start + width
        mask = (df['timestamp'] >= t_start) & (df['timestamp'] < t_stop)
        if not mask.any():
            continue
        segment = np.array(df.loc[mask, 'value'])

        df_power = power_spectrum(segment, sampling_rate, max_resolution, method, **kwargs)

        if heart_rates:
            prev_heart_rate = heart_rates[-1]['value']
            df_power = df_power.query(
                f'freq >= {prev_heart_rate + next_prediction_range[0]} and '
                f'freq <= {prev_heart_rate + next_prediction_range[1]}'
            )
        heart_rates.append({
            'timestamp': t_start + timestamp_anchor * width,
            'value': df_power.loc[df_power['power'].idxmax(), 'freq'],
        })
    return pd.DataFrame(heart_rates)
