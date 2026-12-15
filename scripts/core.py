import numpy as np
from scipy import signal

from prism.analysis import fft
from prism.analysis.helpers import detrend as whittaker_detrend
from prism.models.misc import FastDualSpline

DEFAULT_C_BAND_LOW = (0.5, 3.0)
DEFAULT_C_BAND_HIGH = (0.75, 4.0)
DEFAULT_WIN_SIZE_SEC = 10.0
DEFAULT_K_TV = 0.33
DEFAULT_EPS = 1e-12
DEFAULT_MIN_WINDOW_LEN_FRAMES = 9
DEFAULT_HARMONIC_RATIO = 2.0
DEFAULT_HARMONIC_TOL = 0.01
DEFAULT_TV_DT = 1.0
DEFAULT_SCORE_NAN_PENALTY = 1e9

DEFAULT_DETREND_LAMBDA = 100.0
DEFAULT_BANDPASS_LOW_HZ = 0.6
DEFAULT_BANDPASS_HIGH_HZ = 3.3
DEFAULT_BUTTER_ORDER = 1
DEFAULT_FFT_NFFT = 2 ** 14


def process_video(frames):
    """Calculate the average RGB value per frame."""
    RGB = []
    for frame in frames:
        summation = np.sum(np.sum(frame, axis=0), axis=0)
        RGB.append(summation / (frame.shape[0] * frame.shape[1]))
    return np.asarray(RGB)


def get_fft_hr(
    predictions,
    fs,
    use_bandpass=True,
    bandpass_low=DEFAULT_BANDPASS_LOW_HZ,
    bandpass_high=DEFAULT_BANDPASS_HIGH_HZ,
    butter_order=DEFAULT_BUTTER_ORDER,
    detrend_lambda=DEFAULT_DETREND_LAMBDA,
    nfft=DEFAULT_FFT_NFFT,
):
    x = whittaker_detrend(predictions, lambda_value=detrend_lambda)
    if use_bandpass:
        b, a = signal.butter(
            int(butter_order),
            [bandpass_low / fs * 2, bandpass_high / fs * 2],
            btype="bandpass",
        )
        x = signal.filtfilt(b, a, np.double(x))

    ppg_signal = np.expand_dims(x, 0)
    f_ppg, pxx_ppg = signal.periodogram(
        ppg_signal, fs=fs, nfft=int(nfft), detrend=False
    )
    fmask_ppg = np.argwhere((f_ppg >= bandpass_low) & (f_ppg <= bandpass_high))
    if fmask_ppg.size == 0:
        return np.nan
    mask_ppg = np.take(f_ppg, fmask_ppg)
    mask_pxx = np.take(pxx_ppg, fmask_ppg)
    fft_hr = np.take(mask_ppg, np.argmax(mask_pxx, 0))[0] * 60
    return float(fft_hr)


def concentration_C(sig, fs, band, psd=None):
    """C = area(in-band) / area(total-band) from PSD."""
    df = psd if psd is not None else fft.power_spectrum(sig, fs)
    freqs = df["freq"].to_numpy()
    power = df["power"].to_numpy()
    m = (freqs >= band[0]) & (freqs <= band[1])
    return float(power[m].sum() / power.sum())


def total_variation(t_hr, hr_bpm, dt=DEFAULT_TV_DT, time_len=60.0):
    """TV = total variation in bpm."""
    t_u = np.arange(t_hr[0], t_hr[-1] + 1e-9, dt)
    hr_u = np.interp(t_u, t_hr, hr_bpm)
    return float(np.sum(np.abs(np.diff(hr_u))) / time_len)


def build_valid_slices(n_frames, fs, win_size_sec, min_window_len_frames, fft_params=None):
    """Use the same windows for parameter selection and evaluation."""
    fft_params = fft_params or {}
    if fft_params.get("use_bandpass", True):
        # A bandpass filter of order k has 2k+1 coefficients. filtfilt
        # needs more than 3 times that many samples.
        order = int(fft_params.get("butter_order", DEFAULT_BUTTER_ORDER))
        min_window_len_frames = max(min_window_len_frames, 3 * (2 * order + 1) + 1)
    win_len = int(round(win_size_sec * fs))
    valid_slices = []
    for i in range(0, n_frames, win_len):
        sl = slice(i, min(i + win_len, n_frames))
        if (sl.stop - sl.start) >= min_window_len_frames:
            valid_slices.append(sl)
    return valid_slices


def PRISM(
    prefix,
    data_or_rgb,
    fs,
    labels_input,
    lams=(0.01, 0.1, 1.0),
    alphas=np.arange(-1.0, 1.0 + 1e-12, 0.1),
    k=DEFAULT_K_TV,
    C_band=None,
    C_band_low=DEFAULT_C_BAND_LOW,
    C_band_high=DEFAULT_C_BAND_HIGH,
    win_size_sec=DEFAULT_WIN_SIZE_SEC,
    min_window_len_frames=DEFAULT_MIN_WINDOW_LEN_FRAMES,
    eps=DEFAULT_EPS,
    harmonic_ratio=DEFAULT_HARMONIC_RATIO,
    harmonic_tol=DEFAULT_HARMONIC_TOL,
    tv_dt=DEFAULT_TV_DT,
    score_nan_penalty=DEFAULT_SCORE_NAN_PENALTY,
    fft_params=None,
):
    """Sweep lambda and alpha to select the best PRISM BVP."""
    labels_input = np.asarray(labels_input).ravel()
    if data_or_rgb.ndim == 4 and data_or_rgb.shape[-1] == 3:
        RGB = process_video(data_or_rgb)
    elif data_or_rgb.ndim == 2 and data_or_rgb.shape[1] == 3:
        RGB = np.asarray(data_or_rgb)
    else:
        raise ValueError("data_or_rgb must be [N,H,W,3] frames or [N,3] RGB means.")

    N = RGB.shape[0]
    fs = float(fs)
    t_full = np.arange(N) / fs
    valid_slices = build_valid_slices(N, fs, win_size_sec, min_window_len_frames, fft_params)
    if not valid_slices:
        return {
            "prefix": prefix,
            "best_bvp": np.array([]),
            "best_lam": None,
            "best_alpha": None,
            "best_score": np.nan,
        }

    fft_kwargs = fft_params or {}
    t_hr = np.arange(len(valid_slices), dtype=float) * win_size_sec
    hi_band = C_band_high if (C_band is None) else C_band
    time_len = N / fs

    best_low_score = -np.inf
    best_high_score = -np.inf
    best_low_curve = None
    best_high_curve = None
    best_low_idx = (None, None)
    best_high_idx = (None, None)

    r, g, b = RGB[:, 0].astype(float), RGB[:, 1].astype(float), RGB[:, 2].astype(float)
    dsa_r = FastDualSpline(t_full, r)
    dsa_g = FastDualSpline(t_full, g)
    dsa_b = FastDualSpline(t_full, b)

    for li, lam in enumerate(lams):
        r_n = r / np.maximum(eps, dsa_r.smooth_spline(float(lam)))
        g_n = g / np.maximum(eps, dsa_g.smooth_spline(float(lam)))
        b_n = b / np.maximum(eps, dsa_b.smooth_spline(float(lam)))
        for ai, a in enumerate(alphas):
            rppg = g_n - (a * b_n + (1.0 - a) * r_n)
            hr_curve = np.empty(len(valid_slices), dtype=float)
            for w, sl in enumerate(valid_slices):
                hr_curve[w] = float(get_fft_hr(rppg[sl], fs=fs, **fft_kwargs))

            tv_val = total_variation(t_hr, hr_curve, dt=tv_dt, time_len=time_len)
            psd = fft.power_spectrum(rppg, fs)
            C_low = concentration_C(rppg, fs, band=C_band_low, psd=psd)
            C_high = concentration_C(rppg, fs, band=hi_band, psd=psd)

            score_low = (
                -np.inf
                if not np.isfinite(C_low)
                else (C_low - k * (tv_val if np.isfinite(tv_val) else score_nan_penalty))
            )
            score_high = (
                -np.inf
                if not np.isfinite(C_high)
                else (C_high - k * (tv_val if np.isfinite(tv_val) else score_nan_penalty))
            )

            if score_low > best_low_score:
                best_low_score = float(score_low)
                best_low_curve = hr_curve.copy()
                best_low_idx = (li, ai)
            if score_high > best_high_score:
                best_high_score = float(score_high)
                best_high_curve = hr_curve.copy()
                best_high_idx = (li, ai)

    if best_low_curve is None and best_high_curve is None:
        return {
            "prefix": prefix,
            "best_bvp": np.array([]),
            "best_lam": None,
            "best_alpha": None,
            "best_score": np.nan,
        }

    if best_high_curve is None:
        use_low = True
    elif best_low_curve is None:
        use_low = False
    else:
        med_ratio = float(np.median(best_high_curve / best_low_curve))
        harmonic_like = np.isfinite(med_ratio) and (
            abs(med_ratio - harmonic_ratio) / harmonic_ratio <= harmonic_tol
        )
        use_low = harmonic_like

    if use_low:
        best_li, best_ai = best_low_idx
        best_score = best_low_score
    else:
        best_li, best_ai = best_high_idx
        best_score = best_high_score

    best_lam = lams[best_li]
    best_alpha = alphas[best_ai]
    r_n = r / np.maximum(dsa_r.smooth_spline(float(best_lam)), eps)
    g_n = g / np.maximum(dsa_g.smooth_spline(float(best_lam)), eps)
    b_n = b / np.maximum(dsa_b.smooth_spline(float(best_lam)), eps)
    best_bvp = g_n - (best_alpha * b_n + (1.0 - best_alpha) * r_n)

    return {
        "prefix": prefix,
        "best_bvp": best_bvp,
        "best_lam": best_lam,
        "best_alpha": best_alpha,
        "best_score": best_score,
    }
