import numpy as np
import pytest

from prism.analysis import fft

@pytest.mark.repeat(5)
def test__power_spectrum_fft(rand: np.random.RandomState):
    t = np.linspace(0, 20, 20 * 30 + 1) #  seconds
    frame_rate = float(1 / np.mean(np.diff(t)))
    heart_rate_bpm = rand.uniform(30, 120)
    heart_rate_hz = heart_rate_bpm / 60
    signal = np.sin(2 * np.pi * heart_rate_hz * t) + 2 * rand.randn(len(t))

    df = fft.power_spectrum(signal, frame_rate)
    df['heart_rate'] = 60 * df['freq']
    df.loc[:, 'power'] /= df['power'].max()
    hr_fft = df['heart_rate'].loc[df['power'].idxmax()]
    hr_window = (df['heart_rate'] > hr_fft - 2) & (df['heart_rate'] < hr_fft + 2)
    assert df['power'].loc[hr_window].mean() > 0.3
    hr_window = (df['heart_rate'] > hr_fft - 5) & (df['heart_rate'] < hr_fft + 5)
    assert df['power'].loc[~hr_window].mean() < 0.2

@pytest.mark.repeat(5)
def test__power_spectrum_czt(rand: np.random.RandomState):
    t = np.linspace(0, 20, 20 * 30 + 1) #  seconds
    frame_rate = float(1 / np.mean(np.diff(t)))
    heart_rate_bpm = rand.uniform(30, 120)
    heart_rate_hz = heart_rate_bpm / 60
    signal = np.sin(2 * np.pi * heart_rate_hz * t) + 2 * rand.randn(len(t))

    df = fft.power_spectrum(signal, frame_rate, method="CZT")
    df['heart_rate'] = 60 * df['freq']
    df.loc[:, 'power'] /= df['power'].max()
    hr_fft = df['heart_rate'].loc[df['power'].idxmax()]
    hr_window = (df['heart_rate'] > hr_fft - 2) & (df['heart_rate'] < hr_fft + 2)
    assert df['power'].loc[hr_window].mean() > 0.3
    hr_window = (df['heart_rate'] > hr_fft - 5) & (df['heart_rate'] < hr_fft + 5)
    assert df['power'].loc[~hr_window].mean() < 0.2

@pytest.mark.repeat(5)
def test__power_spectrum_hss(rand: np.random.RandomState):
    t = np.linspace(0, 20, 20 * 30 + 1)  # seconds
    frame_rate = float(1 / np.mean(np.diff(t)))
    # HSS evaluates candidates from 40 bpm by default, so keep the injected
    # frequency comfortably inside that search range.
    heart_rate_bpm = rand.uniform(45, 120)
    heart_rate_hz = heart_rate_bpm / 60
    signal = np.sin(2 * np.pi * heart_rate_hz * t) + 2 * rand.randn(len(t))

    df = fft.power_spectrum(signal, frame_rate, method="HSS")
    peak_hz = df.loc[df["power"].idxmax(), "freq"]
    assert peak_hz == pytest.approx(heart_rate_hz, abs=0.1)

@pytest.mark.repeat(5)
def test_best_frequency(rand: np.random.RandomState):
    t = np.linspace(0, 10, 10 * 30 + 1)
    frame_rate = float(1 / np.mean(np.diff(t)))
    heart_rate_bpm = rand.uniform(40, 100)
    heart_rate_hz = heart_rate_bpm / 60
    signal = np.sin(2 * np.pi * heart_rate_hz * t) + 0.5 * rand.randn(len(t))

    freq = fft.best_frequency(signal, frame_rate)
    assert abs(freq - heart_rate_hz) < 0.1  # within 0.1 Hz

@pytest.mark.repeat(3)
def test_get_heart_rates(rand: np.random.RandomState):
    t = np.linspace(0, 60, 60 * 30 + 1)
    frame_rate = float(1 / np.mean(np.diff(t)))
    heart_rate_bpm = 72
    heart_rate_hz = heart_rate_bpm / 60
    signal = np.sin(2 * np.pi * heart_rate_hz * t) + 0.2 * rand.randn(len(t))

    df = fft.get_heart_rates(
        signal,
        sampling_rate=frame_rate,
        step=5,
        width=10,
        method='FFT',
    )
    assert not df.empty
    assert all(df['value'].between(1.0, 1.5))  # Expect HR in Hz

    df = fft.get_heart_rates(
        signal,
        sampling_rate=frame_rate,
        step=5,
        width=10,
        method='CZT',
    )
    assert not df.empty
    assert all(df['value'].between(1.0, 1.5))

    df = fft.get_heart_rates(
        signal,
        sampling_rate=frame_rate,
        step=5,
        width=10,
        method='HSS',
        )
    assert not df.empty
    assert all(df['value'].between(1.0, 1.5))
