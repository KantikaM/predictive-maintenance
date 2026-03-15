from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import stft

from parser import parse_waveform_txt
from config import STFT_NPERSEG, STFT_NOVERLAP, STFT_WINDOW

def extract_stft_features(amp: np.ndarray, fs_hz: float) -> dict:
    nperseg  = min(STFT_NPERSEG, len(amp))
    noverlap = min(STFT_NOVERLAP, nperseg - 1)

    freqs, _, Zxx = stft(amp, fs=fs_hz, window=STFT_WINDOW,
                         nperseg=nperseg, noverlap=noverlap)
    power = np.abs(Zxx) ** 2          # (freq_bins, time_frames)
    power_sum_freq  = power.sum(axis=0) + 1e-12   # per frame
    power_sum_frame = power.sum(axis=1) + 1e-12   # per freq bin

    centroid = float((freqs[:, None] * power).sum(axis=0).mean() /
                     power_sum_freq.mean())

    bandwidth = float(np.sqrt(
        ((freqs[:, None] - centroid) ** 2 * power).sum(axis=0).mean() /
        power_sum_freq.mean()
    ))

    cum = np.cumsum(power_sum_frame)
    rolloff_idx = int(np.searchsorted(cum, 0.85 * cum[-1]))
    rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])

    geo_mean = float(np.exp(np.mean(np.log(power_sum_frame + 1e-12))))
    ari_mean = float(np.mean(power_sum_frame))
    flatness = geo_mean / (ari_mean + 1e-12)

    flux = np.sqrt(np.sum(np.diff(power, axis=1) ** 2, axis=0))

    nyq   = fs_hz / 2
    low   = freqs < nyq * 0.2
    mid   = (freqs >= nyq * 0.2) & (freqs < nyq * 0.6)
    high  = freqs >= nyq * 0.6
    total = power_sum_frame.sum() + 1e-12

    return {
        'stft_centroid_hz':       centroid,
        'stft_bandwidth_hz':      bandwidth,
        'stft_rolloff_hz':        rolloff,
        'stft_flatness':          flatness,
        'stft_flux_mean':         float(flux.mean()),
        'stft_flux_std':          float(flux.std()),
        'stft_low_band_energy':   float(power[low].sum()  / total),
        'stft_mid_band_energy':   float(power[mid].sum()  / total),
        'stft_high_band_energy':  float(power[high].sum() / total),
    }

def extract_robust_stat_features(amp: np.ndarray) -> dict:
    rms      = float(np.sqrt(np.mean(amp ** 2)))
    peak     = float(np.max(np.abs(amp)))
    abs_mean = float(np.mean(np.abs(amp)))
    std      = float(amp.std(ddof=0))
    centered = amp - amp.mean()

    mad = float(np.median(np.abs(amp - np.median(amp))))   # Median Absolute Deviation
    iqr = float(np.percentile(amp, 75) - np.percentile(amp, 25))

    return {
        'rms_g':        rms,
        'mad_g':        mad,
        'iqr_g':        iqr,
        'p5_g':         float(np.percentile(amp, 5)),
        'p95_g':        float(np.percentile(amp, 95)),
        'crest_factor': peak / (rms + 1e-12),
        'kurtosis':     float((centered ** 4).mean() / (std ** 4 + 1e-12)),
        'skewness':     float((centered ** 3).mean() / (std ** 3 + 1e-12)),
    }

def extract_all_features(df: pd.DataFrame) -> dict:
    amp     = df['amplitude_g'].to_numpy().copy()
    time_ms = df['time_ms'].to_numpy()
    dt_ms   = float(np.median(np.diff(np.sort(np.unique(time_ms)))))
    fs_hz   = 1000.0 / dt_ms

    base = {
        'duration_ms':        float(time_ms.max() - time_ms.min()),
        'sample_interval_ms': dt_ms,
        'sampling_rate_hz':   fs_hz,
    }
    return {**base,
            **extract_stft_features(amp, fs_hz),
            **extract_robust_stat_features(amp)}

def infer_asset_id(file_name: str, meas_point: str) -> str:
    if 'CH-06'        in file_name: return 'compressor_ch06_naa'
    if 'Cooling Pump' in file_name: return 'cooling_pump_oah02_m1h'
    if 'Jockey pump'  in file_name and '-M1A' in meas_point: return 'jockey_pump_m1a'
    if 'Jockey pump'  in file_name and '-M2A' in meas_point: return 'jockey_pump_m2a'
    return file_name.lower().replace(' ', '_')

def infer_analysis_date(file_name: str, fallback: str | None) -> str | None:
    for key, val in {'Jun24': '2024-06-28', 'Sep24': '2024-09-04',
                     'Oct24': '2024-10-16'}.items():
        if key in file_name:
            return val
    return fallback[:10] if fallback else None

def build_feature_table(raw_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(raw_dir).glob('*.txt')):
        meta, df = parse_waveform_txt(path)
        rows.append({
            **meta,
            'asset_id':      infer_asset_id(meta['file'], meta['meas_point'] or ''),
            'analysis_date': infer_analysis_date(meta['file'], meta['header_datetime']),
            **extract_all_features(df),
        })
    return pd.DataFrame(rows).sort_values(['asset_id', 'analysis_date'])