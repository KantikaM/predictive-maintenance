# STFT
STFT_NPERSEG   = 256     # window size (samples per segment)
STFT_NOVERLAP  = 128     # overlap between windows (50%)
STFT_WINDOW    = 'hann'  # Hann window ลด spectral leakage

# Local Outlier Factor 
LOF_N_NEIGHBORS    = 5        # เพื่อนบ้าน k — ข้อมูล 9 ไฟล์ใช้ 5 เหมาะสม
LOF_CONTAMINATION  = 0.2      # สัดส่วน anomaly ที่คาดไว้ (~2 จาก 9 ไฟล์)
LOF_METRIC         = 'minkowski'

# Health thresholds
RISK_HIGH     = 60
RISK_MEDIUM   = 30
HEALTH_SCALE  = 170

# Feature names
STFT_FEATURE_NAMES = [
    'stft_centroid_hz', 'stft_bandwidth_hz', 'stft_rolloff_hz',
    'stft_flatness', 'stft_flux_mean', 'stft_flux_std',
    'stft_low_band_energy', 'stft_mid_band_energy', 'stft_high_band_energy',
]

ROBUST_STAT_NAMES = [
    'rms_g', 'mad_g', 'iqr_g', 'p5_g', 'p95_g',
    'crest_factor', 'kurtosis', 'skewness',
]

def get_all_model_features() -> list[str]:
    return STFT_FEATURE_NAMES + ROBUST_STAT_NAMES