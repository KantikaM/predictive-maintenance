# 🔧 Predictive Maintenance — Local Outlier Factor

ระบบวิเคราะห์สัญญาณสั่นสะเทือน (Vibration Waveform) จากเครื่องจักรในโรงงาน เพื่อตรวจจับความผิดปกติ (Anomaly Detection) และประเมินระดับความเสี่ยง (Health Assessment) โดยใช้เทคนิค **STFT + Robust Statistics + Local Outlier Factor (LOF)**

---

## 🎯 วัตถุประสงค์ของระบบ

| หน้าที่ | รายละเอียด |
|---|---|
| **1. โหลดข้อมูลดิบ** | อ่านไฟล์ waveform `.txt` จากเครื่องมือวัดการสั่นสะเทือน (เช่น CSI/SKF) |
| **2. สกัด Feature** | คำนวณ Feature สองกลุ่มจากสัญญาณ amplitude (g) ของแต่ละไฟล์ |
| **3. ประเมินสุขภาพเครื่องจักร** | เปรียบเทียบ Feature กับ Baseline (การวัดครั้งแรก) → คะแนนความเสี่ยง 0–100 |
| **4. ตรวจจับ Anomaly** | ใช้ Local Outlier Factor (AI) หา pattern ผิดปกติโดยไม่ต้องมี label |
| **5. บันทึกผลและสร้างกราฟ** | ส่งออก CSV ผลการวิเคราะห์และกราฟ PNG |

เครื่องจักรที่ติดตาม:
- **Compressor CH-06** (`compressor_ch06_naa`)
- **Cooling Pump OAH-02 M1H** (`cooling_pump_oah02_m1h`)
- **Jockey Pump M1A** (`jockey_pump_m1a`)
- **Jockey Pump M2A** (`jockey_pump_m2a`)

---

## ⚙️ วิธีการและ Algorithm ที่ใช้

### กลุ่มที่ 1 — STFT Features (Short-Time Fourier Transform)
วิเคราะห์สัญญาณในโดเมนความถี่ (Frequency Domain) โดยแบ่ง signal ออกเป็น window ขนาดเล็ก แล้วคำนวณ:

| Feature | ความหมาย |
|---|---|
| `stft_centroid_hz` | ศูนย์กลางของพลังงานความถี่ (Hz) |
| `stft_bandwidth_hz` | ช่วงกว้างของสเปกตรัม (Hz) |
| `stft_rolloff_hz` | ความถี่ที่พลังงานสะสมถึง 85% |
| `stft_flatness` | ความสม่ำเสมอของสเปกตรัม (1 = White noise, 0 = Tonal) |
| `stft_flux_mean/std` | อัตราการเปลี่ยนแปลงสเปกตรัมตามเวลา |
| `stft_{low/mid/high}_band_energy` | สัดส่วนพลังงานใน 3 ย่านความถี่ |

> **ค่าพารามิเตอร์**: Window size = 256 samples, Overlap = 128 samples (50%), Hann window

### กลุ่มที่ 2 — Robust Statistical Features
วิเคราะห์สัญญาณในโดเมนเวลา (Time Domain) โดยเน้น robust statistics ที่ทนต่อ noise:

| Feature | ความหมาย |
|---|---|
| `rms_g` | Root Mean Square — พลังงานโดยรวมของสัญญาณ |
| `mad_g` | Median Absolute Deviation — การกระจาย (robust กว่า std) |
| `iqr_g` | Interquartile Range — ช่วงกลาง 50% ของ amplitude |
| `p5_g / p95_g` | Percentile ที่ 5 และ 95 |
| `crest_factor` | อัตราส่วน Peak/RMS — บ่งชี้แรงกระแทก (Impact) |
| `kurtosis` | ความแหลมของ distribution — สูง = มีการกระแทกเป็นช่วง ๆ |
| `skewness` | ความเบ้ของ distribution |

### วิธีประเมินความเสี่ยง (Rule-Based Health Assessment)
- เทียบ Feature ทุกตัวกับ **Baseline** (ไฟล์แรกของแต่ละเครื่อง)
- คำนวณ % การเปลี่ยนแปลงเฉลี่ย → แปลงเป็น **Risk Score 0–100**
- จัดระดับ: `Low` < 30 ≤ `Medium` < 60 ≤ `High`

### วิธีตรวจจับ Anomaly (AI — Local Outlier Factor)
- ใช้ **LOF** (Unsupervised ML) เปรียบเทียบความหนาแน่นของจุดข้อมูลในพื้นที่ Feature Space
- ไม่ต้องการ label — เรียนรู้ pattern จากข้อมูลทั้งหมด
- ค่า `contamination = 0.2` (~20% ของข้อมูลคาดว่าจะเป็น Anomaly)
- ผล: `Anomaly` / `Normal` พร้อม `anomaly_score 0–100`

---

## 📁 โครงสร้างโปรเจกต์

```
Predictive Maintenance/
├── Data/                          ← ไฟล์ Waveform ดิบ (.txt) จากเครื่องวัด
└── Local Outlier Factor/
    ├── config.py                  ← ค่าพารามิเตอร์ (STFT, LOF, Health thresholds)
    ├── load_data.py               ← อ่านและ parse ไฟล์ .txt
    ├── feature_engineering.py     ← สกัด STFT + Robust features
    ├── anomaly_detection.py       ← LOF model + plot dashboard
    ├── analyze.py                 ← Main pipeline + Health assessment + Trend plots
    └── outputs/                   ← ผลลัพธ์ทั้งหมด (สร้างอัตโนมัติ)
        ├── features.csv
        ├── health_assessment.csv
        ├── ai_assessment.csv
        └── plots/
            ├── lof_dashboard.png
            ├── stft_robust_trend_compressor_ch06_naa.png
            ├── stft_robust_trend_cooling_pump_oah02_m1h.png
            ├── stft_robust_trend_jockey_pump_m1a.png
            └── stft_robust_trend_jockey_pump_m2a.png
```

---

## ▶️ วิธีรันระบบ

### 1. ติดตั้ง Dependencies
```bash
pip install numpy pandas scipy matplotlib scikit-learn
```

### 2. วาง Data files
นำไฟล์ waveform `.txt` ไปไว้ใน folder `../Data/` (อยู่ระดับเดียวกับ `Local Outlier Factor/`)

### 3. รัน Pipeline
```bash
cd Local Outlier Factor
python analyze.py
```

### 4. ติดตามผลใน Console
```
[1/5] Loading and extracting STFT + Robust features...
[2/5] Building health assessment (rule-based)...
[3/5] Running Local Outlier Factor anomaly detection...
[4/5] Saving outputs...
[5/5] Generating plots...

=======================================================
Local Outlier Factor PIPELINE COMPLETE  (STFT + Local Outlier Factor)
=======================================================
  Files processed  : 9
  Assets found     : 4
  Features per file: 17
  Risk distribution:
    High  : 2
    Medium: 3
    Low   : 4
  LOF anomaly result:
    Anomaly : 2
    Normal  : 7
=======================================================
```

---

## 📊 Output — ผลลัพธ์ที่ได้

ไฟล์ผลลัพธ์ทั้งหมดอยู่ใน **`Local Outlier Factor/outputs/`**

### ไฟล์ CSV

#### `features.csv`
ตาราง Feature ของแต่ละไฟล์ที่ถูกวัด (1 แถว = 1 ไฟล์)

| คอลัมน์ | ความหมาย |
|---|---|
| `asset_id` | รหัสเครื่องจักร |
| `analysis_date` | วันที่วัด |
| `stft_centroid_hz` … | STFT features ทั้ง 9 ตัว |
| `rms_g` … | Robust stat features ทั้ง 8 ตัว |

#### `health_assessment.csv`
ผลการประเมินสุขภาพเครื่องจักรเทียบกับ Baseline

| คอลัมน์ | ความหมาย |
|---|---|
| `risk_score_0_100` | คะแนนความเสี่ยง 0–100 (100 = อันตรายสูงสุด) |
| `risk_level` | `Low` / `Medium` / `High` |
| `*_change_pct` | % การเปลี่ยนแปลงของ Feature แต่ละตัวจาก Baseline |
| `largest_change_feature` | Feature ที่เปลี่ยนแปลงมากที่สุด |

#### `ai_assessment.csv`
ผลจาก LOF Model — เรียงจาก anomaly score มากไปน้อย

| คอลัมน์ | ความหมาย |
|---|---|
| `anomaly_score_0_100` | คะแนน anomaly จาก LOF (100 = ผิดปกติมากสุด) |
| `lof_raw_score` | Raw LOF score จาก model (> 1.0 = outlier) |
| `anomaly_flag` | `Anomaly` / `Normal` |
| `top_ai_driver` | Feature ที่มี z-score สูงสุด (ตัวการหลักของ anomaly) |

---

### ไฟล์ PNG — กราฟ (อยู่ใน `outputs/plots/`)

#### 📈 `stft_robust_trend_{asset}.png` — Trend ของแต่ละเครื่อง
มี **1 ไฟล์ต่อ 1 เครื่องจักร** แสดง:
- **คอลัมน์ซ้าย**: STFT features (centroid, flux, flatness) เทียบกับเวลา
- **คอลัมน์ขวา**: Robust stat (RMS, MAD, Kurtosis) เทียบกับเวลา
- **เส้นประสีเทา**: ค่า Baseline (การวัดครั้งแรก)
- **วงกลมสีแดง**: จุดที่ LOF ตรวจพบว่าเป็น Anomaly
- **% บนแต่ละจุด**: % เปลี่ยนแปลงจาก Baseline (สีแดง = เปลี่ยน > 20%)

#### 📊 `lof_dashboard.png` — Dashboard ภาพรวม LOF
แสดงผล 3 กราฟในหน้าเดียว:

| กราฟ | เนื้อหา |
|---|---|
| **[A] Which files are anomalies?** | แท่งแนวนอนแสดง Anomaly Score ของทุกไฟล์ (เขียว = Normal, แดง = Anomaly) |
| **[B] Which features are abnormal?** | Top-5 Features ที่มี z-score สูงสุดในกลุ่ม Anomaly |
| **[C] Timeline ของแต่ละเครื่อง** | กราฟ Anomaly Score ตามเวลา พร้อมระบุ Feature ที่เป็นสาเหตุ (⚠) |

> **เส้นประสีส้มในทุกกราฟ = Threshold ที่ score 50** — เกินนี้ → ควรสอบสวนเพิ่มเติม

---

## 🔧 ปรับค่าพารามิเตอร์

แก้ไขได้ที่ไฟล์ **`config.py`**:

```python
# STFT
STFT_NPERSEG  = 256   # Window size (samples) — เพิ่ม = ละเอียดขึ้นในโดเมนความถี่
STFT_NOVERLAP = 128   # Overlap 50%

# Local Outlier Factor
LOF_N_NEIGHBORS   = 5    # จำนวนเพื่อนบ้าน — ปรับตามจำนวนไฟล์
LOF_CONTAMINATION = 0.2  # สัดส่วน Anomaly ที่คาดไว้ (0.2 = 20%)

# Health Risk Thresholds
RISK_HIGH    = 60   # คะแนน ≥ 60 → HIGH
RISK_MEDIUM  = 30   # คะแนน ≥ 30 → MEDIUM
```
