from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from config import LOF_N_NEIGHBORS, LOF_CONTAMINATION, LOF_METRIC, get_all_model_features

MODEL_FEATURES = get_all_model_features()

def build_ai_assessment(features: pd.DataFrame) -> pd.DataFrame:
    df        = features.copy().reset_index(drop=True)
    available = [f for f in MODEL_FEATURES if f in df.columns]
    X  = df[available].astype(float)
    Xs = StandardScaler().fit_transform(X)

    n_neighbors = min(LOF_N_NEIGHBORS, len(df) - 1)
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=LOF_CONTAMINATION,
        metric=LOF_METRIC,
    )
    preds     = model.fit_predict(Xs)             
    lof_score = -model.negative_outlier_factor_   

    min_s, max_s = lof_score.min(), lof_score.max()
    norm = (lof_score - min_s) / (max_s - min_s + 1e-9)

    z       = np.abs(Xs)
    top_idx = z.argmax(axis=1)

    df['anomaly_score_0_100']  = np.round(norm * 100, 2)
    df['lof_raw_score']        = np.round(lof_score, 4)
    df['anomaly_flag']         = np.where(preds == -1, 'Anomaly', 'Normal')
    df['model_name']           = 'LocalOutlierFactor'
    df['top_ai_driver']        = [available[i] for i in top_idx]
    df['top_ai_driver_zscore'] = np.round(z[np.arange(len(df)), top_idx], 3)

    return df[[
        'asset_id', 'analysis_date', 'file', 'model_name',
        'anomaly_score_0_100', 'lof_raw_score', 'anomaly_flag',
        'top_ai_driver', 'top_ai_driver_zscore',
    ]].sort_values(['anomaly_score_0_100', 'analysis_date'], ascending=[False, True])

def save_ai_plots(features: pd.DataFrame, ai_assessment: pd.DataFrame,
                  plot_dir: str | Path) -> None:
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    available = [f for f in MODEL_FEATURES if f in features.columns]
    merged = features.merge(
        ai_assessment[['file', 'anomaly_score_0_100', 'anomaly_flag',
                       'lof_raw_score', 'top_ai_driver']],
        on='file', how='left',
    )
    merged = merged.sort_values('anomaly_score_0_100', ascending=False).reset_index(drop=True)

    Xs = StandardScaler().fit_transform(merged[available].astype(float))
    colors = {'Normal': '#4CAF50', 'Anomaly': '#E53935'}

    fig = plt.figure(figsize=(15, 12))
    fig.suptitle('LOF Anomaly Detection — Dashboard', fontsize=14, fontweight='bold', y=0.98)

    gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1], hspace=0.45, wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    bar_colors = [colors[f] for f in merged['anomaly_flag']]
    y_labels   = [f"{r['asset_id']}\n{str(r['analysis_date'])[:10]}"
                  for _, r in merged.iterrows()]

    bars = ax_a.barh(range(len(merged)), merged['anomaly_score_0_100'],
                     color=bar_colors, edgecolor='white', linewidth=0.5, height=0.6)

    for i, (_, row) in enumerate(merged.iterrows()):
        ax_a.text(row['anomaly_score_0_100'] + 1, i,
                  f"  {row['anomaly_score_0_100']:.0f}  {row['anomaly_flag']}",
                  va='center', fontsize=8.5,
                  color=colors[row['anomaly_flag']], fontweight='bold')

    ax_a.set_yticks(range(len(merged)))
    ax_a.set_yticklabels(y_labels, fontsize=8.5)
    ax_a.set_xlim(0, 130)
    ax_a.axvline(x=50, color='orange', linestyle='--', linewidth=1, alpha=0.7)
    ax_a.text(51, len(merged) - 0.3, 'threshold=50', fontsize=7.5,
              color='orange', alpha=0.9)
    ax_a.set_xlabel('Anomaly score (0–100)', fontsize=9)
    ax_a.set_title('[A]  Which files are anomalies?', fontsize=10, fontweight='bold')
    ax_a.invert_yaxis()

    anomaly_idx = merged[merged['anomaly_flag'] == 'Anomaly'].index.tolist()
    if anomaly_idx:
        mean_z_anomaly = np.abs(Xs[anomaly_idx]).mean(axis=0)
    else:
        mean_z_anomaly = np.abs(Xs).mean(axis=0)

    top5_idx   = np.argsort(mean_z_anomaly)[::-1][:5]
    top5_feats = [available[i] for i in top5_idx]
    top5_z     = mean_z_anomaly[top5_idx]

    short = [f.replace('stft_', 'stft.').replace('_hz', '').replace('_g', '')
               .replace('_mean', '.mean').replace('_std', '.std')
               .replace('_band_energy', '.E') for f in top5_feats]

    bar_feat = ax_b.barh(range(5), top5_z[::-1],
                          color='#7E57C2', edgecolor='white', height=0.55)
    ax_b.set_yticks(range(5))
    ax_b.set_yticklabels(short[::-1], fontsize=9)
    ax_b.axvline(x=1.5, color='orange', linestyle='--', linewidth=1, alpha=0.7)
    ax_b.text(1.52, 4.3, 'z=1.5', fontsize=7.5, color='orange', alpha=0.9)
    ax_b.set_xlabel('Mean |z-score| in Anomaly samples', fontsize=9)
    ax_b.set_title('[B]  Which features are abnormal?', fontsize=10, fontweight='bold')

    for i, v in enumerate(top5_z[::-1]):
        ax_b.text(v + 0.03, i, f'{v:.2f}', va='center', fontsize=8.5, color='#4A148C')

    asset_colors = plt.cm.tab10(np.linspace(0, 0.7, merged['asset_id'].nunique()))
    asset_color_map = dict(zip(sorted(merged['asset_id'].unique()), asset_colors))

    for asset_id, group in merged.groupby('asset_id'):
        group = group.sort_values('analysis_date')
        x     = pd.to_datetime(group['analysis_date'])
        y     = group['anomaly_score_0_100']
        col   = asset_color_map[asset_id]

        ax_c.plot(x, y, marker='o', color=col, linewidth=1.8,
                  label=asset_id, zorder=2)

        for _, row in group.iterrows():
            if row['anomaly_flag'] == 'Anomaly':
                ax_c.scatter(pd.to_datetime(row['analysis_date']),
                             row['anomaly_score_0_100'],
                             s=180, facecolors='none', edgecolors='#E53935',
                             linewidth=2, zorder=4)
                ax_c.annotate(
                    f"  ⚠ {row['top_ai_driver'].replace('stft_','').replace('_hz','')}",
                    (pd.to_datetime(row['analysis_date']), row['anomaly_score_0_100']),
                    fontsize=7.5, color='#E53935',
                    xytext=(5, 5), textcoords='offset points'
                )

    ax_c.axhline(y=50, color='orange', linestyle='--', linewidth=1,
                 alpha=0.7, label='threshold=50')
    ax_c.set_ylabel('Anomaly score (0–100)', fontsize=9)
    ax_c.set_xlabel('Analysis date', fontsize=9)
    ax_c.set_title('[C]  How did each machine change over time?  '
                   '(⚠ = Anomaly, label = top driver)',
                   fontsize=10, fontweight='bold')
    ax_c.legend(fontsize=8.5, loc='upper left', framealpha=0.8)
    ax_c.grid(axis='y', linestyle='--', alpha=0.3)

    fig.savefig(plot_dir / 'lof_dashboard.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('[anomaly_detection_sol2] Saved: lof_dashboard.png')