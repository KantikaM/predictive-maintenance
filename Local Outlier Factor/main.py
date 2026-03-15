from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from feature_extractor import build_feature_table
from lof_detector import build_ai_assessment, save_ai_plots
from config import RISK_HIGH, RISK_MEDIUM, HEALTH_SCALE, get_all_model_features

COMPARE_COLS = get_all_model_features()

def build_health_assessment(features: pd.DataFrame) -> pd.DataFrame:
    compare = [c for c in COMPARE_COLS if c in features.columns]
    rows = []
    for asset_id, group in features.groupby('asset_id'):
        group    = group.sort_values('analysis_date').reset_index(drop=True)
        baseline = group.iloc[0]
        for _, row in group.iterrows():
            rel_changes = []
            out = {'asset_id': asset_id, 'analysis_date': row['analysis_date'],
                   'file': row['file'], 'baseline_file': baseline['file']}
            for col in compare:
                base = baseline[col]
                rel  = (row[col] - base) / abs(base) if base != 0 else 0.0
                out[f'{col}_change_pct'] = rel * 100
                rel_changes.append(abs(rel))
            score = min(100.0, float(np.mean(rel_changes)) * HEALTH_SCALE)
            out['risk_score_0_100'] = round(score, 2)
            out['risk_level'] = ('High'   if score >= RISK_HIGH   else
                                 'Medium' if score >= RISK_MEDIUM else 'Low')
            out['largest_change_feature'] = max(
                compare,
                key=lambda c: abs((row[c] - baseline[c]) /
                                  (abs(baseline[c]) if baseline[c] != 0 else 1))
            )
            rows.append(out)
    return (pd.DataFrame(rows)
              .sort_values(['asset_id', 'analysis_date'])
              .reset_index(drop=True))

PLOT_STFT     = ['stft_centroid_hz', 'stft_flux_mean', 'stft_flatness']
PLOT_ROBUST   = ['rms_g', 'mad_g', 'kurtosis']

def save_trend_plots(features: pd.DataFrame, plot_dir: str | Path,
                     ai_assessment: pd.DataFrame | None = None) -> None:
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    s_cols = [c for c in PLOT_STFT   if c in features.columns]
    r_cols = [c for c in PLOT_ROBUST if c in features.columns]
    n_rows = max(len(s_cols), len(r_cols))
    if n_rows == 0:
        return

    flag_map = {}
    if ai_assessment is not None:
        flag_map = dict(zip(ai_assessment['file'], ai_assessment['anomaly_flag']))

    for asset_id, group in features.groupby('asset_id'):
        group     = group.sort_values('analysis_date').reset_index(drop=True)
        x         = pd.to_datetime(group['analysis_date'])
        is_anomaly = [flag_map.get(f, 'Normal') == 'Anomaly' for f in group['file']]

        fig, axes = plt.subplots(n_rows, 2, figsize=(12, 3 * n_rows), squeeze=False)
        fig.suptitle(f'STFT & Robust stats — {asset_id}\n'
                     f'(dashed = baseline, ⬤ red = Anomaly)', fontsize=10)

        def plot_one(ax, col, color):
            vals     = group[col]
            baseline = float(vals.iloc[0])   

            ax.plot(x, vals, marker='o', color=color, linewidth=1.5, zorder=2)
            ax.axhline(y=baseline, color='gray', linestyle='--',
                       linewidth=1, alpha=0.6, label='baseline')

            for xi, (vi, anom) in enumerate(zip(vals, is_anomaly)):
                if anom:
                    ax.scatter(x.iloc[xi], vi, s=120, facecolors='none',
                               edgecolors='#E53935', linewidth=2, zorder=4)

            for xi, vi in enumerate(vals):
                pct = (vi - baseline) / (abs(baseline) + 1e-12) * 100
                ax.annotate(f'{pct:+.0f}%', (x.iloc[xi], vi),
                            fontsize=7, ha='center', va='bottom',
                            xytext=(0, 6), textcoords='offset points',
                            color='#E53935' if abs(pct) > 20 else '#555')

            ax.set_title(col, fontsize=9)
            ax.legend(fontsize=7, loc='upper left')
            ax.tick_params(axis='x', rotation=20, labelsize=8)

        for i, col in enumerate(s_cols):
            plot_one(axes[i][0], col, '#EF6C00')
        for i, col in enumerate(r_cols):
            plot_one(axes[i][1], col, '#6A1B9A')
        for i in range(len(s_cols), n_rows): axes[i][0].set_visible(False)
        for i in range(len(r_cols), n_rows): axes[i][1].set_visible(False)

        fig.tight_layout()
        fig.savefig(plot_dir / f'stft_robust_trend_{asset_id.replace("/","_")}.png',
                    dpi=150)
        plt.close(fig)

    print('[analyze_sol2] Saved trend plots → stft_robust_trend_{asset}.png')

def print_summary(features, assessment, ai_assessment) -> None:
    print('\n' + '=' * 55)
    print('SOL2 PIPELINE COMPLETE  (STFT + Local Outlier Factor)')
    print('=' * 55)
    print(f'  Files processed  : {len(features)}')
    print(f'  Assets found     : {features["asset_id"].nunique()}')
    print(f'  Features per file: {len([c for c in features.columns if c in get_all_model_features()])}')
    print()
    print('  Risk distribution:')
    for lv in ['High', 'Medium', 'Low']:
        print(f'    {lv:6s}: {(assessment["risk_level"] == lv).sum()}')
    print()
    print('  LOF anomaly result:')
    for flag in ['Anomaly', 'Normal']:
        print(f'    {flag:8s}: {(ai_assessment["anomaly_flag"] == flag).sum()}')
    print('=' * 55 + '\n')

def main() -> None:
    root     = Path(__file__).resolve().parent
    data_dir = root.parent / 'Data'

    print('[1/5] Loading and extracting STFT + Robust features...')
    features = build_feature_table(data_dir)

    print('[2/5] Building health assessment (rule-based)...')
    assessment = build_health_assessment(features)

    print('[3/5] Running Local Outlier Factor anomaly detection...')
    ai_assessment = build_ai_assessment(features)

    print('[4/5] Saving outputs...')
    out_dir = root / 'outputs'
    out_dir.mkdir(exist_ok=True)
    features.to_csv(out_dir / 'features.csv', index=False)
    assessment.to_csv(out_dir / 'health_assessment.csv', index=False)
    ai_assessment.to_csv(out_dir / 'ai_assessment.csv', index=False)

    print('[5/5] Generating plots...')
    save_trend_plots(features, out_dir / 'plots', ai_assessment=ai_assessment)
    save_ai_plots(features, ai_assessment, out_dir / 'plots')

    print_summary(features, assessment, ai_assessment)

if __name__ == '__main__':
    main()