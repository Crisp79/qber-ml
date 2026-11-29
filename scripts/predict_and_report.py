#!/usr/bin/env python3
"""
BB84 Attack Prediction + HTML Report Generator

Runs BB84 simulations with specified or random attacks, predicts with 6 models,
and generates a color-coded HTML report.

Usage:
    uv run python scripts/predict_and_report.py --n-samples 20
    uv run python scripts/predict_and_report.py --attack-class 1 --n-samples 10 --output results/my_preds.csv
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import joblib
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.temporal_qber.simulator import run_bb84_simulation
from src.temporal_qber.temporal import (
    extract_temporal_qber_features,
    extract_monitoring_features,
    WindowConfig,
)
from src.temporal_qber.config import BB84_CLASSES


# ============================================================
# Constants
# ============================================================

BB84_CLASSES_LOCAL = [
    "normal", "intercept_resend", "photon_number_splitting", "beam_splitting",
    "time_shift", "trojan_horse", "quantum_cloning", "fake_state",
]

BASE_CHANNEL_PARAMS = {
    "channel_types": ["ideal", "depolarizing", "phase_flip", "bit_flip"],
    "channel_type_probs": [0.5, 0.2, 0.2, 0.1],
    "loss_prob_range": (0.0, 0.15),
    "depolarizing_prob_range": (0.0, 0.08),
    "phase_flip_prob_range": (0.0, 0.08),
    "bit_flip_prob_range": (0.0, 0.08),
}

DETECTION_EFFICIENCY_RANGE = (0.80, 1.00)
DARK_COUNT_PROB_RANGE = (0.0, 0.05)
DECOY_CONFIG = {"intensities": [0.5, 0.1, 0.0], "probabilities": [0.7, 0.2, 0.1]}

ATTACK_PARAM_RANGES = {
    "normal": {"attack_type": "none"},
    "intercept_resend": {
        "attack_types": ["intercept_resend", "partial_intercept_resend"],
        "attack_type_probs": [0.7, 0.3],
        "interception_prob_range": (0.3, 1.0),
        "p_z_range": (0.4, 0.6),
    },
    "photon_number_splitting": {
        "attack_type": "pns_storage",
        "strategies": ["block"],
        "strategy_probs": [1.0],
        "block_prob_range": (0.2, 0.7),
    },
    "beam_splitting": {
        "attack_type": "beam_splitting",
        "reflection_coeff_range": (0.15, 0.3),
    },
    "time_shift": {
        "attack_type": "time_shift_intercept",
        "time_shift_range": (0.05, 0.2),
        "det_width_range": (0.25, 0.5),
        "det_separation_range": (0.15, 0.35),
        "intercept_prob_range": (0.5, 1.0),
    },
    "trojan_horse": {
        "attack_type": "trojan_horse",
        "probe_photons_range": (500, 5000),
        "back_reflection_coeff_range": (1e-6, 1e-3),
        "basis_inference_prob_range": (0.7, 0.95),
        "detector_saturation_prob_range": (0.0, 0.02),
        "probe_click_prob_range": (0.02, 0.18),
    },
    "quantum_cloning": {
        "attack_type": "quantum_cloning",
        "cloning_types": ["universal", "phase_covariant", "state_dependent", "asymmetric"],
        "cloning_type_probs": [0.4, 0.3, 0.2, 0.1],
    },
    "fake_state": {
        "attack_type": "fake_state",
        "subtypes": ["phase_remapped", "detector_mismatch", "blinding"],
        "subtype_probs": [0.34, 0.33, 0.33],
        "mismatch_residual_range": (0.0, 0.3),
        "phase_shift_range": (0.6, np.pi),
        "det0_efficiency_range": (0.7, 1.0),
        "det1_efficiency_range": (0.7, 1.0),
        "multi_photon_prob_range": (0.0, 0.3),
        "wavelength_shift_range": (0.0, 10.0),
    },
}

MODEL_DIRS = {"bb84_63": "models/bb84_63", "bb84_monitors": "models/bb84_monitors"}
MODEL_NAMES = ["random_forest", "xgboost", "svm_rbf"]


# ============================================================
# Helper functions
# ============================================================

def randomize_attack_params(class_name: str, rng: np.random.Generator) -> Dict:
    ranges = ATTACK_PARAM_RANGES.get(class_name, {})
    attack_type = ranges.get("attack_type", "none")
    attack_params = {}

    if class_name == "intercept_resend":
        attack_type = rng.choice(ranges["attack_types"], p=ranges["attack_type_probs"])
        if attack_type == "partial_intercept_resend":
            attack_params["interception_prob"] = float(rng.uniform(*ranges["interception_prob_range"]))
        attack_params["p_z"] = float(rng.uniform(*ranges["p_z_range"]))

    elif class_name == "photon_number_splitting":
        attack_params = {
            "single_photon_strategy": rng.choice(ranges["strategies"], p=ranges["strategy_probs"]),
            "single_photon_block_prob": float(rng.uniform(*ranges["block_prob_range"])),
        }

    elif class_name == "beam_splitting":
        attack_params = {"reflection_coeff": float(rng.uniform(*ranges["reflection_coeff_range"]))}

    elif class_name == "time_shift":
        attack_params = {
            "time_shift": float(rng.uniform(*ranges["time_shift_range"])),
            "det_width": float(rng.uniform(*ranges["det_width_range"])),
            "det1_peak_time": float(rng.uniform(*ranges["det_separation_range"])),
            "intercept_prob": float(rng.uniform(*ranges["intercept_prob_range"])),
        }

    elif class_name == "trojan_horse":
        attack_params = {
            "probe_photons": int(rng.integers(*ranges["probe_photons_range"])),
            "back_reflection_coeff": float(rng.uniform(*ranges["back_reflection_coeff_range"])),
            "basis_inference_prob": float(rng.uniform(*ranges["basis_inference_prob_range"])),
            "detector_saturation_prob": float(rng.uniform(*ranges["detector_saturation_prob_range"])),
        }
        probe_click_prob = float(rng.uniform(*ranges["probe_click_prob_range"]))
        attack_params["detector_leak_coeff"] = float(
            -np.log1p(-probe_click_prob) / attack_params["probe_photons"]
        )

    elif class_name == "quantum_cloning":
        cloning_type = rng.choice(ranges["cloning_types"], p=ranges["cloning_type_probs"])
        attack_params = {"cloning_type": cloning_type}

    elif class_name == "fake_state":
        subtype = rng.choice(ranges["subtypes"], p=ranges["subtype_probs"])
        attack_params = {
            "attack_subtype": subtype,
            "phase_shift": float(rng.uniform(*ranges["phase_shift_range"])),
            "det0_efficiency": float(rng.uniform(*ranges["det0_efficiency_range"])),
            "det1_efficiency": float(rng.uniform(*ranges["det1_efficiency_range"])),
            "multi_photon_prob": float(rng.uniform(*ranges["multi_photon_prob_range"])),
            "wavelength_shift": float(rng.uniform(*ranges["wavelength_shift_range"])),
            "mismatch_residual": float(rng.uniform(*ranges["mismatch_residual_range"])),
        }

    channel_type = rng.choice(BASE_CHANNEL_PARAMS["channel_types"], p=BASE_CHANNEL_PARAMS["channel_type_probs"])
    channel_params = {}
    if channel_type == "depolarizing":
        channel_params["depolarizing_prob"] = float(rng.uniform(*BASE_CHANNEL_PARAMS["depolarizing_prob_range"]))
    elif channel_type == "phase_flip":
        channel_params["phase_flip_prob"] = float(rng.uniform(*BASE_CHANNEL_PARAMS["phase_flip_prob_range"]))
    elif channel_type == "bit_flip":
        channel_params["bit_flip_prob"] = float(rng.uniform(*BASE_CHANNEL_PARAMS["bit_flip_prob_range"]))
    channel_params["loss_probability"] = float(rng.uniform(*BASE_CHANNEL_PARAMS["loss_prob_range"]))

    detection_efficiency = float(rng.uniform(*DETECTION_EFFICIENCY_RANGE))
    dark_count_prob = float(rng.uniform(*DARK_COUNT_PROB_RANGE))

    return {
        "attack_type": attack_type,
        "attack_params": attack_params,
        "channel_type": channel_type,
        "channel_params": channel_params,
        "detection_efficiency": detection_efficiency,
        "dark_count_prob": dark_count_prob,
    }


def filter_bob_detected(result) -> np.ndarray:
    key_mask = result.matching_bases_mask & result.bob_detected
    if result.pulse_intensity is not None:
        key_mask = key_mask & (result.pulse_intensity == 0)
    return result.bob_detected[key_mask]


def load_models(model_dir: str) -> Tuple[List[str], Dict[str, any]]:
    model_path = Path(model_dir)
    prep = joblib.load(model_path / "preprocessing.joblib")
    feature_names = prep["feature_names"]
    models = {m: joblib.load(model_path / f"{m}.joblib") for m in MODEL_NAMES}
    return feature_names, models


def slice_features(features_dict: Dict[str, float], feature_names: List[str]) -> np.ndarray:
    return np.array([[features_dict.get(f, 0.0) for f in feature_names]])


def predict_single(model: any, X: np.ndarray, class_names: List[str]) -> Tuple[str, float]:
    pred_idx = model.predict(X)[0]
    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
    pred_name = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
    confidence = float(np.max(proba)) if proba is not None else 1.0
    return pred_name, confidence


def get_fieldnames() -> List[str]:
    fields = ["run_no", "timestamp", "attack_class", "attack_name"]
    for model_dir_key in MODEL_DIRS.keys():
        prefix = model_dir_key.replace("_", "")
        for model_name in MODEL_NAMES:
            fields.append(f"{prefix}_{model_name}_pred")
            fields.append(f"{prefix}_{model_name}_conf")
    return fields


# ============================================================
# HTML Generation
# ============================================================

def confidence_bg(conf: float) -> str:
    pct = max(0, min(100, conf * 100))
    return f"linear-gradient(90deg, #fff3cd {100-pct}%, #d4edda {100-pct}%)"


def generate_html_report(csv_path: Path, html_path: Path):
    df = pd.read_csv(csv_path)
    if df.empty:
        print("CSV empty, skipping HTML report")
        return

    pred_cols = [c for c in df.columns if c.endswith('_pred')]
    pred_cols.sort(key=lambda x: (not x.startswith('bb8463'), x))

    # Compute correctness
    for col in pred_cols:
        df[f'{col}_correct'] = df[col] == df['attack_name']
    correct_matrix = df[[f'{c}_correct' for c in pred_cols]]
    df['n_correct'] = correct_matrix.sum(axis=1)
    df['row_status'] = pd.cut(
        df['n_correct'],
        bins=[-1, 0, 2, 4, 6],
        labels=['all-wrong', 'partial-correct', 'mostly-correct', 'all-correct']
    )

    # Summary stats
    summary = []
    for col in pred_cols:
        model_name = col.replace('_pred', '').replace('bb8463_', 'bb84_63_').replace('bb84monitors_', 'bb84_monitors_')
        acc = df[f'{col}_correct'].mean() * 100
        avg_conf = df[col.replace('_pred', '_conf')].mean()
        correct_count = int(df[f'{col}_correct'].sum())
        total = len(df)
        summary.append({'name': model_name, 'accuracy': acc, 'avg_conf': avg_conf, 'correct': correct_count, 'total': total})

    # Build rows
    rows_html = []
    for _, row in df.iterrows():
        status_class = row['row_status']
        cells = [f'<td>{row["run_no"]}</td>', f'<td>{row["timestamp"]}</td>', f'<td>{row["attack_name"]}</td>']
        for col in pred_cols:
            is_correct = row[f'{col}_correct']
            conf = row[col.replace('_pred', '_conf')]
            pred_val = row[col]
            pred_bg = "#d4edda" if is_correct else "#f8d7da"
            pred_color = "#155724" if is_correct else "#721c24"
            conf_bg = confidence_bg(conf)
            cells.append(f'<td style="background:{pred_bg};color:{pred_color};font-weight:600">{pred_val}</td>'
                         f'<td style="background:{conf_bg}">{conf:.3f}</td>')
        rows_html.append(f'<tr class="{status_class}">{"".join(cells)}</tr>')

    # Summary cards
    cards_html = []
    for s in summary:
        cards_html.append(f"""
        <div class="card">
            <h4>{s['name']}</h4>
            <p class="stat">Accuracy: <strong>{s['accuracy']:.1f}%</strong> ({s['correct']}/{s['total']})</p>
            <p class="stat">Avg Confidence: <strong>{s['avg_conf']:.3f}</strong></p>
        </div>""")

    # Headers
    headers = ['<th>Run</th>', '<th>Timestamp</th>', '<th>Attack</th>']
    for col in pred_cols:
        display_name = col.replace('_pred', '').replace('bb8463_', '63-').replace('bb84monitors_', 'Mon-')
        headers.append(f'<th>{display_name}</th>')
        headers.append('<th>Conf</th>')
    header_row = "".join(headers)

    total_runs = len(df)
    attack_name = df['attack_name'].iloc[0] if total_runs > 0 else 'N/A'
    attack_class = df['attack_class'].iloc[0] if total_runs > 0 else 'N/A'
    gen_time = datetime.now().isoformat(timespec='seconds')

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BB84 Attack Prediction Report</title><style>
* {{ box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 20px; background: #fafafa; color: #333; }}
.container {{ max-width: 1600px; margin: 0 auto; background: white; padding: 24px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
h1 {{ margin: 0 0 8px; font-size: 1.8rem; color: #1a1a1a; }}
.meta {{ color: #666; margin-bottom: 24px; font-size: 0.9rem; }}
.meta span {{ margin-right: 24px; }} .meta strong {{ color: #333; }}
.cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }}
.card {{ flex: 1; min-width: 200px; padding: 16px; border-radius: 8px; background: #f8f9fa; border: 1px solid #e9ecef; }}
.card h4 {{ margin: 0 0 12px; font-size: 0.95rem; color: #495057; font-weight: 600; }}
.stat {{ margin: 4px 0; font-size: 0.9rem; }} .stat strong {{ color: #212529; }}
.table-wrapper {{ overflow-x: auto; }} table {{ border-collapse: collapse; width: 100%; font-size: 0.8rem; }}
th, td {{ border: 1px solid #dee2e6; padding: 8px 10px; text-align: center; white-space: nowrap; }}
th {{ background: #212529; color: white; font-weight: 500; position: sticky; top: 0; z-index: 1; }}
th:first-child, td:first-child {{ min-width: 50px; }}
th:nth-child(2), td:nth-child(2) {{ min-width: 160px; }}
th:nth-child(3), td:nth-child(3) {{ min-width: 160px; }}
tr.all-correct {{ background: #e8f5e9; }} tr.mostly-correct {{ background: #f1f8e9; }}
tr.partial-correct {{ background: #fff8e1; }} tr.all-wrong {{ background: #fdecea; }}
tbody tr:hover {{ background: #e3f2fd !important; }}
.legend {{ display: flex; gap: 16px; margin-top: 16px; padding: 12px; background: #f8f9fa; border-radius: 6px; font-size: 0.8rem; flex-wrap: wrap; }}
.legend-item {{ display: flex; align-items: center; gap: 8px; }}
.legend-swatch {{ width: 80px; height: 16px; border: 1px solid #ddd; border-radius: 3px; }}
@media (max-width: 800px) {{ .container {{ padding: 12px; }} th, td {{ padding: 6px 8px; font-size: 0.7rem; }} }}
</style></head><body><div class="container">
<h1>BB84 Attack Prediction Report</h1>
<div class="meta">
<span>Generated: <strong>{gen_time}</strong></span>
<span>Total Runs: <strong>{total_runs}</strong></span>
<span>Attack: <strong>{attack_name} ({attack_class})</strong></span>
<span>Source: <strong>{csv_path}</strong></span>
</div>
<div class="cards">{"".join(cards_html)}</div>
<div class="table-wrapper"><table><thead><tr>{header_row}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>
<div class="legend">
<div class="legend-item"><span>Prediction Correct:</span><span class="legend-swatch" style="background:#d4edda"></span><span>Green</span></div>
<div class="legend-item"><span>Prediction Wrong:</span><span class="legend-swatch" style="background:#f8d7da"></span><span>Red</span></div>
<div class="legend-item"><span>Confidence:</span><span class="legend-swatch" style="background:linear-gradient(90deg, #fff3cd, #d4edda)"></span><span>Yellow → Green</span></div>
<div class="legend-item"><span>Row: All Correct</span><span class="legend-swatch" style="background:#e8f5e9"></span></div>
<div class="legend-item"><span>Row: Mostly Correct</span><span class="legend-swatch" style="background:#f1f8e9"></span></div>
<div class="legend-item"><span>Row: Partial</span><span class="legend-swatch" style="background:#fff8e1"></span></div>
<div class="legend-item"><span>Row: All Wrong</span><span class="legend-swatch" style="background:#fdecea"></span></div>
</div></div></body></html>"""

    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html)
    print(f"HTML report written to {html_path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="BB84 Attack Prediction + HTML Report")
    parser.add_argument("--attack-class", type=int, choices=range(8), default=None,
                        help="Attack class (0-7). If not specified, random attack per sample.")
    parser.add_argument("--n-samples", type=int, default=10, help="Number of simulations (default: 10)")
    parser.add_argument("--output", type=str, default="results/predictions.csv", help="Output CSV")
    parser.add_argument("--html", type=str, default=None, help="Output HTML (default: same as CSV with .html)")
    parser.add_argument("--n-transmissions", type=int, default=100000)
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--min-sifted-bits", type=int, default=30)
    args = parser.parse_args()

    random_mode = args.attack_class is None
    if not random_mode:
        attack_class = args.attack_class
        attack_name = BB84_CLASSES_LOCAL[attack_class]
    else:
        attack_class = None
        attack_name = None

    html_path = Path(args.html) if args.html else Path(args.output).with_suffix('.html')

    # Load models
    print("Loading models...")
    feat_63, models_63 = load_models(MODEL_DIRS["bb84_63"])
    feat_mon, models_mon = load_models(MODEL_DIRS["bb84_monitors"])

    # Prepare CSV
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_path.exists()
    fieldnames = get_fieldnames()

    correct_counts = {f"{k.replace('_', '')}_{m}": 0 for k in MODEL_DIRS.keys() for m in MODEL_NAMES}
    conf_sums = {f"{k.replace('_', '')}_{m}": 0.0 for k in MODEL_DIRS.keys() for m in MODEL_NAMES}
    attack_distribution = {c: 0 for c in range(8)}

    window_config = WindowConfig(
        window_size=args.window_size, stride=args.stride,
        min_sifted_bits=args.min_sifted_bits, include_partial_trailing=False
    )

    if random_mode:
        print(f"Starting {args.n_samples} simulations with RANDOM attack classes (uniform 0-7)")
    else:
        print(f"Starting {args.n_samples} simulations for attack: {attack_name} ({attack_class})")
    print(f"Output CSV: {output_path}")

    with open(output_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for i in range(args.n_samples):
            if random_mode:
                attack_rng = np.random.default_rng(42 * 1000003 + i * 13)
                attack_class = int(attack_rng.integers(0, 8))
                attack_name = BB84_CLASSES_LOCAL[attack_class]
                attack_distribution[attack_class] += 1

            seed = 42 * 1000003 + attack_class * 97 + i
            rng = np.random.default_rng(seed)
            randomized = randomize_attack_params(attack_name, rng)

            result = run_bb84_simulation(
                n_transmissions=args.n_transmissions, seed=seed,
                attack_type=randomized["attack_type"], attack_params=randomized["attack_params"],
                channel_type=randomized["channel_type"], channel_params=randomized["channel_params"],
                detection_efficiency=randomized["detection_efficiency"],
                dark_count_prob=randomized["dark_count_prob"], decoy_config=DECOY_CONFIG,
            )

            bob_detected_filtered = filter_bob_detected(result)

            features_63 = extract_temporal_qber_features(
                sifted_alice=result.sifted_alice_bits, sifted_bob=result.sifted_bob_bits,
                bob_detected=bob_detected_filtered,
                sifted_alice_rect=result.sifted_alice_rect, sifted_bob_rect=result.sifted_bob_rect,
                sifted_alice_diag=result.sifted_alice_diag, sifted_bob_diag=result.sifted_bob_diag,
                loss_seq=getattr(result, "loss_seq", None), window_config=window_config,
                min_sifted_bits=args.min_sifted_bits,
                detection_efficiency=randomized["detection_efficiency"],
                dark_count_prob=randomized["dark_count_prob"], afterpulse_prob=0.0,
            )

            features_5 = extract_monitoring_features(
                result.bob_detected, result.bob_double_click, result.bob_empty_gate_click,
                pulse_intensity=result.pulse_intensity, intensities=result.decoy_intensities
            )

            all_features = {**features_63, **features_5}

            row = {"run_no": i, "timestamp": datetime.now().isoformat(),
                   "attack_class": attack_class, "attack_name": attack_name}

            X_63 = slice_features(all_features, feat_63)
            for m in MODEL_NAMES:
                pred_name, conf = predict_single(models_63[m], X_63, BB84_CLASSES_LOCAL)
                key = f"bb8463_{m}"
                row[f"{key}_pred"] = pred_name
                row[f"{key}_conf"] = conf
                conf_sums[key] += conf
                if pred_name == attack_name:
                    correct_counts[key] += 1

            X_mon = slice_features(all_features, feat_mon)
            for m in MODEL_NAMES:
                pred_name, conf = predict_single(models_mon[m], X_mon, BB84_CLASSES_LOCAL)
                key = f"bb84monitors_{m}"
                row[f"{key}_pred"] = pred_name
                row[f"{key}_conf"] = conf
                conf_sums[key] += conf
                if pred_name == attack_name:
                    correct_counts[key] += 1

            writer.writerow(row)

            if (i + 1) % max(1, args.n_samples // 10) == 0:
                print(f"  Completed {i + 1}/{args.n_samples} samples")

    # Print summary
    if random_mode:
        print("\n" + "=" * 70)
        print(f"PREDICTION SUMMARY (RANDOM ATTACKS)")
        print(f"Samples: {args.n_samples}")
        print("Attack Distribution:", ", ".join(f"{BB84_CLASSES_LOCAL[k]}={v}" for k, v in attack_distribution.items() if v > 0))
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print(f"PREDICTION SUMMARY")
        print(f"Samples: {args.n_samples} | True Attack: {attack_name} ({attack_class})")
        print("=" * 70)
    print(f"{'Model':<35} {'Accuracy':>10} {'Avg Conf':>10}")
    print("-" * 70)
    for model_key in sorted(correct_counts.keys()):
        acc = correct_counts[model_key] / args.n_samples * 100
        avg_conf = conf_sums[model_key] / args.n_samples
        print(f"{model_key:<35} {acc:>9.1f}% {avg_conf:>10.4f}")
    print("=" * 70)

    # Generate HTML report
    generate_html_report(output_path, html_path)
    print(f"\nResults appended to: {output_path}")
    print(f"Open report: file://{html_path.absolute()}")


if __name__ == "__main__":
    main()