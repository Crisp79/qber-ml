#!/usr/bin/env python3
"""
BB84 Attack Prediction Script

Simulates BB84 sessions with a specified attack, extracts temporal-QBER features,
and runs inference on 6 trained models (3 from bb84_63, 3 from bb84_monitors).

Output: CSV with predictions from all 6 models per simulation run.
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import joblib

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
# Constants copied from generate_bb84_dataset.py
# ============================================================

# Paper's attack classes (8 classes: 1 normal + 7 attacks)
BB84_CLASSES_LOCAL = [
    "normal",             # 0 - no eavesdropper
    "intercept_resend",   # 1
    "photon_number_splitting",  # 2
    "beam_splitting",     # 3
    "time_shift",         # 4
    "trojan_horse",       # 5
    "quantum_cloning",    # 6
    "fake_state",         # 7
]

# Base channel noise ranges applied to ALL classes (including normal)
BASE_CHANNEL_PARAMS = {
    "channel_types": ["ideal", "depolarizing", "phase_flip", "bit_flip"],
    "channel_type_probs": [0.5, 0.2, 0.2, 0.1],
    "loss_prob_range": (0.0, 0.15),
    "depolarizing_prob_range": (0.0, 0.08),
    "phase_flip_prob_range": (0.0, 0.08),
    "bit_flip_prob_range": (0.0, 0.08),
}

# Detection efficiency range (Bob's detector efficiency 80-100%)
DETECTION_EFFICIENCY_RANGE = (0.80, 1.00)

# Dark count probability range (0-5%)
DARK_COUNT_PROB_RANGE = (0.0, 0.05)

# Decoy-state source configuration (fixed for all classes)
DECOY_CONFIG = {"intensities": [0.5, 0.1, 0.0], "probabilities": [0.7, 0.2, 0.1]}

# Per-attack parameter ranges (sampled per session)
ATTACK_PARAM_RANGES = {
    "normal": {
        "attack_type": "none",
    },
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


# ============================================================
# Model directories and keys
# ============================================================

MODEL_DIRS = {
    "bb84_63": "models/bb84_63",
    "bb84_monitors": "models/bb84_monitors",
}

MODEL_NAMES = ["random_forest", "xgboost", "svm_rbf"]

# CSV fieldnames (generated dynamically)
def get_fieldnames() -> List[str]:
    fields = ["run_no", "timestamp", "attack_class", "attack_name"]
    for model_dir_key in MODEL_DIRS.keys():
        prefix = model_dir_key.replace("_", "")
        for model_name in MODEL_NAMES:
            fields.append(f"{prefix}_{model_name}_pred")
            fields.append(f"{prefix}_{model_name}_conf")
    return fields


# ============================================================
# Helper functions
# ============================================================

def randomize_attack_params(class_name: str, rng: np.random.Generator) -> Dict[str, any]:
    """
    Randomize attack and channel parameters for a single session.
    Prevents shortcut learning by ensuring each session has unique parameter values.
    """
    ranges = ATTACK_PARAM_RANGES.get(class_name, {})

    # --- Attack type selection ---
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
        attack_params = {
            "reflection_coeff": float(rng.uniform(*ranges["reflection_coeff_range"])),
        }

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

    else:
        # normal: no attack
        attack_params = {}

    # --- Channel noise (applied to ALL classes including normal) ---
    channel_type = rng.choice(
        BASE_CHANNEL_PARAMS["channel_types"],
        p=BASE_CHANNEL_PARAMS["channel_type_probs"],
    )

    channel_params = {}
    if channel_type == "depolarizing":
        channel_params["depolarizing_prob"] = float(rng.uniform(*BASE_CHANNEL_PARAMS["depolarizing_prob_range"]))
    elif channel_type == "phase_flip":
        channel_params["phase_flip_prob"] = float(rng.uniform(*BASE_CHANNEL_PARAMS["phase_flip_prob_range"]))
    elif channel_type == "bit_flip":
        channel_params["bit_flip_prob"] = float(rng.uniform(*BASE_CHANNEL_PARAMS["bit_flip_prob_range"]))
    channel_params["loss_probability"] = float(rng.uniform(*BASE_CHANNEL_PARAMS["loss_prob_range"]))

    # --- Detector parameters ---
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
    """Filter Bob's detections to match sifted key (matching basis, detected, signal pulses only)."""
    key_mask = result.matching_bases_mask & result.bob_detected
    if result.pulse_intensity is not None:
        key_mask = key_mask & (result.pulse_intensity == 0)
    return result.bob_detected[key_mask]


def load_models(model_dir: str) -> Tuple[List[str], Dict[str, any]]:
    """Load preprocessing (feature names) and all 3 models from a directory."""
    model_path = Path(model_dir)
    prep = joblib.load(model_path / "preprocessing.joblib")
    feature_names = prep["feature_names"]
    models = {}
    for m in MODEL_NAMES:
        models[m] = joblib.load(model_path / f"{m}.joblib")
    return feature_names, models


def slice_features(features_dict: Dict[str, float], feature_names: List[str]) -> np.ndarray:
    """Extract features in the exact order expected by the model."""
    return np.array([[features_dict.get(f, 0.0) for f in feature_names]])


def predict_single(model: any, X: np.ndarray, class_names: List[str]) -> Tuple[str, float]:
    """Predict class name and confidence for a single sample."""
    pred_idx = model.predict(X)[0]
    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
    pred_name = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
    confidence = float(np.max(proba)) if proba is not None else 1.0
    return pred_name, confidence


def print_summary(n_samples: int, true_class: int, correct_counts: Dict[str, int], 
                  conf_sums: Dict[str, float]) -> None:
    """Print prediction summary with accuracy and average confidence per model."""
    true_name = BB84_CLASSES_LOCAL[true_class]
    print("\n" + "=" * 70)
    print(f"PREDICTION SUMMARY")
    print(f"Samples: {n_samples} | True Attack: {true_name} ({true_class})")
    print("=" * 70)
    print(f"{'Model':<35} {'Accuracy':>10} {'Avg Conf':>10}")
    print("-" * 70)
    for model_key in sorted(correct_counts.keys()):
        acc = correct_counts[model_key] / n_samples * 100
        avg_conf = conf_sums[model_key] / n_samples
        print(f"{model_key:<35} {acc:>9.1f}% {avg_conf:>10.4f}")
    print("=" * 70)


def print_summary_random(n_samples: int, correct_counts: Dict[str, int], 
                         conf_sums: Dict[str, float], attack_distribution: Dict[int, int]) -> None:
    """Print prediction summary for random attack mode with per-attack breakdown."""
    print("\n" + "=" * 70)
    print(f"PREDICTION SUMMARY (RANDOM ATTACKS)")
    print(f"Samples: {n_samples}")
    print("Attack Distribution:", ", ".join(f"{BB84_CLASSES_LOCAL[k]}={v}" for k, v in attack_distribution.items() if v > 0))
    print("=" * 70)
    print(f"{'Model':<35} {'Accuracy':>10} {'Avg Conf':>10}")
    print("-" * 70)
    for model_key in sorted(correct_counts.keys()):
        acc = correct_counts[model_key] / n_samples * 100
        avg_conf = conf_sums[model_key] / n_samples
        print(f"{model_key:<35} {acc:>9.1f}% {avg_conf:>10.4f}")
    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="BB84 Attack Prediction with 6 Models")
    parser.add_argument("--attack-class", type=int, choices=range(8), default=None,
                        help="Attack class index (0-7): 0=normal, 1=intercept_resend, 2=photon_number_splitting, "
                             "3=beam_splitting, 4=time_shift, 5=trojan_horse, 6=quantum_cloning, 7=fake_state. "
                             "If not specified, a random attack class is chosen for each sample.")
    parser.add_argument("--n-samples", type=int, default=10,
                        help="Number of simulation samples to run (default: 10)")
    parser.add_argument("--output", type=str, default="results/predictions.csv",
                        help="Output CSV path (default: results/predictions.csv)")
    parser.add_argument("--n-transmissions", type=int, default=100000,
                        help="Number of qubit transmissions per session (default: 100000)")
    parser.add_argument("--window-size", type=int, default=50,
                        help="Temporal window size in sifted bits (default: 50)")
    parser.add_argument("--stride", type=int, default=50,
                        help="Window stride in sifted bits (default: 50)")
    parser.add_argument("--min-sifted-bits", type=int, default=30,
                        help="Minimum sifted bits per window for valid QBER (default: 30)")
    args = parser.parse_args()

    random_mode = args.attack_class is None

    # For non-random mode, set attack_class and attack_name upfront
    if not random_mode:
        attack_class = args.attack_class
        attack_name = BB84_CLASSES_LOCAL[attack_class]
    else:
        attack_class = None
        attack_name = None

    # Load all 6 models
    print("Loading models...")
    feat_63, models_63 = load_models(MODEL_DIRS["bb84_63"])
    feat_mon, models_mon = load_models(MODEL_DIRS["bb84_monitors"])

    # Prepare output CSV
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_path.exists()
    fieldnames = get_fieldnames()

    # Track accuracy and confidence
    correct_counts = {f"{k.replace('_', '')}_{m}": 0 for k in MODEL_DIRS.keys() for m in MODEL_NAMES}
    conf_sums = {f"{k.replace('_', '')}_{m}": 0.0 for k in MODEL_DIRS.keys() for m in MODEL_NAMES}

    # For random mode: track per-attack stats
    attack_distribution = {c: 0 for c in range(8)}
    per_attack_correct = {f"{k.replace('_', '')}_{m}": {c: 0 for c in range(8)} for k in MODEL_DIRS.keys() for m in MODEL_NAMES}

    # Window config for feature extraction
    window_config = WindowConfig(
        window_size=args.window_size,
        stride=args.stride,
        min_sifted_bits=args.min_sifted_bits,
        include_partial_trailing=False,
    )

    if random_mode:
        print(f"Starting {args.n_samples} simulations with RANDOM attack classes (uniform 0-7)")
    else:
        print(f"Starting {args.n_samples} simulations for attack: {attack_name} ({attack_class})")
    print(f"Output: {output_path}")

    with open(output_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for i in range(args.n_samples):
            # Select attack class for this sample
            if random_mode:
                # Use a separate RNG for attack selection to not interfere with simulation seed
                attack_rng = np.random.default_rng(42 * 1000003 + i * 13)
                attack_class = int(attack_rng.integers(0, 8))
                attack_name = BB84_CLASSES_LOCAL[attack_class]
                attack_distribution[attack_class] += 1
            else:
                attack_class = args.attack_class
                attack_name = BB84_CLASSES_LOCAL[attack_class]

            # Seed formula matches generate_bb84_dataset.py
            seed = 42 * 1000003 + attack_class * 97 + i
            rng = np.random.default_rng(seed)

            # Randomize parameters (same as training)
            randomized = randomize_attack_params(attack_name, rng)

            # Run BB84 simulation
            result = run_bb84_simulation(
                n_transmissions=args.n_transmissions,
                seed=seed,
                attack_type=randomized["attack_type"],
                attack_params=randomized["attack_params"],
                channel_type=randomized["channel_type"],
                channel_params=randomized["channel_params"],
                detection_efficiency=randomized["detection_efficiency"],
                dark_count_prob=randomized["dark_count_prob"],
                decoy_config=DECOY_CONFIG,
            )

            # Filter Bob's detections
            bob_detected_filtered = filter_bob_detected(result)

            # Extract 63 temporal-QBER features
            features_63 = extract_temporal_qber_features(
                sifted_alice=result.sifted_alice_bits,
                sifted_bob=result.sifted_bob_bits,
                bob_detected=bob_detected_filtered,
                sifted_alice_rect=result.sifted_alice_rect,
                sifted_bob_rect=result.sifted_bob_rect,
                sifted_alice_diag=result.sifted_alice_diag,
                sifted_bob_diag=result.sifted_bob_diag,
                loss_seq=getattr(result, "loss_seq", None),
                window_config=window_config,
                min_sifted_bits=args.min_sifted_bits,
                detection_efficiency=randomized["detection_efficiency"],
                dark_count_prob=randomized["dark_count_prob"],
                afterpulse_prob=0.0,
            )

            # Extract 5 monitoring features
            features_5 = extract_monitoring_features(
                result.bob_detected,
                result.bob_double_click,
                result.bob_empty_gate_click,
                pulse_intensity=result.pulse_intensity,
                intensities=result.decoy_intensities,
            )

            # Combine all 68 features
            all_features = {**features_63, **features_5}

            # Predict with all 6 models
            row = {
                "run_no": i,
                "timestamp": datetime.now().isoformat(),
                "attack_class": attack_class,
                "attack_name": attack_name,
            }

            # bb84_63 models (63 features)
            X_63 = slice_features(all_features, feat_63)
            for m in MODEL_NAMES:
                pred_name, conf = predict_single(models_63[m], X_63, BB84_CLASSES_LOCAL)
                key = f"bb8463_{m}"
                row[f"{key}_pred"] = pred_name
                row[f"{key}_conf"] = conf
                conf_sums[key] += conf
                if pred_name == attack_name:
                    correct_counts[key] += 1

            # bb84_monitors models (68 features)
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

            # Progress indicator
            if (i + 1) % max(1, args.n_samples // 10) == 0:
                print(f"  Completed {i + 1}/{args.n_samples} samples")

    # Print summary
    if random_mode:
        print_summary_random(args.n_samples, correct_counts, conf_sums, attack_distribution)
    else:
        print_summary(args.n_samples, attack_class, correct_counts, conf_sums)
    print(f"\nResults appended to: {output_path}")


if __name__ == "__main__":
    main()