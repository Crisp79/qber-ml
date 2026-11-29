#!/usr/bin/env python3
"""
Build Comprehensive BB84 Eavesdropping Detection Report

Generates PDF from LaTeX using tectonic.

Usage:
    uv run python scripts/build_compre_report.py
    uv run python scripts/build_compre_report.py --output ./my_report.pdf
    uv run python scripts/build_compre_report.py --clean
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
COMPRE_DIR = PROJECT_ROOT / "compre_report"
RESULTS_BB84_63 = PROJECT_ROOT / "results" / "bb84_63"
RESULTS_BB84_MON = PROJECT_ROOT / "results" / "bb84_monitors"
MODELS_BB84_63 = PROJECT_ROOT / "models" / "bb84_63"
MODELS_BB84_MON = PROJECT_ROOT / "models" / "bb84_monitors"


def check_requirements():
    """Check for required files and tectonic installation."""
    errors = []
    warnings = []

    required_files = [
        COMPRE_DIR / "main.tex",
        COMPRE_DIR / "references.bib",
        COMPRE_DIR / "paper_metrics.json",
        RESULTS_BB84_63 / "evaluation_results.json",
        RESULTS_BB84_MON / "evaluation_results.json",
    ]
    for f in required_files:
        if not f.exists():
            errors.append(f"Missing required file: {f}")

    try:
        result = subprocess.run(["tectonic", "--version"], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            errors.append("tectonic not found in PATH. Install from https://tectonic-typesetting.github.io/")
        else:
            print(f"Found tectonic: {result.stdout.strip()}")
    except FileNotFoundError:
        errors.append("tectonic not found in PATH. Install from https://tectonic-typesetting.github.io/")
    except Exception as e:
        errors.append(f"Error checking tectonic: {e}")

    figure_dir = COMPRE_DIR / "figures"
    expected_figs = [
        "bb84_63_rf_confusion_matrix.png",
        "bb84_63_xgboost_confusion_matrix.png",
        "bb84_63_svm_rbf_confusion_matrix.png",
        "bb84_monitors_rf_confusion_matrix.png",
        "bb84_monitors_xgboost_confusion_matrix.png",
        "bb84_monitors_svm_rbf_confusion_matrix.png",
        "bb84_63_random_forest_shap_summary.png",
        "bb84_63_xgboost_shap_summary.png",
        "bb84_monitors_random_forest_shap_summary.png",
        "bb84_monitors_xgboost_shap_summary.png",
        "bb84_monitors_xgboost_shap_beeswarm.png",
        "bb84_63_random_forest_ablation.png",
        "bb84_63_xgboost_ablation.png",
        "bb84_monitors_random_forest_ablation.png",
        "bb84_monitors_xgboost_ablation.png",
    ]
    for fig in expected_figs:
        src_63 = RESULTS_BB84_63 / fig.replace("monitors_", "").replace("bb84_63_", "")
        src_mon = RESULTS_BB84_MON / fig.replace("bb84_monitors_", "").replace("bb84_63_", "")
        if not src_63.exists() and not src_mon.exists():
            warnings.append(f"Missing figure source: {fig}")

    return errors, warnings


def copy_figures(clean=False):
    """Copy and rename figures from results to compre_report/figures."""
    dst_dir = COMPRE_DIR / "figures"
    
    if clean and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    fig_mapping = {}
    
    for fig in RESULTS_BB84_63.glob("*.png"):
        base = fig.name
        if base.startswith("random_forest_"):
            suffix = base[len("random_forest_"):]
            if suffix.startswith("confusion_matrix") or suffix.startswith("per_class_f1"):
                fig_mapping[fig] = f"bb84_63_rf_{suffix}"
            elif suffix.startswith("shap_summary") or suffix.startswith("shap_beeswarm") or suffix.startswith("ablation"):
                fig_mapping[fig] = f"bb84_63_random_forest_{suffix}"
            else:
                fig_mapping[fig] = f"bb84_63_rf_{suffix}"
        elif base.startswith("xgboost_"):
            suffix = base[len("xgboost_"):]
            if suffix.startswith("confusion_matrix") or suffix.startswith("per_class_f1"):
                fig_mapping[fig] = f"bb84_63_xgboost_{suffix}"
            elif suffix.startswith("shap_summary") or suffix.startswith("shap_beeswarm") or suffix.startswith("ablation"):
                fig_mapping[fig] = f"bb84_63_xgboost_{suffix}"
            else:
                fig_mapping[fig] = f"bb84_63_xgboost_{suffix}"
        elif base.startswith("svm_rbf_"):
            suffix = base[len("svm_rbf_"):]
            if suffix.startswith("confusion_matrix") or suffix.startswith("per_class_f1"):
                fig_mapping[fig] = f"bb84_63_svm_rbf_{suffix}"
            elif suffix.startswith("shap_summary") or suffix.startswith("shap_beeswarm") or suffix.startswith("ablation"):
                fig_mapping[fig] = f"bb84_63_svm_rbf_{suffix}"
            else:
                fig_mapping[fig] = f"bb84_63_svm_rbf_{suffix}"
    
    for fig in RESULTS_BB84_MON.glob("*.png"):
        base = fig.name
        if base.startswith("random_forest_"):
            suffix = base[len("random_forest_"):]
            if suffix.startswith("confusion_matrix") or suffix.startswith("per_class_f1"):
                fig_mapping[fig] = f"bb84_monitors_rf_{suffix}"
            elif suffix.startswith("shap_summary") or suffix.startswith("shap_beeswarm") or suffix.startswith("ablation"):
                fig_mapping[fig] = f"bb84_monitors_random_forest_{suffix}"
            else:
                fig_mapping[fig] = f"bb84_monitors_rf_{suffix}"
        elif base.startswith("xgboost_"):
            suffix = base[len("xgboost_"):]
            if suffix.startswith("confusion_matrix") or suffix.startswith("per_class_f1"):
                fig_mapping[fig] = f"bb84_monitors_xgboost_{suffix}"
            elif suffix.startswith("shap_summary") or suffix.startswith("shap_beeswarm") or suffix.startswith("ablation"):
                fig_mapping[fig] = f"bb84_monitors_xgboost_{suffix}"
            else:
                fig_mapping[fig] = f"bb84_monitors_xgboost_{suffix}"
        elif base.startswith("svm_rbf_"):
            suffix = base[len("svm_rbf_"):]
            if suffix.startswith("confusion_matrix") or suffix.startswith("per_class_f1"):
                fig_mapping[fig] = f"bb84_monitors_svm_rbf_{suffix}"
            elif suffix.startswith("shap_summary") or suffix.startswith("shap_beeswarm") or suffix.startswith("ablation"):
                fig_mapping[fig] = f"bb84_monitors_svm_rbf_{suffix}"
            else:
                fig_mapping[fig] = f"bb84_monitors_svm_rbf_{suffix}"

    copied = 0
    for src, dst_name in fig_mapping.items():
        shutil.copy2(src, dst_dir / dst_name)
        copied += 1

    logo_src = PROJECT_ROOT / "report" / "figures" / "bits_logo.png"
    if logo_src.exists():
        shutil.copy2(logo_src, dst_dir / "bits_logo.png")
        copied += 1
    else:
        print("WARNING: bits_logo.png not found in report/figures/")

    print(f"Copied {copied} figures to {dst_dir}")
    return copied > 0


def load_evaluation_results():
    """Load both evaluation results JSON files."""
    with open(RESULTS_BB84_63 / "evaluation_results.json") as f:
        data_63 = json.load(f)
    with open(RESULTS_BB84_MON / "evaluation_results.json") as f:
        data_mon = json.load(f)
    with open(COMPRE_DIR / "paper_metrics.json") as f:
        paper = json.load(f)["paper"]
    return data_63, data_mon, paper


def fmt(val, precision=4):
    """Format float for LaTeX."""
    if isinstance(val, float):
        return f"{val:.{precision}f}"
    return str(val)


def generate_tables(data_63, data_mon, paper):
    """Generate all dynamic LaTeX tables."""
    gen_dir = COMPRE_DIR / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    model_short = {"random_forest": "rf", "xgboost": "xgb", "svm_rbf": "svm"}
    models = ["random_forest", "xgboost", "svm_rbf"]
    class_order = ["normal", "intercept_resend", "photon_number_splitting", "beam_splitting",
                   "time_shift", "trojan_horse", "quantum_cloning", "fake_state"]
    class_short = {"normal": "normal", "intercept_resend": "ir", "photon_number_splitting": "pns",
                   "beam_splitting": "bs", "time_shift": "ts", "trojan_horse": "th",
                   "quantum_cloning": "qc", "fake_state": "fs"}

    def get_metric(data, model, key, default=0.0):
        return data["models"].get(model, {}).get(key, default)

    def get_per_class_f1(data, model, class_name, default=0.0):
        model_data = data["models"].get(model, {})
        # Current schema: model_data["per_class"][cls]["f1"];
        # legacy fallback: model_data["evaluation"]["per_class"][cls]["f1"]
        per_class = model_data.get("per_class") or model_data.get("evaluation", {}).get("per_class", {})
        return per_class.get(class_name, {}).get("f1", default)

    def get_confusion_count(data, model, true_idx, pred_idx):
        model_data = data["models"].get(model, {})
        cm = model_data.get("confusion_matrix") or model_data.get("evaluation", {}).get("confusion_matrix", [])
        if cm and true_idx < len(cm) and pred_idx < len(cm[0]):
            return cm[true_idx][pred_idx]
        return 0

    def get_class_count(data, model, class_idx):
        model_data = data["models"].get(model, {})
        cm = model_data.get("confusion_matrix") or model_data.get("evaluation", {}).get("confusion_matrix", [])
        if cm and class_idx < len(cm):
            return sum(cm[class_idx])
        return 600

    def write_table(name, content):
        (gen_dir / f"{name}.tex").write_text(content)

    # ===== Overall results tables =====
    for model in models:
        short = model_short[model]
        m63 = data_63["models"][model]
        mmon = data_mon["models"][model]
        write_table(f"bb84_63_{short}_acc", fmt(m63.get("test_accuracy", 0)))
        write_table(f"bb84_mon_{short}_acc", fmt(mmon.get("test_accuracy", 0)))
        write_table(f"bb84_63_{short}_f1", fmt(m63.get("test_macro_f1", 0)))
        write_table(f"bb84_mon_{short}_f1", fmt(mmon.get("test_macro_f1", 0)))
        write_table(f"bb84_63_{short}_auc", fmt(m63.get("test_roc_auc", 0)))
        write_table(f"bb84_mon_{short}_auc", fmt(mmon.get("test_roc_auc", 0)))

    # ===== Per-class F1 =====
    for cls in class_order:
        cls_short = class_short[cls]
        for model in models:
            short = model_short[model]
            write_table(f"f1_{cls_short}_63_{short}", fmt(get_per_class_f1(data_63, model, cls)))
            write_table(f"f1_{cls_short}_mon_{short}", fmt(get_per_class_f1(data_mon, model, cls)))

    # ===== Confusion matrix values for hardest pairs (XGBoost) =====
    n_per_class_63 = get_class_count(data_63, "xgboost", 3)
    n_per_class_mon = get_class_count(data_mon, "xgboost", 3)

    # Beam Splitting (3) -> Normal (0)
    bs_normal_63 = get_confusion_count(data_63, "xgboost", 3, 0)
    bs_normal_mon = get_confusion_count(data_mon, "xgboost", 3, 0)
    write_table("conf_bs_normal", str(bs_normal_63))
    write_table("conf_bs_normal_pct", fmt(bs_normal_63 / n_per_class_63 * 100, 1))
    write_table("conf_bs_normal_63", str(bs_normal_63))
    write_table("conf_bs_normal_mon", str(bs_normal_mon))
    write_table("conf_bs_normal_red", fmt((bs_normal_63 - bs_normal_mon) / n_per_class_63 * 100, 1))

    # PNS (2) -> Beam Splitting (3)
    pns_bs_63 = get_confusion_count(data_63, "xgboost", 2, 3)
    pns_bs_mon = get_confusion_count(data_mon, "xgboost", 2, 3)
    write_table("conf_pns_bs", str(pns_bs_63))
    write_table("conf_pns_bs_pct", fmt(pns_bs_63 / n_per_class_63 * 100, 1))
    write_table("conf_pns_bs_63", str(pns_bs_63))
    write_table("conf_pns_bs_mon", str(pns_bs_mon))
    write_table("conf_pns_bs_red", fmt((pns_bs_63 - pns_bs_mon) / n_per_class_63 * 100, 1))

    # Normal (0) -> Beam Splitting (3)
    normal_bs_63 = get_confusion_count(data_63, "xgboost", 0, 3)
    normal_bs_mon = get_confusion_count(data_mon, "xgboost", 0, 3)
    write_table("conf_normal_bs", str(normal_bs_63))
    write_table("conf_normal_bs_pct", fmt(normal_bs_63 / n_per_class_63 * 100, 1))
    write_table("conf_normal_bs_63", str(normal_bs_63))
    write_table("conf_normal_bs_mon", str(normal_bs_mon))
    write_table("conf_normal_bs_red", fmt((normal_bs_63 - normal_bs_mon) / n_per_class_63 * 100, 1))

    # Time-Shift (4) -> Intercept-Resend (1)
    ts_ir = get_confusion_count(data_63, "xgboost", 4, 1)
    write_table("conf_ts_ir", str(ts_ir))
    write_table("conf_ts_ir_pct", fmt(ts_ir / n_per_class_63 * 100, 1))

    # Fake State (7) -> Trojan Horse (5)
    fs_th = get_confusion_count(data_63, "xgboost", 7, 5)
    write_table("conf_fs_th", str(fs_th))
    write_table("conf_fs_th_pct", fmt(fs_th / n_per_class_63 * 100, 1))

    # Intercept-Resend (1) -> Quantum Cloning (6) - remaining weak spot
    ir_qc_63 = get_confusion_count(data_63, "xgboost", 1, 6)
    ir_qc_mon = get_confusion_count(data_mon, "xgboost", 1, 6)
    write_table("conf_ir_qc_63", str(ir_qc_63))
    write_table("conf_ir_qc_mon", str(ir_qc_mon))

    # ===== Monitoring confusion reduction (F1) =====
    bs_63 = get_per_class_f1(data_63, "xgboost", "beam_splitting")
    bs_mon = get_per_class_f1(data_mon, "xgboost", "beam_splitting")
    write_table("f1_bs_improvement", fmt((bs_mon - bs_63) * 100, 1))

    pns_63 = get_per_class_f1(data_63, "xgboost", "photon_number_splitting")
    pns_mon = get_per_class_f1(data_mon, "xgboost", "photon_number_splitting")
    write_table("f1_pns_improvement", fmt((pns_mon - pns_63) * 100, 1))

    # Missing tables for hardest_attacks.tex
    write_table("bs_normal_improvement", fmt((bs_normal_63 - bs_normal_mon) / n_per_class_63 * 100, 1))
    write_table("pns_bs_improvement", fmt((pns_bs_63 - pns_bs_mon) / n_per_class_63 * 100, 1))

    # ===== Monitoring features improvement table =====
    for model in models:
        short = model_short[model]
        acc_63 = get_metric(data_63, model, "test_accuracy")
        acc_mon = get_metric(data_mon, model, "test_accuracy")
        f1_63 = get_metric(data_63, model, "test_macro_f1")
        f1_mon = get_metric(data_mon, model, "test_macro_f1")
        bs_63 = get_per_class_f1(data_63, model, "beam_splitting")
        bs_mon = get_per_class_f1(data_mon, model, "beam_splitting")
        pns_63 = get_per_class_f1(data_63, model, "photon_number_splitting")
        pns_mon = get_per_class_f1(data_mon, model, "photon_number_splitting")

        write_table(f"{short}_acc_improvement", fmt((acc_mon - acc_63) * 100, 1))
        write_table(f"{short}_f1_improvement", fmt((f1_mon - f1_63) * 100, 1))
        write_table(f"{short}_bs_improvement", fmt((bs_mon - bs_63) * 100, 1))
        write_table(f"{short}_pns_improvement", fmt((pns_mon - pns_63) * 100, 1))

    # ===== Paper comparison per-class =====
    for cls in class_order:
        cls_short = class_short[cls]
        for model in ["random_forest", "xgboost", "svm_rbf"]:
            paper_val = paper["per_class_f1"][cls].get(model, 0)
            write_table(f"paper_f1_{cls_short}_{model_short[model]}", fmt(paper_val, 3))

    # Paper overall metrics
    for model in ["random_forest", "xgboost", "svm_rbf"]:
        short = model_short[model]
        write_table(f"paper_{short}_acc", fmt(paper["results"]["bb84_63"][model]["accuracy"], 4))
        write_table(f"paper_{short}_f1", fmt(paper["results"]["bb84_63"][model]["macro_f1"], 4))
        write_table(f"paper_{short}_acc_std", fmt(paper["results"]["bb84_63"][model].get("accuracy_std", 0), 4))
        write_table(f"paper_{short}_f1_std", fmt(paper["results"]["bb84_63"][model].get("macro_f1_std", 0), 4))

    # Our experiment CV std metrics
    for model in ["random_forest", "xgboost", "svm_rbf"]:
        short = model_short[model]
        m63 = data_63["models"][model]
        mmon = data_mon["models"][model]
        write_table(f"bb84_63_{short}_acc_std", fmt(m63.get("cv_std", 0), 4))
        write_table(f"bb84_63_{short}_f1_std", fmt(m63.get("cv_macro_f1_std", 0), 4))
        write_table(f"bb84_mon_{short}_acc_std", fmt(mmon.get("cv_std", 0), 4))
        write_table(f"bb84_mon_{short}_f1_std", fmt(mmon.get("cv_macro_f1_std", 0), 4))

    # ===== SHAP Feature Importance Tables =====
    def load_shap_results(exp_dir):
        shap_data = {}
        for model in ["random_forest", "xgboost"]:
            shap_file = exp_dir / f"{model}_shap_results.json"
            if shap_file.exists():
                with open(shap_file) as f:
                    shap_data[model] = json.load(f)
        return shap_data

    def escape_latex_underscore(text):
        """Escape underscores for LaTeX."""
        return text.replace("_", r"\_")

    def get_shap_global_top_features(shap_data, model, top_k=5):
        if model not in shap_data:
            return []
        top_features = shap_data[model].get("top_features", [])
        return [escape_latex_underscore(f) for f, _ in top_features[:top_k]]

    shap_63 = load_shap_results(RESULTS_BB84_63)
    shap_mon = load_shap_results(RESULTS_BB84_MON)

    # Generate SHAP tables for BB84_Monitors (global top-5 per tree model).
    # Per-model files (shap_{rf,xgb}_*) feed the model-comparison table;
    # legacy per-class aliases (shap_{cls}_*) are kept for compatibility.
    for model_key, short in [("random_forest", "rf"), ("xgboost", "xgb")]:
        if model_key in shap_mon:
            top_features = get_shap_global_top_features(shap_mon, model_key, 5)
            for i, feat in enumerate(top_features):
                write_table(f"shap_{short}_{i+1}", feat)
            for i in range(len(top_features), 5):
                write_table(f"shap_{short}_{i+1}", "")
    if "xgboost" in shap_mon:
        top_features = get_shap_global_top_features(shap_mon, "xgboost", 5)
        for cls in class_order:
            cls_short = class_short[cls]
            for i, feat in enumerate(top_features):
                write_table(f"shap_{cls_short}_{i+1}", feat)
            for i in range(len(top_features), 5):
                write_table(f"shap_{cls_short}_{i+1}", "")

    # ===== Confusion reduction percentages for hardest pairs =====
    # The review says beam splitting -> normal is NOT the top confusion
    # Let's compute the top 5 confusion pairs for XGBoost BB84_63
    def get_top_confusion_pairs(data, model, top_k=5):
        model_data = data["models"].get(model, {})
        cm = model_data.get("confusion_matrix") or model_data.get("evaluation", {}).get("confusion_matrix", [])
        pairs = []
        for true_idx in range(len(cm)):
            for pred_idx in range(len(cm[0])):
                if true_idx != pred_idx and cm[true_idx][pred_idx] > 0:
                    pairs.append((true_idx, pred_idx, cm[true_idx][pred_idx]))
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs[:top_k]

    # Get top confusion pairs for BB84_63 XGBoost
    top_pairs_63 = get_top_confusion_pairs(data_63, "xgboost", 5)
    idx_to_class = class_order
    
    for i, (true_idx, pred_idx, count) in enumerate(top_pairs_63):
        true_name = idx_to_class[true_idx]
        pred_name = idx_to_class[pred_idx]
        true_short = class_short[true_name]
        pred_short = class_short[pred_name]
        write_table(f"top_conf_{i+1}_true", true_short)
        write_table(f"top_conf_{i+1}_pred", pred_short)
        write_table(f"top_conf_{i+1}_count", str(count))
        write_table(f"top_conf_{i+1}_pct", fmt(count / 600 * 100, 1))

    print(f"Generated tables in {gen_dir}")


def compile_latex():
    """Compile LaTeX with tectonic."""
    print("Compiling LaTeX with tectonic...")
    try:
        result = subprocess.run(
            ["tectonic", "main.tex", "--outdir", "generated", "--reruns", "2", "--keep-intermediates"],
            cwd=COMPRE_DIR,
            capture_output=True,
            text=True,
            timeout=300
        )
        if result.returncode != 0:
            print("Tectonic failed:")
            print(result.stdout)
            print(result.stderr)
            return False
        
        pdf_path = COMPRE_DIR / "generated" / "main.pdf"
        if pdf_path.exists():
            print(f"PDF generated: {pdf_path}")
            return True
        else:
            print("PDF not found after compilation")
            return False
    except subprocess.TimeoutExpired:
        print("Tectonic timed out")
        return False
    except Exception as e:
        print(f"Compilation error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Build Comprehensive BB84 Report")
    parser.add_argument("--output", type=str, help="Custom output PDF path")
    parser.add_argument("--clean", action="store_true", help="Clean rebuild (regenerate figures)")
    args = parser.parse_args()

    print("=" * 60)
    print("QBER-ML Comprehensive Report Builder")
    print("=" * 60)

    errors, warnings = check_requirements()
    for w in warnings:
        print(f"WARNING: {w}")
    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    if not copy_figures(clean=args.clean):
        print("WARNING: No figures copied")

    data_63, data_mon, paper = load_evaluation_results()
    generate_tables(data_63, data_mon, paper)

    if not compile_latex():
        sys.exit(1)

    pdf_path = COMPRE_DIR / "generated" / "main.pdf"
    if args.output:
        out_path = Path(args.output).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_path, out_path)
        print(f"Copied PDF to: {out_path}")
        pdf_path = out_path

    print("=" * 60)
    print(f"Report generated successfully: {pdf_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()