#!/usr/bin/env python3
"""
Generate static HTML report from BB84 predictions CSV.

Usage:
    uv run python scripts/generate_html_report.py --input results/predictions.csv --output results/predictions_report.html
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd


def get_model_columns(df: pd.DataFrame) -> list:
    """Extract model prediction column names."""
    pred_cols = [c for c in df.columns if c.endswith('_pred')]
    # Sort for consistent order: bb8463_* then bb84monitors_*
    pred_cols.sort(key=lambda x: (not x.startswith('bb8463'), x))
    return pred_cols


def compute_correctness(df: pd.DataFrame, pred_cols: list) -> pd.DataFrame:
    """Add correctness columns and row-level status."""
    df = df.copy()
    for col in pred_cols:
        df[f'{col}_correct'] = df[col] == df['attack_name']
    
    # Row status
    correct_matrix = df[[f'{c}_correct' for c in pred_cols]]
    df['n_correct'] = correct_matrix.sum(axis=1)
    df['row_status'] = pd.cut(
        df['n_correct'],
        bins=[-1, 0, 2, 4, 6],
        labels=['all-wrong', 'partial-correct', 'mostly-correct', 'all-correct']
    )
    return df


def compute_summary(df: pd.DataFrame, pred_cols: list) -> list:
    """Compute per-model summary statistics."""
    summary = []
    for col in pred_cols:
        model_name = col.replace('_pred', '').replace('bb8463_', 'bb84_63_').replace('bb84monitors_', 'bb84_monitors_')
        acc = df[f'{col}_correct'].mean() * 100
        avg_conf = df[col.replace('_pred', '_conf')].mean()
        correct_count = int(df[f'{col}_correct'].sum())
        total = len(df)
        summary.append({
            'name': model_name,
            'accuracy': acc,
            'avg_conf': avg_conf,
            'correct': correct_count,
            'total': total,
        })
    return summary


def confidence_bg(conf: float) -> str:
    """CSS gradient for confidence cell (yellow to green)."""
    pct = max(0, min(100, conf * 100))
    return f"linear-gradient(90deg, #fff3cd {100-pct}%, #d4edda {100-pct}%)"


def generate_html(df: pd.DataFrame, pred_cols: list, summary: list, 
                  input_path: str, output_path: str) -> str:
    """Generate complete HTML report."""
    
    # Build table rows
    rows_html = []
    for _, row in df.iterrows():
        status_class = row['row_status']
        cells = [
            f'<td>{row["run_no"]}</td>',
            f'<td>{row["timestamp"]}</td>',
            f'<td>{row["attack_name"]}</td>',
        ]
        for col in pred_cols:
            is_correct = row[f'{col}_correct']
            conf = row[col.replace('_pred', '_conf')]
            pred_val = row[col]
            
            pred_bg = "#d4edda" if is_correct else "#f8d7da"
            pred_color = "#155724" if is_correct else "#721c24"
            conf_bg = confidence_bg(conf)
            
            cells.append(
                f'<td style="background:{pred_bg};color:{pred_color};font-weight:600">{pred_val}</td>'
                f'<td style="background:{conf_bg}">{conf:.3f}</td>'
            )
        rows_html.append(f'<tr class="{status_class}">{"".join(cells)}</tr>')
    
    table_rows = "\n".join(rows_html)
    
    # Build summary cards
    cards_html = []
    for s in summary:
        cards_html.append(f"""
        <div class="card">
            <h4>{s['name']}</h4>
            <p class="stat">Accuracy: <strong>{s['accuracy']:.1f}%</strong> ({s['correct']}/{s['total']})</p>
            <p class="stat">Avg Confidence: <strong>{s['avg_conf']:.3f}</strong></p>
        </div>""")
    
    summary_html = "\n".join(cards_html)
    
    # Table headers
    headers = ['<th>Run</th>', '<th>Timestamp</th>', '<th>Attack</th>']
    for col in pred_cols:
        display_name = col.replace('_pred', '').replace('bb8463_', '63-').replace('bb84monitors_', 'Mon-')
        headers.append(f'<th>{display_name}</th>')
        headers.append('<th>Conf</th>')
    header_row = "".join(headers)
    
    # Metadata
    total_runs = len(df)
    attack_name = df['attack_name'].iloc[0] if total_runs > 0 else 'N/A'
    attack_class = df['attack_class'].iloc[0] if total_runs > 0 else 'N/A'
    gen_time = datetime.now().isoformat(timespec='seconds')
    
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BB84 Attack Prediction Report</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 20px; background: #fafafa; color: #333; }}
        .container {{ max-width: 1600px; margin: 0 auto; background: white; padding: 24px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
        h1 {{ margin: 0 0 8px; font-size: 1.8rem; color: #1a1a1a; }}
        .meta {{ color: #666; margin-bottom: 24px; font-size: 0.9rem; }}
        .meta span {{ margin-right: 24px; }}
        .meta strong {{ color: #333; }}
        
        /* Summary cards */
        .cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }}
        .card {{ flex: 1; min-width: 200px; padding: 16px; border-radius: 8px; background: #f8f9fa; border: 1px solid #e9ecef; }}
        .card h4 {{ margin: 0 0 12px; font-size: 0.95rem; color: #495057; font-weight: 600; }}
        .stat {{ margin: 4px 0; font-size: 0.9rem; }}
        .stat strong {{ color: #212529; }}
        
        /* Table */
        .table-wrapper {{ overflow-x: auto; }}
        table {{ border-collapse: collapse; width: 100%; font-size: 0.8rem; }}
        th, td {{ border: 1px solid #dee2e6; padding: 8px 10px; text-align: center; white-space: nowrap; }}
        th {{ background: #212529; color: white; font-weight: 500; position: sticky; top: 0; z-index: 1; }}
        th:first-child, td:first-child {{ min-width: 50px; }}
        th:nth-child(2), td:nth-child(2) {{ min-width: 160px; }}
        th:nth-child(3), td:nth-child(3) {{ min-width: 160px; }}
        
        /* Row status highlights */
        tr.all-correct {{ background: #e8f5e9; }}
        tr.mostly-correct {{ background: #f1f8e9; }}
        tr.partial-correct {{ background: #fff8e1; }}
        tr.all-wrong {{ background: #fdecea; }}
        
        /* Hover */
        tbody tr:hover {{ background: #e3f2fd !important; }}
        
        /* Confidence gradient legend */
        .legend {{ display: flex; gap: 16px; margin-top: 16px; padding: 12px; background: #f8f9fa; border-radius: 6px; font-size: 0.8rem; flex-wrap: wrap; }}
        .legend-item {{ display: flex; align-items: center; gap: 8px; }}
        .legend-swatch {{ width: 80px; height: 16px; border: 1px solid #ddd; border-radius: 3px; }}
        
        /* Responsive */
        @media (max-width: 800px) {{
            .container {{ padding: 12px; }}
            th, td {{ padding: 6px 8px; font-size: 0.7rem; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>BB84 Attack Prediction Report</h1>
        <div class="meta">
            <span>Generated: <strong>{gen_time}</strong></span>
            <span>Total Runs: <strong>{total_runs}</strong></span>
            <span>Attack: <strong>{attack_name} ({attack_class})</strong></span>
            <span>Source: <strong>{input_path}</strong></span>
        </div>
        
        <div class="cards">
            {summary_html}
        </div>
        
        <div class="table-wrapper">
            <table>
                <thead>
                    <tr>{header_row}</tr>
                </thead>
                <tbody>
                    {table_rows}
                </tbody>
            </table>
        </div>
        
        <div class="legend">
            <div class="legend-item">
                <span>Prediction Correct:</span>
                <span class="legend-swatch" style="background:#d4edda"></span>
                <span>Green</span>
            </div>
            <div class="legend-item">
                <span>Prediction Wrong:</span>
                <span class="legend-swatch" style="background:#f8d7da"></span>
                <span>Red</span>
            </div>
            <div class="legend-item">
                <span>Confidence:</span>
                <span class="legend-swatch" style="background:linear-gradient(90deg, #fff3cd, #d4edda)"></span>
                <span>Yellow → Green</span>
            </div>
            <div class="legend-item">
                <span>Row: All Correct</span>
                <span class="legend-swatch" style="background:#e8f5e9"></span>
            </div>
            <div class="legend-item">
                <span>Row: Mostly Correct</span>
                <span class="legend-swatch" style="background:#f1f8e9"></span>
            </div>
            <div class="legend-item">
                <span>Row: Partial</span>
                <span class="legend-swatch" style="background:#fff8e1"></span>
            </div>
            <div class="legend-item">
                <span>Row: All Wrong</span>
                <span class="legend-swatch" style="background:#fdecea"></span>
            </div>
        </div>
    </div>
</body>
</html>"""
    return html


def main():
    parser = argparse.ArgumentParser(description="Generate HTML report from BB84 predictions CSV")
    parser.add_argument("--input", type=str, default="results/predictions.csv",
                        help="Input CSV path (default: results/predictions.csv)")
    parser.add_argument("--output", type=str, default="results/predictions_report.html",
                        help="Output HTML path (default: results/predictions_report.html)")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading {input_path}...")
    df = pd.read_csv(input_path)

    if df.empty:
        print("Error: CSV is empty", file=sys.stderr)
        sys.exit(1)

    pred_cols = get_model_columns(df)
    if not pred_cols:
        print("Error: No prediction columns found (expected *_pred columns)", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(pred_cols)} models: {', '.join(pred_cols)}")

    df = compute_correctness(df, pred_cols)
    summary = compute_summary(df, pred_cols)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = generate_html(df, pred_cols, summary, str(input_path), str(output_path))
    output_path.write_text(html)

    print(f"Report written to {output_path}")
    print(f"Open in browser: file://{output_path.absolute()}")


if __name__ == "__main__":
    main()