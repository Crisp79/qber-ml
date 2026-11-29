"""
BB84 dataset generation and loading.

Provides functionality to generate BB84 simulation datasets for ML training.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import asdict

from ..simulator.bb84 import BB84Result, run_bb84_simulation
from ..simulator.session import SessionConfig, run_session, SessionResult


def generate_bb84_dataset(
    n_sessions: int = 100,
    n_transmissions: int = 100000,
    seeds: Optional[List[int]] = None,
    channel_type: str = "ideal",
    channel_params: Optional[dict] = None,
    output_dir: Optional[str] = None,
    progress_callback=None,
) -> List[SessionResult]:
    """
    Generate multiple BB84 sessions as a dataset.
    
    Args:
        n_sessions: Number of sessions to generate
        n_transmissions: Transmissions per session
        seeds: Optional list of seeds (length n_sessions)
        channel_type: Channel type
        channel_params: Channel parameters
        output_dir: Optional directory to save CSV files
        progress_callback: Optional callback(session_idx, total)
        
    Returns:
        List of SessionResult
    """
    if seeds is None:
        seeds = [None] * n_sessions
    elif len(seeds) != n_sessions:
        raise ValueError(f"seeds length {len(seeds)} != n_sessions {n_sessions}")
    
    configs = []
    for i in range(n_sessions):
        config = SessionConfig(
            n_transmissions=n_transmissions,
            seed=seeds[i],
            channel_type=channel_type,
            channel_params=channel_params,
        )
        configs.append(config)
    
    results = []
    for i, config in enumerate(configs):
        if progress_callback:
            progress_callback(i, n_sessions)
        result = run_session(config)
        results.append(result)
        
        if output_dir:
            _save_session_csv(result, Path(output_dir) / f"session_{i:04d}.csv")
    
    return results


def _save_session_csv(result: SessionResult, path: Path):
    """Save a session result as CSV."""
    bb84 = result.bb84_result
    
    # Create DataFrame with one row per sifted bit
    df = pd.DataFrame({
        'alice_bit': bb84.sifted_alice_bits,
        'bob_bit': bb84.sifted_bob_bits,
        'error': (bb84.sifted_alice_bits != bb84.sifted_bob_bits).astype(int),
    })
    
    # Add window index
    n_sifted = len(bb84.sifted_alice_bits)
    window_size = result.session_config.window_size
    n_windows = max(1, n_sifted // window_size)
    
    window_indices = np.empty(n_sifted, dtype=int)
    for w in range(n_windows):
        start = w * window_size
        end = min((w + 1) * window_size, n_sifted)
        window_indices[start:end] = w
    df['window_index'] = window_indices
    
    # Add session metadata as attributes
    df.attrs['session_config'] = {
        'n_transmissions': result.session_config.n_transmissions,
        'window_size': result.session_config.window_size,
        'seed': result.session_config.seed,
        'channel_type': result.session_config.channel_type,
    }
    df.attrs['qber'] = bb84.qber
    df.attrs['sifted_key_length'] = bb84.sifted_key_length
    df.attrs['sifting_efficiency'] = bb84.sifting_efficiency
    
    df.to_csv(path, index=False)


def load_bb84_dataset(csv_path: str) -> pd.DataFrame:
    """Load a BB84 dataset from CSV."""
    return pd.read_csv(csv_path)


def dataset_to_features_labels(
    df: pd.DataFrame,
    window_size: int = 50,
    stride: int = 25,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Convert BB84 session DataFrame to ML features and labels.
    
    Args:
        df: Session DataFrame
        window_size: Size of temporal windows
        stride: Stride between windows
        
    Returns:
        X: Feature matrix (n_windows, n_features)
        y: Labels (n_windows,) - 0 for clean, 1 for attack
        feature_names: List of feature names
    """
    from ..features import extract_temporal_qber_features
    
    # For Phase 1 (ideal channel), all windows are "clean"
    # This is a placeholder - real features will be implemented in temporal/ module
    
    n_sifted = len(df)
    n_windows = max(1, (n_sifted - window_size) // stride + 1)
    
    features = []
    for w in range(n_windows):
        start = w * stride
        end = min(start + window_size, n_sifted)
        
        window_errors = df['error'].iloc[start:end].values
        qber = np.mean(window_errors) if len(window_errors) > 0 else 0.0
        
        # Basic features for now
        feat = {
            'qber': qber,
            'window_length': len(window_errors),
            'error_count': int(np.sum(window_errors)),
        }
        features.append(feat)
    
    X = np.array([[f['qber'], f['window_length'], f['error_count']] for f in features])
    y = np.zeros(len(features), dtype=int)  # All clean for Phase 1
    feature_names = ['qber', 'window_length', 'error_count']
    
    return X, y, feature_names


def create_bb84_datasets(
    output_dir: str,
    n_sessions: int = 100,
    n_transmissions: int = 100000,
    channel_types: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
) -> Dict[str, List[Path]]:
    """
    Create comprehensive BB84 datasets for ML training.
    
    Args:
        output_dir: Output directory
        n_sessions: Sessions per channel type
        n_transmissions: Transmissions per session
        channel_types: List of channel types to simulate
        seeds: Optional seeds
        
    Returns:
        Dictionary mapping channel_type to list of CSV paths
    """
    channel_types = channel_types or ['ideal', 'depolarizing', 'phase_flip', 'amplitude_damping']
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_paths = {}
    
    for ch_type in channel_types:
        ch_dir = output_path / ch_type
        ch_dir.mkdir(parents=True, exist_ok=True)
        
        ch_params = _get_default_channel_params(ch_type)
        
        paths = []
        for i in range(n_sessions):
            seed = seeds[i] if seeds else None
            result = run_bb84_simulation(
                n_transmissions=n_transmissions,
                seed=seed,
                channel_type=ch_type,
                channel_params=ch_params,
            )
            
            csv_path = ch_dir / f"session_{i:04d}.csv"
            _save_session_bb84_csv(result, csv_path)
            paths.append(csv_path)
        
        all_paths[ch_type] = paths
    
    return all_paths


def _get_default_channel_params(channel_type: str) -> dict:
    """Get default parameters for a channel type."""
    if channel_type == 'depolarizing':
        return {'depolarizing_prob': 0.02}
    elif channel_type == 'phase_flip':
        return {'phase_flip_prob': 0.02}
    elif channel_type == 'amplitude_damping':
        return {'damping_gamma': 0.02}
    return {}


def _save_session_bb84_csv(result: BB84Result, path: Path):
    """Save BB84Result as CSV."""
    df = pd.DataFrame({
        'alice_bit': result.sifted_alice_bits,
        'bob_bit': result.sifted_bob_bits,
        'error': (result.sifted_alice_bits != result.sifted_bob_bits).astype(int),
    })
    df.to_csv(path, index=False)