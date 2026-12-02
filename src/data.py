"""Read the full CERN dataset and preserve official benchmark splits."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

META = ['EventId', 'Label', 'Weight', 'KaggleSet', 'KaggleWeight']

@dataclass
class Split:
    X: pd.DataFrame
    y: np.ndarray
    w: np.ndarray
    ids: np.ndarray


def load_data(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Dataset not found: {path}. See README.md.')
    df = pd.read_csv(path, compression='infer', skipinitialspace=True)
    df.columns = df.columns.str.strip()
    missing = set(META) - set(df.columns)
    if missing:
        raise ValueError(f'Missing {sorted(missing)}. Use the full CERN CSV, not Kaggle training.csv.')
    features = [c for c in df.columns if c.startswith(('PRI_', 'DER_'))]
    if len(features) != 30:
        raise ValueError(f'Expected 30 physics features; found {len(features)}.')
    if df.EventId.isna().any() or df.EventId.duplicated().any():
        raise ValueError('Missing or duplicate event IDs.')
    df['Label'] = df.Label.astype(str).str.strip()
    df['KaggleSet'] = df.KaggleSet.astype(str).str.strip()
    if not set(df.Label).issubset({'s','b'}) or not set(df.KaggleSet).issubset({'t','b','v','u'}):
        raise ValueError('Unexpected label or split code.')
    splits = {}
    for name, code in [('train','t'), ('validation','b'), ('test','v')]:
        sub = df.loc[df.KaggleSet == code]
        X = sub[features].apply(pd.to_numeric, errors='raise').replace(-999, np.nan).astype('float32').reset_index(drop=True)
        if np.isinf(X.to_numpy()).any():
            raise ValueError(f'Infinite feature values in {name}.')
        y = (sub.Label == 's').to_numpy(dtype=np.int8)
        w = sub.KaggleWeight.to_numpy(dtype=np.float64)
        if len(np.unique(y)) != 2 or not np.isfinite(w).all() or (w < 0).any() or any(w[y==k].sum() <= 0 for k in (0,1)):
            raise ValueError(f'Invalid labels or weights in {name}.')
        splits[name] = Split(X,y,w,sub.EventId.to_numpy())
    return splits


def training_weights(w):
    """Preserve relative physical weights while keeping mean loss weight at 1."""
    w = np.asarray(w, dtype=float)
    return w / w.mean()
