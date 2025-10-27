# src/utils/preprocessing.py
"""
Preprocessing helpers for DeepCSAT.

All functions are named and importable so pipelines that reference them
can be pickled/unpickled safely.
"""

import numpy as np
import pandas as pd
from typing import Any

def force_text_array(X: Any) -> np.ndarray:
    """
    Convert input (Series or array-like) to a 1D numpy array of strings.
    Normalizes None/nan/None-like to empty string.
    """
    try:
        arr = np.array(X).ravel()
    except Exception:
        arr = np.array(X)

    out = []
    for v in arr:
        if v is None:
            out.append("")
            continue
        s = str(v).strip()
        if s.lower() in {"nan", "none", ""}:
            out.append("")
        else:
            out.append(s)
    return np.array(out, dtype=object)


def as_str_frame(X):
    """
    Convert a DataFrame/2D array to the same shape but with all values as strings.
    Used before OneHotEncoder that expects string categories.
    Returns a pandas DataFrame if input was DataFrame, else numpy array.
    """
    import pandas as pd
    if isinstance(X, pd.DataFrame):
        return X.astype(str).fillna("unknown")
    else:
        arr = np.array(X)
        # if 2D, convert elementwise to strings
        if arr.ndim == 2:
            out = np.vectorize(lambda v: "unknown" if (v is None or str(v).lower() in {"nan", "none", ""}) else str(v))(arr)
            return out
        # else, return 1D array of strings
        return np.array([("unknown" if (v is None or str(v).lower() in {"nan", "none", ""}) else str(v)) for v in arr])


def simple_text_clean(series):
    """
    Clean a pandas Series or sequence of strings: lowercase, remove urls,
    remove special chars, normalize whitespace.
    Returns numpy array of cleaned strings.
    """
    import re
    if not isinstance(series, (pd.Series, list, tuple, np.ndarray)):
        return force_text_array(series)

    s = pd.Series(force_text_array(series))
    s = s.str.lower()
    s = s.replace(r"http\S+|www\S+|https\S+", "", regex=True)
    s = s.replace(r"[^a-z0-9\s]", " ", regex=True)
    s = s.replace(r"\s+", " ", regex=True)
    s = s.str.strip()
    return s.values
