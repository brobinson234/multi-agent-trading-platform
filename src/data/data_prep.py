# Portfolio excerpt — strategy-specific values redacted.

"""
data_prep.py

Data preparation functions for the regime classifier.
Standard TA feature engineering over daily OHLCV bars.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Configuration
config = {
    'data_dir': 'data',  # Update this to match your data directory
    'lookback_days': 504,
    'forward_days': 7,
}

def _aggregate_30s_to_daily(symbol: str, data_dir: str) -> pd.DataFrame:
    """Raw 30s→daily aggregation. Used as cache fallback."""
    try:
        csv_path = Path(data_dir) / f"{symbol}_30s.csv"
        parquet_path = Path(data_dir) / f"{symbol}_30s.parquet"

        if csv_path.exists():
            df = pd.read_csv(csv_path)
        elif parquet_path.exists():
            df = pd.read_parquet(parquet_path)
        else:
            print(f"  Warning: {csv_path} not found (also tried {parquet_path})")
            return None

        if 'timestamp' not in df.columns and df.index.name == 'timestamp':
            df = df.reset_index()

        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['date'] = df['timestamp'].dt.date

        daily = df.groupby('date').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).reset_index()

        daily = daily.rename(columns={
            'open': 'open_first',
            'close': 'close_last',
        })

        daily = daily.sort_values('date').reset_index(drop=True)
        return daily

    except Exception as e:
        print(f"  Error loading {symbol}: {str(e)}")
        return None


def load_30s_to_daily(symbol: str, data_dir: str = 'data') -> pd.DataFrame:
    """
    Load 30-second data and aggregate to daily bars.

    Cached via data_cache.py keyed on the 30s file's mtime+size.

    Args:
        symbol: Stock ticker
        data_dir: Directory containing CSV or parquet files

    Returns:
        DataFrame with daily OHLCV data
    """
    try:
        import sys
        from pathlib import Path as _P
        pkg_dir = _P(__file__).resolve().parent
        if str(pkg_dir) not in sys.path:
            sys.path.insert(0, str(pkg_dir))
        from data_cache import cached_load  # type: ignore
        return cached_load(symbol, data_dir, _aggregate_30s_to_daily)
    except Exception as e:
        print(f"[data_prep] WARN: cache layer unavailable ({e}); falling back to direct aggregation")
        return _aggregate_30s_to_daily(symbol, data_dir)

def add_smas(daily: pd.DataFrame) -> pd.DataFrame:
    """Add simple moving averages."""
    daily['SMA_1D'] = daily['close_last'].rolling(1, min_periods=1).mean()
    daily['SMA_1W'] = daily['close_last'].rolling(5, min_periods=5).mean()
    daily['SMA_1M'] = daily['close_last'].rolling(21, min_periods=21).mean()
    daily['SMA_1Y'] = daily['close_last'].rolling(252, min_periods=252).mean()
    return daily


def add_features(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical features for ML model.

    Features include:
    - Price vs SMA ratios
    - Volatility measures
    - Momentum indicators
    - Volume patterns
    """
    df = daily.copy()

    # Price vs SMAs
    df['price_vs_sma50'] = df['close_last'] / df['SMA_1M'] - 1
    df['price_vs_sma200'] = df['close_last'] / df['SMA_1Y'] - 1

    # SMA slope (trend strength)
    df['sma_slope'] = df['SMA_1M'].pct_change(5)

    # Volatility
    df['returns'] = df['close_last'].pct_change()
    df['vol_20d'] = df['returns'].rolling(20).std()
    df['vol_5d'] = df['returns'].rolling(5).std()
    df['vol_ratio'] = df['vol_5d'] / (df['vol_20d'] + 1e-8)

    # Price z-score (mean reversion indicator)
    df['price_mean_20'] = df['close_last'].rolling(20).mean()
    df['price_std_20'] = df['close_last'].rolling(20).std()
    df['price_z_score'] = (df['close_last'] - df['price_mean_20']) / (df['price_std_20'] + 1e-8)

    # RSI
    delta = df['close_last'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Volume features
    df['vol_21'] = df['volume'].rolling(21, min_periods=21).mean()
    df['volume_ratio'] = df['volume'] / (df['vol_21'] + 1e-8)

    # ATR
    df['tr'] = df[['high', 'low']].apply(lambda x: x['high'] - x['low'], axis=1)
    df['atr14'] = df['tr'].rolling(14).mean()
    df['atr14_pct'] = df['atr14'] / df['close_last']

    # Momentum
    df['momentum_1M'] = df['close_last'].pct_change(21)
    df['momentum_1W'] = df['close_last'].pct_change(5)

    # Autocorrelation (persistence)
    df['autocorr_5'] = df['returns'].rolling(20).apply(
        lambda x: x.autocorr(5) if len(x) >= 6 else 0, raw=False
    )

    return df


def prepare_training_data(symbol: str, config: dict) -> pd.DataFrame:
    """
    Complete data preparation pipeline.

    Args:
        symbol: Stock ticker
        config: Configuration dict

    Returns:
        DataFrame ready for feature generation
    """
    # Load data
    daily = load_30s_to_daily(symbol, config.get('data_dir', 'data'))
    if daily is None:
        return None

    print(f"  After load_30s_to_daily: {len(daily)} days")

    # Add SMAs
    daily = add_smas(daily)
    print(f"  After add_smas: {len(daily)} days")

    # Add features
    daily = add_features(daily)
    print(f"  After add_features: {len(daily)} days")

    # Drop NaN rows
    initial_len = len(daily)
    daily = daily.dropna()
    print(f"  After dropna (all features valid): {len(daily)} days")

    # Take most recent N days
    lookback = config.get('lookback_days', 504)
    if len(daily) > lookback:
        print(f"  After tail({lookback}): {lookback} days (had {len(daily)})")
        daily = daily.tail(lookback)

    return daily


def generate_labels(
    daily: pd.DataFrame,
    config: dict,
    context: 'pd.DataFrame | None' = None,
) -> tuple:
    """
    Generate features (X) and labels (y) for ML training.

    Args:
        daily:   Daily OHLCV DataFrame with features (from prepare_training_data)
        config:  Configuration dict
        context: Optional cross-sectional context DataFrame.  Must be indexed by
                 datetime.date and contain the ctx_* feature columns.  When
                 provided, context features are appended to X, giving the model
                 sector-relative and universe-relative signals.  Backward-
                 compatible: if None, behaviour is identical to the original.

    Returns:
        (X, y, yoy) where:
        - X:   Feature DataFrame (14 base features + up to 6 context features)
        - y:   Labels ('trend' or 'revert')
        - yoy: Forward returns
    """
    if daily is None or len(daily) < 20:
        return None, None, None

    df = daily.copy()

    # --- Attach cross-sectional context features (optional) ---
    context_cols: list[str] = []
    if context is not None and len(context) > 0:
        context_cols = [c for c in context.columns if c.startswith('ctx_')]
        # Align context rows to df by matching datetime.date values.
        # Using reindex + positional assignment preserves df's integer index,
        # which downstream date-splitting relies on.
        ctx_aligned = context[context_cols].reindex(df['date'].values)
        for col in context_cols:
            df[col] = ctx_aligned[col].values
        # Fill dates not present in context with 0 (neutral / no-info)
        df[context_cols] = df[context_cols].fillna(0.0)

    # --- Forward returns and labels ---
    forward_days = config.get('forward_days', 7)
    df['forward_return'] = df['close_last'].pct_change(forward_days).shift(-forward_days)

    # trend  = price went up over the next forward_days
    # revert = price went down over the next forward_days
    df['label'] = np.where(df['forward_return'] > 0, 'trend', 'revert')

    # --- Feature columns ---
    base_feature_cols = [
        'price_vs_sma50', 'price_vs_sma200', 'sma_slope',
        'vol_20d', 'vol_5d', 'vol_ratio',
        'price_z_score', 'rsi',
        'vol_21', 'volume_ratio',
        'atr14_pct',
        'momentum_1M', 'momentum_1W',
        'autocorr_5',
    ]
    feature_cols = base_feature_cols + context_cols

    # --- Filter to rows with valid forward returns ---
    valid_mask = df['forward_return'].notna()

    X = df[valid_mask][feature_cols].copy()
    y = df[valid_mask]['label'].copy()
    yoy = df[valid_mask]['forward_return'].copy()

    # Drop any remaining NaN (e.g. early rows where context is all-zero is fine,
    # but base features with genuine NaN should be excluded)
    valid_idx = X.notna().all(axis=1)
    X = X[valid_idx]
    y = y[valid_idx]
    yoy = yoy[valid_idx]

    return X, y, yoy