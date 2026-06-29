# Portfolio excerpt — strategy-specific values redacted.

"""
regime/inference.py

Generate regime predictions for the deployment universe.

This is an architecture excerpt. It imports `regime.utils` and
`regime.precompute_context` to document the real module boundaries; those
dependency modules are intentionally not included in this excerpt.

Usage:
    # As a module
    from regime.inference import RegimeInference
    inference = RegimeInference()
    predictions = inference.predict_all()

    # As a script
    python -m regime.inference
"""

import pickle
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import json

# Import utilities
from regime.utils import (
    prepare_training_data,
    generate_labels,
    config,
    get_stock_tier
)
from regime.precompute_context import load_or_build_context

# Sector health thresholds for inference-layer gating.
# EXAMPLE values — these annotate predictions but do NOT change the model;
# the allocator uses them for position sizing. Tune to your own universe.
_BREADTH_LOW          = 0.30   # < 30% of peers above 50dSMA -> macro repricing
_BREADTH_HIGH         = 0.60   # > 60% of peers above 50dSMA (clean trend check)
_BREADTH_CROWDED      = 0.85   # > 85% of peers above 50dSMA -> extended / fragile
_BREADTH_SLOPE_WARN   = -0.15  # 5-day drop of 15ppt in breadth -> unwind starting
_DIVERGE_HIGH         = 0.15   # |stock vs sector 1M| > 15% -> idiosyncratic move
_CROSS_CORR_WARN      = 0.65   # avg cross-sector corr > 0.65 -> systematic herding


def _sector_health_label(
    sector_breadth: float,
    stock_vs_sector_1M: float,
    breadth_slope_5d: float = 0.0,
    cross_sector_corr: float = 0.3,
) -> str:
    """
    Derive a four-level sector health label.

    LOW     - macro repricing or systematic unwind; reduce all positions
    MED     - mixed environment; normal sizing
    HIGH    - healthy, clean trend; normal/full sizing
    CROWDED - sector extended; fragile trend, reduce exposure

    Evaluation order (first match wins):
      1. cross_sector_corr > 0.65  -> LOW   (herding: systematic event in progress)
      2. breadth_slope_5d  < -0.15 -> LOW   (rapid breadth deterioration: unwind started)
      3. sector_breadth    < 0.30  -> LOW   (extreme breadth compression)
      4. sector_breadth    > 0.85 AND slope flat/rising -> CROWDED (fragile extended trend)
      5. sector_breadth    > 0.60 AND |divergence| < 0.15 -> HIGH  (clean trend env)
      6. everything else   -> MED
    """
    # Systematic event: all sectors moving together (crowding unwind)
    if cross_sector_corr > _CROSS_CORR_WARN:
        return "LOW"
    # Sector unwind already in progress (rapid breadth deterioration)
    if breadth_slope_5d < _BREADTH_SLOPE_WARN:
        return "LOW"
    # Extreme breadth compression (existing signal)
    if sector_breadth < _BREADTH_LOW:
        return "LOW"
    # Crowded: very high breadth and not yet breaking down
    if sector_breadth > _BREADTH_CROWDED and breadth_slope_5d > -0.05:
        return "CROWDED"
    # Healthy: above breadth threshold, stock in line with peers
    if sector_breadth > _BREADTH_HIGH and abs(stock_vs_sector_1M) < _DIVERGE_HIGH:
        return "HIGH"
    return "MED"


class RegimeInference:
    """
    Generates regime predictions for the deployment universe.
    Runs alongside DQN predictions for comparison.
    """

    def __init__(self, models_dir: str = None, with_context: bool = False):
        if models_dir is None:
            self.models_dir = Path(__file__).parent / "models"
        else:
            self.models_dir = Path(models_dir)

        self.models = {}
        self.metadata = {}

        # Cross-sectional context — two independent uses:
        #   1. with_context=True: context features were baked into model training
        #   2. health_context (always loaded if available): sector health gate
        #      annotates predictions at inference layer regardless of training mode
        self.sector_context: dict = {}
        self.health_context: dict = {}   # always-on gate context (may == sector_context)
        self._with_context_arg = with_context  # store original arg
        self.with_context = False  # resolved after load_models()

        self.load_models()
        self._resolve_context()

    def _resolve_context(self):
        """
        Determine whether context should be used and load it if so.

        Two independent concerns:
          A) with_context (model features): were context features baked into training?
             - If with_context=False (default): matches production 14-feature models.
             - If with_context=True: always use context features.
             - Auto-detect: if any loaded model has with_context=True in metadata.
          B) health_context (inference gate): always load for sector health annotation.
             Loaded regardless of (A) — does not affect model predictions, only
             annotates outputs for the allocator's position sizing.
        """
        use_ctx = self._with_context_arg

        # Auto-detect model training mode from metadata
        if not use_ctx:
            use_ctx = any(
                meta.get("with_context", False)
                for meta in self.metadata.values()
            )

        self.with_context = use_ctx

        if self.with_context:
            print("Loading sector context (model features)...", end=" ", flush=True)
            try:
                self.sector_context = load_or_build_context(verbose=False)
                print(f"OK ({len(self.sector_context)} symbols)")
            except Exception as e:
                print(f"! context unavailable ({e}), continuing without it")
                self.sector_context = {}
                self.with_context = False

        # Always load health context for inference-layer gating
        # (reuse sector_context dict if already loaded, otherwise load separately)
        if self.sector_context:
            self.health_context = self.sector_context
        else:
            print("Loading sector context (health gate)...", end=" ", flush=True)
            try:
                self.health_context = load_or_build_context(verbose=False)
                print(f"OK ({len(self.health_context)} symbols)")
            except Exception as e:
                print(f"! health context unavailable ({e}), health gate disabled")
                self.health_context = {}

    def load_models(self):
        """Load all trained regime models."""
        print("Loading regime models...", end=" ", flush=True)

        # Load metadata
        metadata_path = self.models_dir / "model_metadata.pkl"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Model metadata not found at {metadata_path}. "
                "Run 'python -m regime.train_models' first."
            )

        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)

        # Load each model
        for symbol, meta in self.metadata.items():
            model_path = Path(meta['model_path'])
            # Fallback: if stored absolute path is stale, look in models_dir by filename
            if not model_path.exists():
                model_path = self.models_dir / model_path.name
            if not model_path.exists():
                print(f"Warning: Model file not found for {symbol}")
                continue

            with open(model_path, 'rb') as f:
                self.models[symbol] = pickle.load(f)

        print(f"OK Loaded {len(self.models)} models")

    def generate_features(self, symbol: str) -> tuple:
        """
        Generate features for a single stock.

        Returns:
            (features_df, daily_df) or (None, None) if failed
        """
        daily = prepare_training_data(symbol, config)
        if daily is None:
            return None, None

        ctx = self.sector_context.get(symbol) if self.with_context else None
        X, y, yoy = generate_labels(daily, config, context=ctx)
        if X is None or len(X) == 0:
            return None, None

        # Return most recent day's features and price data
        return X.iloc[-1:], daily.iloc[-1:]

    def predict_regime(self, symbol: str) -> dict:
        """
        Predict regime for a single stock.

        Returns:
            {
                'symbol': str,
                'regime': 'trend' or 'revert',
                'confidence': float (0-1),
                'signal': 'long', 'short', or 'neutral',
                'price': float,
                'mid': float,
                'timestamp': datetime,
                'tier': 'tier_1a' or 'tier_1b'
            }
        """
        if symbol not in self.models:
            return None

        # Generate features
        X, daily = self.generate_features(symbol)
        if X is None:
            return None

        # Get model
        model = self.models[symbol]

        # Predict regime
        regime = model.predict(X)[0]

        # Get confidence (probability of predicted class)
        proba = model.predict_proba(X)[0]
        classes = model.classes_
        regime_idx = list(classes).index(regime)
        confidence = proba[regime_idx]

        # Get current price and SMAs
        current_price = daily.iloc[0]['close_last']

        # Calculate weighted mid
        mid = (daily.iloc[0]['SMA_1Y'] * 0.5 +
               daily.iloc[0]['SMA_1M'] * 0.3 +
               daily.iloc[0]['SMA_1W'] * 0.15 +
               daily.iloc[0]['SMA_1D'] * 0.05)

        # Determine signal based on regime and price position
        if regime == 'trend':
            # In trend regime: follow the trend
            signal = 'long' if current_price > mid else 'short'
        else:  # revert
            # In revert regime: fade the move
            signal = 'short' if current_price > mid else 'long'

        # Regime-only signal: ignore price_vs_mid, pure regime direction
        signal_regime_only = 'long' if regime == 'trend' else 'short'

        # Additional price context
        price_vs_mid_pct = (current_price / mid - 1) * 100

        # ------------------------------------------------------------------ #
        # Inference-layer sector health gate                                   #
        # Looks up the most recent context row for this symbol.               #
        # Fields are always present in the output dict; if context is         #
        # unavailable they default to neutral values so downstream code       #
        # doesn't need null checks.                                           #
        # ------------------------------------------------------------------ #
        # Neutral defaults (used when health_context is unavailable)
        sector_breadth      = 0.5
        stock_vs_sector_1M  = 0.0
        breadth_slope_5d    = 0.0
        vol_term_ratio      = 1.0
        cross_sector_corr   = 0.3
        sector_health       = "MED"
        confidence_adjusted = float(confidence)

        ctx_df = self.health_context.get(symbol)
        if ctx_df is not None and len(ctx_df) > 0:
            last_ctx = ctx_df.iloc[-1]
            sector_breadth     = float(last_ctx.get('ctx_sector_breadth',     0.5))
            stock_vs_sector_1M = float(last_ctx.get('ctx_stock_vs_sector_1M', 0.0))
            breadth_slope_5d   = float(last_ctx.get('ctx_breadth_slope_5d',   0.0))
            vol_term_ratio     = float(last_ctx.get('ctx_vol_term_ratio',      1.0))
            cross_sector_corr  = float(last_ctx.get('ctx_cross_sector_corr',   0.3))

            sector_health = _sector_health_label(
                sector_breadth, stock_vs_sector_1M,
                breadth_slope_5d, cross_sector_corr,
            )

            # Confidence multipliers per health level (EXAMPLE values):
            # LOW     -> 0.70  (macro/unwind event; don't trust signals)
            # CROWDED -> 0.85  (trend is real but fragile; smaller position)
            # MED     -> 1.00  (no change)
            # HIGH    -> 1.10  (clean environment; modest boost, cap at 0.99)
            if sector_health == "LOW":
                confidence_adjusted = float(confidence) * 0.70
            elif sector_health == "CROWDED":
                confidence_adjusted = float(confidence) * 0.85
            elif sector_health == "HIGH":
                confidence_adjusted = min(float(confidence) * 1.10, 0.99)

        return {
            'symbol': symbol,
            'regime': regime,
            'confidence': float(confidence),
            'confidence_adjusted': confidence_adjusted,
            'signal': signal,
            'signal_regime_only': signal_regime_only,
            'price': float(current_price),
            'mid': float(mid),
            'price_vs_mid_pct': float(price_vs_mid_pct),
            'sector_breadth': sector_breadth,
            'breadth_slope_5d': breadth_slope_5d,
            'stock_vs_sector_1M': stock_vs_sector_1M,
            'vol_term_ratio': vol_term_ratio,
            'cross_sector_corr': cross_sector_corr,
            'sector_health': sector_health,
            'timestamp': datetime.now().isoformat(),
            'tier': self.metadata[symbol]['tier']
        }

    def predict_all(self) -> pd.DataFrame:
        """
        Generate predictions for all deployment stocks.

        Returns DataFrame with predictions.
        """
        predictions = []

        print(f"\nGenerating predictions for {len(self.models)} stocks...")

        for idx, symbol in enumerate(sorted(self.models.keys()), 1):
            print(f"[{idx}/{len(self.models)}] {symbol}...", end=" ", flush=True)

            try:
                pred = self.predict_regime(symbol)
                if pred:
                    predictions.append(pred)
                    print(f"OK {pred['regime']:6s} x {pred['signal']:5s} / ro={pred['signal_regime_only']:5s} (conf={pred['confidence']:.2f} adj={pred['confidence_adjusted']:.2f} hlth={pred['sector_health']:7s} corr={pred['cross_sector_corr']:.2f})")
                else:
                    print("X Failed")
            except Exception as e:
                print(f"X Error: {str(e)[:30]}")

        return pd.DataFrame(predictions)

    def save_predictions(self, predictions: pd.DataFrame, output_dir: str = None):
        """
        Save predictions to timestamped file.
        """
        if output_dir is None:
            output_dir = Path(__file__).parent / "predictions"
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save timestamped version
        filename = output_dir / f"regime_predictions_{timestamp}.csv"
        predictions.to_csv(filename, index=False)

        # Save latest (for easy access)
        latest_file = output_dir / "regime_predictions_latest.csv"
        predictions.to_csv(latest_file, index=False)

        # Save JSON version too (easier for APIs)
        json_file = output_dir / f"regime_predictions_{timestamp}.json"
        predictions.to_json(json_file, orient='records', indent=2)

        latest_json = output_dir / "regime_predictions_latest.json"
        predictions.to_json(latest_json, orient='records', indent=2)

        print(f"\nOK Saved predictions:")
        print(f"  CSV:  {filename}")
        print(f"  JSON: {json_file}")
        print(f"  Latest: {latest_file}")

        return filename


def print_prediction_summary(predictions: pd.DataFrame):
    """Print formatted summary of predictions."""
    print("\n" + "="*80)
    print("REGIME PREDICTIONS SUMMARY")
    print("="*80)

    print(f"\nGenerated {len(predictions)} predictions at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # By tier
    print("\nBy Tier:")
    for tier in ['tier_1a', 'tier_1b']:
        tier_preds = predictions[predictions['tier'] == tier]
        print(f"  {tier:8s}: {len(tier_preds):2d} stocks")

    # By regime
    print("\nBy Regime:")
    for regime in ['trend', 'revert']:
        regime_preds = predictions[predictions['regime'] == regime]
        print(f"  {regime:6s}: {len(regime_preds):2d} stocks")

    # By signal
    print("\nBy Signal:")
    for signal in ['long', 'short']:
        signal_preds = predictions[predictions['signal'] == signal]
        print(f"  {signal:5s}: {len(signal_preds):2d} stocks")

    # High confidence predictions
    high_conf = predictions[predictions['confidence'] > 0.70]
    print(f"\nHigh Confidence (>70%): {len(high_conf)} stocks")
    if len(high_conf) > 0:
        for _, pred in high_conf.iterrows():
            print(f"  {pred['symbol']:6s}: {pred['regime']:6s} x {pred['signal']:5s} ({pred['confidence']:.1%})")

    # Sector health gate breakdown
    if 'sector_health' in predictions.columns:
        print("\nSector Health Gate:")
        for level in ['HIGH', 'MED', 'CROWDED', 'LOW']:
            subset = predictions[predictions['sector_health'] == level]
            if len(subset) > 0:
                syms = ', '.join(sorted(subset['symbol'].tolist()))
                print(f"  {level:7s} ({len(subset):2d}): {syms}")

        if 'cross_sector_corr' in predictions.columns:
            avg_corr = predictions['cross_sector_corr'].mean()
            print(f"\n  Avg cross-sector corr: {avg_corr:.2f}  "
                  f"({'! herding' if avg_corr > _CROSS_CORR_WARN else 'normal'})")

        low_health = predictions[predictions['sector_health'] == 'LOW']
        if len(low_health) > 0:
            print(f"  ! {len(low_health)} stock(s) LOW - confidence_adjusted x0.70")
        crowded = predictions[predictions['sector_health'] == 'CROWDED']
        if len(crowded) > 0:
            print(f"  ! {len(crowded)} stock(s) CROWDED - confidence_adjusted x0.85")

    print("="*80)


def main():
    """Main function for running as script."""
    print("="*80)
    print("REGIME INFERENCE")
    print("="*80)

    # Load models and generate predictions
    inference = RegimeInference()
    predictions = inference.predict_all()

    # Print summary
    print_prediction_summary(predictions)

    # Show detailed predictions
    print("\nDETAILED PREDICTIONS:")
    print("-"*80)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)
    cols = ['symbol', 'tier', 'regime', 'confidence', 'confidence_adjusted',
            'signal', 'sector_health', 'sector_breadth', 'breadth_slope_5d',
            'cross_sector_corr', 'vol_term_ratio', 'price_vs_mid_pct']
    print(predictions[cols].to_string(index=False))

    # Save predictions
    inference.save_predictions(predictions)

    return predictions


if __name__ == "__main__":
    main()