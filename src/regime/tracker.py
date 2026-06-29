# Portfolio excerpt — strategy-specific values redacted.

"""
regime/tracker.py

Tracks and compares DQN vs Regime predictions.

Usage:
    from regime.tracker import DualTracker

    tracker = DualTracker()

    # Record predictions
    tracker.record_predictions(
        symbol='<SYMBOL>',
        dqn_signal='long',
        regime_signal='short',
        regime_regime='revert',
        regime_confidence=0.75,
        regime_tier='tier_1a',
        current_price=100.00
    )

    # Record outcomes 7 days later
    tracker.record_outcome(
        symbol='<SYMBOL>',
        timestamp='2026-02-23T09:30:00',
        forward_return=0.0342
    )

    # View performance
    tracker.print_report()
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import json


class DualTracker:
    """
    Tracks and compares DQN vs Regime predictions.

    Maintains history of all predictions and outcomes for analysis.
    """

    def __init__(self, results_dir: str = None):
        if results_dir is None:
            self.results_dir = Path(__file__).parent / "results"
        else:
            self.results_dir = Path(results_dir)

        self.results_dir.mkdir(exist_ok=True)

        self.history_file = self.results_dir / "tracking_history.csv"

        # Initialize or load history
        if self.history_file.exists():
            self.history = pd.read_csv(self.history_file)
            print(f"Loaded {len(self.history)} historical predictions")
        else:
            self.history = pd.DataFrame()
            print("Initialized new tracking history")

    def record_predictions(self,
                          symbol: str,
                          dqn_signal: str,
                          regime_signal: str,
                          regime_regime: str,
                          regime_confidence: float,
                          regime_tier: str,
                          current_price: float,
                          dqn_confidence: float = None):
        """
        Record predictions from both systems.

        Args:
            symbol: Stock ticker
            dqn_signal: 'long', 'short', or 'neutral'
            regime_signal: 'long', 'short', or 'neutral'
            regime_regime: 'trend' or 'revert'
            regime_confidence: 0-1
            regime_tier: 'tier_1a' or 'tier_1b'
            current_price: Current stock price
            dqn_confidence: Optional DQN confidence score
        """
        timestamp = datetime.now().isoformat()

        record = {
            'timestamp': timestamp,
            'date': datetime.now().strftime('%Y-%m-%d'),
            'symbol': symbol,
            'dqn_signal': dqn_signal,
            'dqn_confidence': dqn_confidence,
            'regime_signal': regime_signal,
            'regime_regime': regime_regime,
            'regime_confidence': regime_confidence,
            'regime_tier': regime_tier,
            'price_at_prediction': current_price,
            # Outcome fields (filled later)
            'forward_days': np.nan,
            'actual_return': np.nan,
            'dqn_return': np.nan,
            'regime_return': np.nan,
            'outcome_recorded_at': None,
        }

        self.history = pd.concat([
            self.history,
            pd.DataFrame([record])
        ], ignore_index=True)

        self.save_history()

        return timestamp

    def record_outcome(self,
                      symbol: str,
                      timestamp: str,
                      forward_return: float,
                      forward_days: int = 7):
        """
        Record actual outcome N days after prediction.

        Args:
            symbol: Stock ticker
            timestamp: Timestamp of original prediction
            forward_return: Actual stock return (e.g., 0.0342 for +3.42%)
            forward_days: Days forward (default 7)
        """
        # Find the prediction record
        mask = (self.history['symbol'] == symbol) & \
               (self.history['timestamp'] == timestamp)

        if mask.sum() == 0:
            print(f"Warning: No prediction found for {symbol} at {timestamp}")
            return False

        idx = self.history[mask].index[0]

        # Get signals
        dqn_signal = self.history.loc[idx, 'dqn_signal']
        regime_signal = self.history.loc[idx, 'regime_signal']

        # Calculate returns for each signal
        # DQN return
        if dqn_signal == 'long':
            dqn_return = forward_return
        elif dqn_signal == 'short':
            dqn_return = -forward_return
        else:  # neutral
            dqn_return = 0

        # Regime return
        if regime_signal == 'long':
            regime_return = forward_return
        elif regime_signal == 'short':
            regime_return = -forward_return
        else:  # neutral
            regime_return = 0

        # Record outcomes
        self.history.loc[idx, 'forward_days'] = forward_days
        self.history.loc[idx, 'actual_return'] = forward_return
        self.history.loc[idx, 'dqn_return'] = dqn_return
        self.history.loc[idx, 'regime_return'] = regime_return
        self.history.loc[idx, 'outcome_recorded_at'] = datetime.now().isoformat()

        self.save_history()

        return True

    def get_pending_outcomes(self, days_old: int = 7) -> pd.DataFrame:
        """
        Get predictions that need outcomes recorded.

        Args:
            days_old: How many days old predictions should be

        Returns:
            DataFrame of predictions needing outcomes
        """
        # Filter to predictions without outcomes
        pending = self.history[self.history['actual_return'].isna()].copy()

        if len(pending) == 0:
            return pending

        # Convert timestamps
        pending['timestamp_dt'] = pd.to_datetime(pending['timestamp'])
        cutoff = datetime.now() - timedelta(days=days_old)

        # Filter to old enough predictions
        pending = pending[pending['timestamp_dt'] <= cutoff]

        return pending[['timestamp', 'symbol', 'date', 'price_at_prediction',
                       'dqn_signal', 'regime_signal']]

    def save_history(self):
        """Save tracking history to disk."""
        self.history.to_csv(self.history_file, index=False)

    def generate_comparison_report(self) -> dict:
        """
        Generate performance comparison between DQN and Regime.

        Returns:
            Dictionary with performance metrics
        """
        # Filter to records with outcomes
        completed = self.history[self.history['dqn_return'].notna()].copy()

        if len(completed) == 0:
            return {
                'status': 'No completed predictions yet',
                'n_predictions': 0
            }

        # Overall performance
        dqn_total = (1 + completed['dqn_return']).prod() - 1
        regime_total = (1 + completed['regime_return']).prod() - 1

        dqn_mean = completed['dqn_return'].mean()
        regime_mean = completed['regime_return'].mean()

        dqn_winrate = (completed['dqn_return'] > 0).mean()
        regime_winrate = (completed['regime_return'] > 0).mean()

        dqn_sharpe = dqn_mean / completed['dqn_return'].std() if completed['dqn_return'].std() > 0 else 0
        regime_sharpe = regime_mean / completed['regime_return'].std() if completed['regime_return'].std() > 0 else 0

        # By tier
        tier_comparison = {}
        for tier in ['tier_1a', 'tier_1b']:
            tier_data = completed[completed['regime_tier'] == tier]
            if len(tier_data) > 0:
                tier_comparison[tier] = {
                    'n_trades': len(tier_data),
                    'dqn_return': float((1 + tier_data['dqn_return']).prod() - 1),
                    'regime_return': float((1 + tier_data['regime_return']).prod() - 1),
                    'dqn_winrate': float((tier_data['dqn_return'] > 0).mean()),
                    'regime_winrate': float((tier_data['regime_return'] > 0).mean()),
                }

        # Agreement analysis
        agreement = (completed['dqn_signal'] == completed['regime_signal']).mean()

        # When they agree vs disagree
        agree_mask = completed['dqn_signal'] == completed['regime_signal']
        disagree_mask = ~agree_mask

        agree_dqn = completed[agree_mask]['dqn_return'].mean() if agree_mask.sum() > 0 else 0
        agree_regime = completed[agree_mask]['regime_return'].mean() if agree_mask.sum() > 0 else 0
        disagree_dqn = completed[disagree_mask]['dqn_return'].mean() if disagree_mask.sum() > 0 else 0
        disagree_regime = completed[disagree_mask]['regime_return'].mean() if disagree_mask.sum() > 0 else 0

        # By regime type
        regime_breakdown = {}
        for regime_type in ['trend', 'revert']:
            regime_data = completed[completed['regime_regime'] == regime_type]
            if len(regime_data) > 0:
                regime_breakdown[regime_type] = {
                    'n_trades': len(regime_data),
                    'regime_return': float((1 + regime_data['regime_return']).prod() - 1),
                    'regime_winrate': float((regime_data['regime_return'] > 0).mean()),
                }

        report = {
            'summary': {
                'n_predictions': len(completed),
                'date_range': f"{completed['date'].min()} to {completed['date'].max()}",
                'dqn_total_return': float(dqn_total),
                'regime_total_return': float(regime_total),
                'dqn_mean_return': float(dqn_mean),
                'regime_mean_return': float(regime_mean),
                'dqn_winrate': float(dqn_winrate),
                'regime_winrate': float(regime_winrate),
                'dqn_sharpe': float(dqn_sharpe),
                'regime_sharpe': float(regime_sharpe),
            },
            'agreement': {
                'agreement_rate': float(agreement),
                'n_agree': int(agree_mask.sum()),
                'n_disagree': int(disagree_mask.sum()),
                'dqn_return_when_agree': float(agree_dqn),
                'regime_return_when_agree': float(agree_regime),
                'dqn_return_when_disagree': float(disagree_dqn),
                'regime_return_when_disagree': float(disagree_regime),
            },
            'by_tier': tier_comparison,
            'by_regime': regime_breakdown,
        }

        return report

    def print_report(self):
        """Print formatted comparison report."""
        report = self.generate_comparison_report()

        print("\n" + "="*80)
        print("DUAL-TRACK PERFORMANCE COMPARISON")
        print("="*80)

        if 'status' in report:
            print(f"\n{report['status']}")
            return

        summary = report['summary']

        print(f"\nPERIOD: {summary['date_range']}")
        print(f"PREDICTIONS: {summary['n_predictions']}")

        print(f"\n{'METRIC':<25s} {'DQN':>15s} {'REGIME':>15s} {'WINNER':>15s}")
        print("-"*80)

        def winner(dqn_val, regime_val):
            if dqn_val > regime_val:
                return "DQN"
            elif regime_val > dqn_val:
                return "REGIME"
            else:
                return "TIE"

        print(f"{'Total Return':<25s} {summary['dqn_total_return']:>14.1%} {summary['regime_total_return']:>14.1%} {winner(summary['dqn_total_return'], summary['regime_total_return']):>15s}")
        print(f"{'Mean Return':<25s} {summary['dqn_mean_return']:>14.2%} {summary['regime_mean_return']:>14.2%} {winner(summary['dqn_mean_return'], summary['regime_mean_return']):>15s}")
        print(f"{'Win Rate':<25s} {summary['dqn_winrate']:>14.1%} {summary['regime_winrate']:>14.1%} {winner(summary['dqn_winrate'], summary['regime_winrate']):>15s}")
        print(f"{'Sharpe Ratio':<25s} {summary['dqn_sharpe']:>14.2f} {summary['regime_sharpe']:>14.2f} {winner(summary['dqn_sharpe'], summary['regime_sharpe']):>15s}")

        agreement = report['agreement']
        print(f"\nAGREEMENT ANALYSIS:")
        print(f"  Agreement Rate: {agreement['agreement_rate']:.1%} ({agreement['n_agree']} agree, {agreement['n_disagree']} disagree)")
        print(f"  When they agree:")
        print(f"    DQN avg return:    {agreement['dqn_return_when_agree']:+.2%}")
        print(f"    Regime avg return: {agreement['regime_return_when_agree']:+.2%}")
        print(f"  When they disagree:")
        print(f"    DQN avg return:    {agreement['dqn_return_when_disagree']:+.2%}")
        print(f"    Regime avg return: {agreement['regime_return_when_disagree']:+.2%}")

        if report['by_tier']:
            print(f"\nBY TIER:")
            for tier, data in report['by_tier'].items():
                print(f"  {tier} ({data['n_trades']} trades):")
                print(f"    DQN:    {data['dqn_return']:>8.1%} (win rate: {data['dqn_winrate']:.1%})")
                print(f"    Regime: {data['regime_return']:>8.1%} (win rate: {data['regime_winrate']:.1%})")

        if report['by_regime']:
            print(f"\nBY REGIME TYPE:")
            for regime_type, data in report['by_regime'].items():
                print(f"  {regime_type} ({data['n_trades']} trades):")
                print(f"    Regime return: {data['regime_return']:>8.1%} (win rate: {data['regime_winrate']:.1%})")

        print("="*80)

    def export_report(self, filename: str = None):
        """Export report to JSON file."""
        if filename is None:
            filename = self.results_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        report = self.generate_comparison_report()

        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"OK Exported report to {filename}")

        return filename


if __name__ == "__main__":
    # Example usage
    tracker = DualTracker()
    tracker.print_report()
