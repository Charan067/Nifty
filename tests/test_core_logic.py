import unittest
import numpy as np
import pandas as pd

from modules import indicators as ind
from modules import projections
from modules.time_utils import to_naive_ts


class CoreLogicTests(unittest.TestCase):
    def test_rsi_does_not_fabricate_early_values(self):
        s = pd.Series(np.arange(20, dtype=float))
        out = ind.rsi(s, 14)
        self.assertTrue(out.iloc[:14].isna().all())
        self.assertEqual(float(out.iloc[-1]), 100.0)

    def test_supertrend_recovers_after_atr_warmup(self):
        close = pd.Series(np.linspace(100, 120, 80))
        df = pd.DataFrame({
            "open": close - 1, "high": close + 2, "low": close - 2,
            "close": close, "volume": 1000,
        })
        out = ind.supertrend(df, 10, 3)
        self.assertEqual(out["direction"].isna().sum(), 9)
        self.assertTrue(pd.notna(out["direction"].iloc[-1]))

    def test_timezone_conversion_preserves_instant_in_ist(self):
        ts = to_naive_ts(pd.Timestamp("2026-08-20 10:00", tz="UTC"))
        self.assertEqual(ts, pd.Timestamp("2026-08-20 15:30"))

    def test_monte_carlo_shape_and_anchor(self):
        close = pd.Series(100 * np.exp(np.cumsum(
            np.random.default_rng(7).normal(0, 0.01, 100)
        )))
        out = projections.monte_carlo_projection(
            close, horizon_days=5, n_simulations=50, random_seed=1
        )
        self.assertEqual(out["paths"].shape, (50, 6))
        self.assertTrue(np.allclose(out["paths"][:, 0], close.iloc[-1]))

    def test_event_vol_multiplier_uses_matching_units(self):
        # 5% 6-session event move compared with 20% annualized HV.
        self.assertGreater(projections.blend_event_vol_multiplier(20, 5, 6), 1.0)


if __name__ == "__main__":
    unittest.main()
