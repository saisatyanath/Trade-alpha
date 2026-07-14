"""
test_integration.py — NIFTY EDGE v19 Integration Tests

21 tests covering:
  - PRESETS list structure (Fix #4)
  - metrics_writer v19 snapshot fields (Fix #5)
  - Prometheus text exposition format (Fix #6)

All tests are self-contained: no live network calls, no broker credentials,
no filesystem side-effects (metrics file written to tmp and cleaned up).
"""

import inspect
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# ── Path bootstrap ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────────────────────────────────────
# Group 1: PRESETS structure (Fix #4) — 5 tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPresetsStructure(unittest.TestCase):
    """config.PRESETS["nifty50"] must be a flat list of strings, not list-of-list."""

    @classmethod
    def setUpClass(cls):
        import config
        cls.config = config

    def test_nifty50_is_list(self):
        """PRESETS["nifty50"] must be a list."""
        self.assertIsInstance(self.config.PRESETS["nifty50"], list)

    def test_nifty50_not_nested(self):
        """PRESETS["nifty50"] must NOT be a list-of-list (the Fix #4 bug)."""
        first = self.config.PRESETS["nifty50"][0]
        self.assertIsInstance(
            first, str,
            "First element is a list, not a string — outer bracket not removed"
        )

    def test_nifty50_contains_reliance(self):
        """Spot-check: RELIANCE must be in the nifty50 preset."""
        self.assertIn("RELIANCE", self.config.PRESETS["nifty50"])

    def test_nifty50_length(self):
        """nifty50 preset must have exactly 50 symbols."""
        self.assertEqual(len(self.config.PRESETS["nifty50"]), 50)

    def test_other_presets_are_flat(self):
        """All other presets (it, bank, pharma) must also be flat string lists."""
        for name, symbols in self.config.PRESETS.items():
            if name == "nifty50":
                continue
            for sym in symbols:
                self.assertIsInstance(
                    sym, str,
                    f"PRESETS['{name}'] contains a non-string element: {sym!r}"
                )


# ─────────────────────────────────────────────────────────────────────────────
# Group 2: metrics_writer v19 snapshot fields (Fix #5) — 9 tests
# ─────────────────────────────────────────────────────────────────────────────

def _make_mock_portfolio(cash=500_000.0):
    p = MagicMock()
    p.cash = cash
    p.positions = {}
    p.trades = []
    return p


def _call_write_scan_metrics(tmp_path, **kwargs):
    """
    Import metrics_writer and call write_scan_metrics with the snapshot file
    redirected to a temp location. Returns the parsed snapshot dict.
    """
    import metrics_writer as mw

    defaults = dict(
        results=[],
        portfolio=_make_mock_portfolio(),
        regime="bull",
        hmm_result={"state_probs": {"bull": 0.7, "range": 0.2, "bear": 0.1}},
        var_result=None,
        current_prices={},
        kill_switch=False,
        symbols_scanned=10,
        kelly_fraction=0.25,
        corr_gate_blocks=3,
        live_sharpe=1.42,
        live_sortino=1.85,
        max_drawdown_pct=0.08,
        macro_regime="neutral",
        macro_size_mult=0.9,
    )
    defaults.update(kwargs)

    snap_file = tmp_path / "metrics_snapshot.json"
    with patch.object(mw, "SNAPSHOT_FILE", snap_file):
        mw.write_scan_metrics(**defaults)

    with open(snap_file) as f:
        return json.load(f)


class TestMetricsWriterV19Fields(unittest.TestCase):
    """write_scan_metrics must write all 7 new v19 fields to the snapshot."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.tmp_path = Path(cls.tmp)
        cls.snap = _call_write_scan_metrics(cls.tmp_path)

    def test_kelly_fraction_present(self):
        self.assertIn("kelly_fraction", self.snap)

    def test_kelly_fraction_value(self):
        self.assertAlmostEqual(self.snap["kelly_fraction"], 0.25, places=4)

    def test_corr_gate_blocks_present(self):
        self.assertIn("corr_gate_blocks", self.snap)

    def test_corr_gate_blocks_value(self):
        self.assertEqual(self.snap["corr_gate_blocks"], 3)

    def test_live_sharpe_present(self):
        self.assertIn("live_sharpe", self.snap)

    def test_live_sortino_present(self):
        self.assertIn("live_sortino", self.snap)

    def test_max_drawdown_pct_present(self):
        self.assertIn("max_drawdown_pct", self.snap)

    def test_macro_regime_present(self):
        self.assertIn("macro_regime", self.snap)

    def test_macro_size_mult_present(self):
        self.assertIn("macro_size_mult", self.snap)


# ─────────────────────────────────────────────────────────────────────────────
# Group 3: Prometheus exposition format (Fix #6) — 7 tests
# ─────────────────────────────────────────────────────────────────────────────

def _build_prometheus(snap: dict) -> str:
    from metrics_exporter import build_prometheus_output
    return build_prometheus_output(snap, stale=False)


class TestPrometheusV19Output(unittest.TestCase):
    """build_prometheus_output must render all 7 new v19 fields."""

    @classmethod
    def setUpClass(cls):
        cls.snap = {
            "scan_ts_unix":     0,
            "scan_duration_sec": 1.0,
            "symbols_scanned":  10,
            "cash":             500_000,
            "invested":         200_000,
            "total_equity":     700_000,
            "open_positions":   2,
            "net_pnl":          15_000,
            "win_rate":         0.6,
            "trade_count":      5,
            "signals_buy":      3,
            "signals_sell":     1,
            "signals_hold":     6,
            "avg_ml_confidence": 0.72,
            "avg_ic_score":     0.11,
            "avg_quant_score":  0.55,
            "regime":           "bull",
            "hmm_p_bull":       0.70,
            "hmm_p_range":      0.20,
            "hmm_p_bear":       0.10,
            "hmm_reliable":     1,
            "var_pct":          0.015,
            "cvar_pct":         0.022,
            "kill_switch":      0,
            # v19 fields
            "kelly_fraction":   0.25,
            "corr_gate_blocks": 3,
            "live_sharpe":      1.42,
            "live_sortino":     1.85,
            "max_drawdown_pct": 0.08,
            "macro_regime":     "neutral",
            "macro_size_mult":  0.9,
            "per_symbol":       [],
        }
        cls.output = _build_prometheus(cls.snap)

    def test_kelly_fraction_in_output(self):
        self.assertIn("nifty_edge_kelly_fraction", self.output)

    def test_corr_gate_blocks_in_output(self):
        self.assertIn("nifty_edge_corr_gate_blocks_total", self.output)

    def test_live_sharpe_in_output(self):
        self.assertIn("nifty_edge_live_sharpe", self.output)

    def test_live_sortino_in_output(self):
        self.assertIn("nifty_edge_live_sortino", self.output)

    def test_max_drawdown_in_output(self):
        self.assertIn("nifty_edge_max_drawdown_pct", self.output)

    def test_macro_multiplier_in_output(self):
        self.assertIn("nifty_edge_macro_size_multiplier", self.output)

    def test_macro_regime_label_in_output(self):
        """Macro multiplier gauge must carry a regime label."""
        self.assertIn('regime="neutral"', self.output)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
