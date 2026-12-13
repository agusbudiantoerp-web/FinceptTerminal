import unittest

import pandas as pd

from streamlit_app.options_pricing_greeks import (
    aggregate_option_portfolio_stress,
    black_scholes_price,
    build_implied_volatility_surface,
    diagnose_option_surface,
)


class AdvancedOptionsAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.chain = pd.DataFrame([
            {
                "option_type": kind,
                "strike": strike,
                "maturity_years": tenor,
                "market_price": black_scholes_price(100, strike, tenor, 0.04, 0.01, vol, kind),
                "spot": 100,
                "risk_free_rate": 0.04,
                "dividend_yield": 0.01,
            }
            for tenor, vol in [(0.25, 0.22), (0.5, 0.24)]
            for strike in [90, 100, 110]
            for kind in ["CALL", "PUT"]
        ])

    def test_surface_recovers_implied_volatility(self):
        surface = build_implied_volatility_surface(self.chain)
        self.assertEqual(len(surface), len(self.chain))
        self.assertAlmostEqual(surface.iloc[0].implied_volatility, 0.22, places=5)
        self.assertLess(surface.pricing_residual.abs().max(), 1e-6)

    def test_surface_rejects_duplicate_contract(self):
        chain = pd.concat([self.chain, self.chain.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_implied_volatility_surface(chain)

    def test_surface_rejects_invalid_market_price(self):
        chain = self.chain.copy()
        chain.loc[0, "market_price"] = -1
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            build_implied_volatility_surface(chain)

    def test_calendar_total_variance_flags_decrease(self):
        surface = pd.DataFrame([
            {"option_type":"CALL","strike":100,"maturity_years":0.25,"spot":100,
             "risk_free_rate":0.04,"dividend_yield":0.01,"implied_volatility":0.50,
             "total_variance":0.50**2*0.25,"market_price":10},
            {"option_type":"CALL","strike":100,"maturity_years":1.0,"spot":100,
             "risk_free_rate":0.04,"dividend_yield":0.01,"implied_volatility":0.20,
             "total_variance":0.20**2*1.0,"market_price":8},
        ])
        result = diagnose_option_surface(surface)
        self.assertFalse(result["calendar_pass"])
        self.assertEqual(len(result["calendar_violations"]), 1)

    def test_call_butterfly_diagnostic_flags_nonconvex_prices(self):
        surface = pd.DataFrame([
            {"option_type":"CALL","strike":strike,"maturity_years":0.5,"spot":100,
             "risk_free_rate":0.04,"dividend_yield":0.01,"implied_volatility":0.2,
             "total_variance":0.02,"market_price":price}
            for strike, price in [(90, 12), (100, 11), (110, 7)]
        ])
        result = diagnose_option_surface(surface)
        self.assertFalse(result["butterfly_pass"])
        self.assertGreater(len(result["butterfly_violations"]), 0)

    def test_portfolio_stress_zero_shock_has_zero_pnl(self):
        positions = pd.DataFrame([{
            "option_type":"CALL","side":"LONG","quantity":2,"multiplier":100,
            "spot":100,"strike":100,"maturity_years":0.5,"risk_free_rate":0.04,
            "dividend_yield":0.01,"implied_volatility":0.25,
        }])
        detail, summary = aggregate_option_portfolio_stress(
            positions, spot_shocks=(0,), vol_shocks=(0,), rate_shocks_bps=(0,), day_steps=(0,)
        )
        self.assertEqual(len(detail), 1)
        self.assertAlmostEqual(float(summary.portfolio_pnl.iloc[0]), 0.0, places=8)

    def test_portfolio_stress_applies_short_sign_and_multiplier(self):
        positions = pd.DataFrame([{
            "option_type":"CALL","side":"SHORT","quantity":3,"multiplier":100,
            "spot":100,"strike":100,"maturity_years":0.5,"risk_free_rate":0.04,
            "dividend_yield":0.01,"implied_volatility":0.25,
        }])
        detail, summary = aggregate_option_portfolio_stress(
            positions, spot_shocks=(0.1,), vol_shocks=(0,), rate_shocks_bps=(0,), day_steps=(0,)
        )
        self.assertLess(float(summary.portfolio_pnl.iloc[0]), 0.0)
        self.assertAlmostEqual(float(summary.portfolio_pnl.iloc[0]), float(detail.portfolio_pnl.sum()))

    def test_option_portfolio_greek_aggregation_rejects_overflow(self):
        from streamlit_app.options_pricing_greeks import aggregate_option_portfolio
        positions = pd.DataFrame([{
            "option_type": "CALL", "side": "LONG", "quantity": 1e308,
            "multiplier": 1e308, "spot": 100, "strike": 100,
            "maturity_years": 0.5, "risk_free_rate": 0.04,
            "dividend_yield": 0.01, "implied_volatility": 0.25,
        }])
        with self.assertRaisesRegex(ValueError, "finite"):
            aggregate_option_portfolio(positions)

    def test_option_stress_rejects_overflowing_pnl(self):
        positions = pd.DataFrame([{
            "option_type": "CALL", "side": "LONG", "quantity": 1e308,
            "multiplier": 1e308, "spot": 100, "strike": 100,
            "maturity_years": 0.5, "risk_free_rate": 0.04,
            "dividend_yield": 0.01, "implied_volatility": 0.25,
        }])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            aggregate_option_portfolio_stress(
                positions, spot_shocks=(0.1,), vol_shocks=(0,),
                rate_shocks_bps=(0,), day_steps=(0,)
            )

    def test_portfolio_stress_rejects_invalid_scenario(self):
        positions = pd.DataFrame([{
            "option_type":"CALL","side":"LONG","quantity":1,"multiplier":100,
            "spot":100,"strike":100,"maturity_years":0.5,"risk_free_rate":0.04,
            "dividend_yield":0.01,"implied_volatility":0.25,
        }])
        with self.assertRaisesRegex(ValueError, "remain positive"):
            aggregate_option_portfolio_stress(positions, spot_shocks=(-1.1,))

    def test_pricing_rejects_extreme_maturity_before_discount_overflow(self):
        with self.assertRaisesRegex(ValueError, "Maturity"):
            black_scholes_price(100, 100, 1e200, 0.04, 0.01, 0.2)

    def test_pricing_uses_log_difference_for_extreme_spot_strike_ratio(self):
        price = black_scholes_price(1e300, 1e-300, 0.1, 0.01, 0.0, 0.2)
        self.assertTrue(pd.notna(price))
        self.assertGreaterEqual(price, 0.0)

    def test_surface_diagnostics_reject_nonfinite_rate_inputs(self):
        surface = pd.DataFrame([{
            "option_type":"CALL","strike":100,"maturity_years":0.5,"spot":100,
            "risk_free_rate":float("inf"),"dividend_yield":0.01,
            "implied_volatility":0.2,"total_variance":0.02,
        }])
        with self.assertRaisesRegex(ValueError, "finite"):
            diagnose_option_surface(surface)

    def test_butterfly_check_count_reports_checks_not_only_violations(self):
        surface = pd.DataFrame([
            {"option_type":"CALL","strike":strike,"maturity_years":0.5,"spot":100,
             "risk_free_rate":0.04,"dividend_yield":0.01,"implied_volatility":0.2,
             "total_variance":0.02,"market_price":price}
            for strike, price in [(90, 15), (100, 10), (110, 6), (120, 3)]
        ])
        result = diagnose_option_surface(surface)
        self.assertEqual(result["butterfly_check_count"], 2)
        self.assertEqual(len(result["butterfly_violations"]), 0)

    def test_stress_rejects_spot_shock_at_or_below_minus_one_hundred_percent(self):
        positions = pd.DataFrame([{
            "option_type":"CALL","side":"LONG","quantity":1,"multiplier":100,
            "spot":100,"strike":100,"maturity_years":0.5,"risk_free_rate":0.04,
            "dividend_yield":0.01,"implied_volatility":0.25,
        }])
        with self.assertRaisesRegex(ValueError, "spot shock"):
            aggregate_option_portfolio_stress(positions, spot_shocks=(-1.0,))


    def test_stress_rejects_empty_scenario_dimension(self):
        positions = pd.DataFrame([{
            "option_type":"CALL","side":"LONG","quantity":1,"multiplier":100,
            "spot":100,"strike":100,"maturity_years":0.5,"risk_free_rate":0.04,
            "dividend_yield":0.01,"implied_volatility":0.25,
        }])
        with self.assertRaisesRegex(ValueError, "at least one value"):
            aggregate_option_portfolio_stress(positions, vol_shocks=())

    def test_stress_rejects_excessive_cartesian_grid(self):
        positions = pd.DataFrame([{
            "option_type":"CALL","side":"LONG","quantity":1,"multiplier":100,
            "spot":100,"strike":100,"maturity_years":0.5,"risk_free_rate":0.04,
            "dividend_yield":0.01,"implied_volatility":0.25,
        }])
        with self.assertRaisesRegex(ValueError, "5,000"):
            aggregate_option_portfolio_stress(
                positions,
                spot_shocks=tuple([0.0] * 11),
                vol_shocks=tuple([0.0] * 11),
                rate_shocks_bps=tuple([0.0] * 11),
                day_steps=tuple([0] * 11),
            )


if __name__ == "__main__":
    unittest.main()
