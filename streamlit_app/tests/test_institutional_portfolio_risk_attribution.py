import unittest
import numpy as np
from streamlit_app.institutional_portfolio_optimization import portfolio_volatility_attribution

class InstitutionalPortfolioRiskAttributionTests(unittest.TestCase):
    def test_euler_components_reconcile_to_portfolio_volatility(self):
        w=np.array([0.4,0.35,0.25])
        cov=np.array([[0.040,0.012,0.004],[0.012,0.0625,0.006],[0.004,0.006,0.0225]])
        result=portfolio_volatility_attribution(w,cov,["A","B","C"])
        vol=float(np.sqrt(w@cov@w))
        self.assertAlmostEqual(float(result["Component Volatility"].sum()),vol,places=12)
        self.assertAlmostEqual(float(result["Risk Contribution (%)"].sum()),100.0,places=10)
    def test_hedging_asset_can_have_negative_euler_contribution(self):
        result=portfolio_volatility_attribution([0.5,0.5],[[0.04,-0.015],[-0.015,0.0225]],["RISK","HEDGE"])
        self.assertLess(float(result.loc[result.Asset=="HEDGE","Component Volatility"].iloc[0]),0.0)
        self.assertAlmostEqual(float(result["Risk Contribution (%)"].sum()),100.0,places=10)
    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError,"symmetric"):
            portfolio_volatility_attribution([0.5,0.5],[[1.0,0.2],[0.1,1.0]],["A","B"])
        with self.assertRaisesRegex(ValueError,"non-negative"):
            portfolio_volatility_attribution([1.1,-0.1],np.eye(2),["A","B"])
        with self.assertRaisesRegex(ValueError,"positive"):
            portfolio_volatility_attribution([0.5,0.5],np.zeros((2,2)),["A","B"])

if __name__=="__main__":
    unittest.main()
