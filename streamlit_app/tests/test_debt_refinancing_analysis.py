import pandas as pd
import pytest

from debt_refinancing_analysis import analyze_refinancing_options


def _inputs():
    loans = pd.DataFrame([{
        "Loan ID": "L1", "Borrower Entity": "Borrower A", "Lender Entity": "Bank A", "Currency": "USD",
        "As Of Date": "2026-12-16", "Outstanding Principal": 1_000_000,
        "Current Annual Rate": 0.08, "Remaining Months": 36, "Discount Annual Rate": 0.07,
        "Prepayment Penalty": 0.01,
    }])
    offers = pd.DataFrame([
        {"Offer ID": "O1", "Loan ID": "L1", "New Lender": "Bank B", "New Annual Rate": 0.05,
         "New Term Months": 36, "Upfront Fee": 2000, "Other Closing Costs": 1000},
        {"Offer ID": "O2", "Loan ID": "L1", "New Lender": "Bank C", "New Annual Rate": 0.09,
         "New Term Months": 48, "Upfront Fee": 1000, "Other Closing Costs": 0},
    ])
    return loans, offers


def test_lower_rate_offer_has_better_pv_savings():
    loans, offers = _inputs()
    result = analyze_refinancing_options(loans, offers)
    rows = result["offers"].set_index("Offer ID")
    assert rows.loc["O1", "PV Savings"] > rows.loc["O2", "PV Savings"]
    assert result["best_offer_by_loan"].iloc[0]["Offer ID"] == "O1"


def test_unknown_loan_reference_rejected():
    loans, offers = _inputs()
    offers.loc[0, "Loan ID"] = "UNKNOWN"
    with pytest.raises(ValueError, match="unknown Loan ID"):
        analyze_refinancing_options(loans, offers)


def test_duplicate_offer_id_rejected():
    loans, offers = _inputs()
    offers.loc[1, "Offer ID"] = "O1"
    with pytest.raises(ValueError, match="Offer ID must be unique"):
        analyze_refinancing_options(loans, offers)


def test_negative_closing_cost_rejected():
    loans, offers = _inputs()
    offers.loc[0, "Upfront Fee"] = -1
    with pytest.raises(ValueError, match="costs cannot be negative"):
        analyze_refinancing_options(loans, offers)


def test_borrower_and_lender_must_differ():
    loans, offers = _inputs()
    loans.loc[0, "Lender Entity"] = "Borrower A"
    with pytest.raises(ValueError, match="distinct legal entities"):
        analyze_refinancing_options(loans, offers)
