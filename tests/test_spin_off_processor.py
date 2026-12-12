from __future__ import annotations

import pytest

from streamlit_app.portfolio_ledger import account_snapshot, create_account
from streamlit_app.rights_subscription import apply_rights_subscription
from streamlit_app.spin_off_processor import apply_spin_off


def seeded(tmp_path):
    db = tmp_path / "ledger.sqlite3"
    create_account("SPIN-TEST", "Spin Test", 100000, "IDR", db)
    apply_rights_subscription("SPIN-TEST", "SEED-1", "PARENT.JK", 100, 100, "IDR", 0, db)
    return db


def test_spin_off_adds_child_and_preserves_total_basis_and_cash(tmp_path):
    db = seeded(tmp_path)
    before = account_snapshot("SPIN-TEST", db)
    result = apply_spin_off("SPIN-TEST", "SPIN-1", "PARENT.JK", "CHILD.JK", 0.5, 20, db)
    after = account_snapshot("SPIN-TEST", db)
    positions = {p["symbol"]: p for p in after["positions"]}
    assert result["status"] == "posted"
    assert positions["PARENT.JK"]["quantity"] == pytest.approx(100)
    assert positions["PARENT.JK"]["average_cost"] == pytest.approx(80)
    assert positions["CHILD.JK"]["quantity"] == pytest.approx(50)
    assert positions["CHILD.JK"]["average_cost"] == pytest.approx(40)
    assert after["cash"] == pytest.approx(before["cash"])
    assert result["total_basis_after"] == pytest.approx(result["total_basis_before"])


def test_spin_off_merges_basis_into_existing_child_position(tmp_path):
    db = seeded(tmp_path)
    apply_rights_subscription("SPIN-TEST", "SEED-2", "CHILD.JK", 10, 50, "IDR", 0, db)
    result = apply_spin_off("SPIN-TEST", "SPIN-2", "PARENT.JK", "CHILD.JK", 1, 25, db)
    pos = {p["symbol"]: p for p in account_snapshot("SPIN-TEST", db)["positions"]}["CHILD.JK"]
    assert pos["quantity"] == pytest.approx(110)
    assert pos["average_cost"] == pytest.approx((500 + 2500) / 110)
    assert result["total_basis_before"] == pytest.approx(result["total_basis_after"])


def test_spin_off_duplicate_and_reference_conflict(tmp_path):
    db = seeded(tmp_path)
    first = apply_spin_off("SPIN-TEST", "SPIN-1", "PARENT.JK", "CHILD.JK", 1, 20, db)
    second = apply_spin_off("SPIN-TEST", "SPIN-1", "PARENT.JK", "CHILD.JK", 1, 20, db)
    assert first["status"] == "posted"
    assert second["status"] == "duplicate"
    with pytest.raises(ValueError, match="Reference spin-off"):
        apply_spin_off("SPIN-TEST", "SPIN-1", "PARENT.JK", "OTHER.JK", 1, 20, db)


@pytest.mark.parametrize("ratio,allocation", [(0, 20), (1, 0), (1, 100), (float("nan"), 20)])
def test_spin_off_rejects_invalid_parameters(tmp_path, ratio, allocation):
    db = seeded(tmp_path)
    with pytest.raises(ValueError):
        apply_spin_off("SPIN-TEST", "SPIN-1", "PARENT.JK", "CHILD.JK", ratio, allocation, db)


def test_spin_off_requires_existing_parent(tmp_path):
    db = seeded(tmp_path)
    with pytest.raises(ValueError, match="Tidak ada posisi parent"):
        apply_spin_off("SPIN-TEST", "SPIN-1", "MISSING.JK", "CHILD.JK", 1, 20, db)
