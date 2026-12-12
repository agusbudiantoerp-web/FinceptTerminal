import pytest

from streamlit_app.order_management import create_order, transition_order, amend_order


def order(side="BUY", order_type="MARKET", tif="DAY", limit_price=None):
    return create_order("AAA", side, order_type, 10, 100, limit_price=limit_price,
                        stop_price=95 if order_type in {"STOP", "STOP_LIMIT"} else None, tif=tif)


def test_buy_limit_rejects_fill_above_limit():
    ticket = order(order_type="LIMIT", limit_price=99)
    with pytest.raises(ValueError, match="BUY limit"):
        transition_order(ticket, "FILL", 10, 100)


def test_sell_limit_rejects_fill_below_limit():
    ticket = order(side="SELL", order_type="LIMIT", limit_price=101)
    with pytest.raises(ValueError, match="SELL limit"):
        transition_order(ticket, "FILL", 10, 100)


def test_buy_limit_accepts_better_or_equal_price():
    ticket = order(order_type="LIMIT", limit_price=101)
    updated, event = transition_order(ticket, "FILL", 10, 100)
    assert updated["Status"] == "PAPER FILLED"
    assert updated["Average Fill Price"] == 100
    assert event["New Status"] == "PAPER FILLED"


def test_fok_rejects_partial_fill():
    ticket = order(tif="FOK")
    with pytest.raises(ValueError, match="FOK"):
        transition_order(ticket, "PARTIAL_FILL", 5, 100)


def test_ioc_partial_fill_cancels_remainder():
    ticket = order(tif="IOC")
    updated, event = transition_order(ticket, "PARTIAL_FILL", 4, 99)
    assert updated["Status"] == "PAPER CANCELLED"
    assert updated["Filled Quantity"] == 4
    assert updated["Remaining Quantity"] == 6
    assert updated["Event Note"] == "IOC_REMAINDER_CANCELLED"
    assert event["New Status"] == "PAPER CANCELLED"


def test_ioc_full_fill_is_filled_not_cancelled():
    ticket = order(tif="IOC")
    updated, _ = transition_order(ticket, "FILL", 10, 100)
    assert updated["Status"] == "PAPER FILLED"


def test_stop_limit_requires_trigger_before_fill_and_respects_limit():
    ticket = order(order_type="STOP_LIMIT", limit_price=102)
    with pytest.raises(ValueError, match="Trigger stop"):
        transition_order(ticket, "FILL", 10, 100)
    triggered, _ = transition_order(ticket, "TRIGGER")
    with pytest.raises(ValueError, match="BUY limit"):
        transition_order(triggered, "FILL", 10, 103)


def test_amend_order_updates_remaining_and_records_previous_values():
    ticket=order(order_type="LIMIT",limit_price=101)
    partially_filled,event=transition_order(ticket,"PARTIAL_FILL",4,100)
    amended,audit=amend_order(partially_filled,new_quantity=12,new_limit_price=102)
    assert amended["Quantity"]==12
    assert amended["Filled Quantity"]==4
    assert amended["Remaining Quantity"]==8
    assert amended["Limit Price"]==102
    assert audit["Action"]=="AMEND"
    assert audit["Previous Quantity"]==10
    assert audit["New Quantity"]==12


def test_amend_order_cannot_reduce_below_filled_quantity():
    ticket=order()
    partially_filled,_=transition_order(ticket,"PARTIAL_FILL",6,100)
    with pytest.raises(ValueError,match="below already filled"):
        amend_order(partially_filled,new_quantity=5)


def test_amend_order_rejects_terminal_orders():
    ticket=order()
    filled,_=transition_order(ticket,"FILL",10,100)
    with pytest.raises(ValueError,match="active"):
        amend_order(filled,new_quantity=12)


def test_amend_stop_limit_requires_valid_trigger_and_limit():
    ticket=order(order_type="STOP_LIMIT",limit_price=102)
    invalid=dict(ticket)
    invalid["Stop Price"]=None
    with pytest.raises(ValueError,match="stop trigger"):
        amend_order(invalid,new_stop_price=None)
    amended,_=amend_order(ticket,new_quantity=15,new_limit_price=103,new_stop_price=97)
    assert amended["Limit Price"]==103
    assert amended["Stop Price"]==97
