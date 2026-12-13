from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    required: bool = False
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class TargetSchema:
    name: str
    description: str
    fields: tuple[Field, ...]
    key_fields: tuple[str, ...] = ()


def _f(name: str, kind: str, required: bool = False, *aliases: str) -> Field:
    return Field(name, kind, required, tuple(aliases))


SCHEMAS: dict[str, TargetSchema] = {
    "OHLCV": TargetSchema("OHLCV", "Price bars per instrument and period", (
        _f("symbol","string",True,"ticker","code","instrument"),
        _f("timestamp","date",True,"date","datetime","time","period"),
        _f("open","number",True,"opening_price","open_price","o"),
        _f("high","number",True,"day_high","high_price","h"),
        _f("low","number",True,"day_low","low_price","l"),
        _f("close","number",True,"price","last","adj_close","close_price","c"),
        _f("volume","number",True,"vol","qty","quantity","v"),
        _f("vwap","number",False,"volume_weighted_average_price"),
        _f("trades","integer",False,"trade_count","number_of_trades"),
    ), ("symbol","timestamp")),
    "QUOTE": TargetSchema("QUOTE", "Latest quote snapshot per symbol", (
        _f("symbol","string",True,"ticker","code"),
        _f("timestamp","date",True,"date","datetime","time","asof"),
        _f("price","number",True,"last","close","ltp","last_price"),
        _f("bid","number",False,"best_bid"),
        _f("ask","number",False,"best_ask"),
        _f("bidSize","number",False,"bid_size","bidsize"),
        _f("askSize","number",False,"ask_size","asksize"),
        _f("volume","number",False,"vol","qty"),
        _f("change","number",False,"price_change"),
        _f("changePercent","number",False,"change_pct","pct_change"),
        _f("open","number",False,"day_open"),
        _f("high","number",False,"day_high"),
        _f("low","number",False,"day_low"),
        _f("previousClose","number",False,"previous_close","prev_close"),
    ), ("symbol","timestamp")),
    "TICK": TargetSchema("TICK", "Individual executed trades", (
        _f("symbol","string",True,"ticker","code"),
        _f("timestamp","date",True,"date","datetime","time","trade_time"),
        _f("price","number",True,"trade_price","last"),
        _f("quantity","number",True,"qty","size","volume"),
        _f("side","string",False,"trade_side","direction"),
        _f("tradeId","string",False,"trade_id","id","execution_id"),
    ), ("tradeId",)),
    "ORDER": TargetSchema("ORDER", "Order lifecycle records", (
        _f("orderId","string",True,"order_id","id","client_order_id"),
        _f("symbol","string",True,"ticker","instrument"),
        _f("side","string",True,"direction"),
        _f("type","string",True,"order_type"),
        _f("quantity","number",True,"qty","order_qty"),
        _f("filledQuantity","number",False,"filled_qty","executed_qty"),
        _f("price","number",False,"limit_price"),
        _f("averagePrice","number",False,"average_price","avg_price"),
        _f("status","string",True,"order_status","state"),
        _f("timestamp","date",True,"date","datetime","created_at"),
        _f("exchange","string",False,"venue"),
    ), ("orderId",)),
    "POSITION": TargetSchema("POSITION", "Open instrument positions", (
        _f("symbol","string",True,"ticker","instrument"),
        _f("quantity","number",True,"qty","position_qty"),
        _f("averagePrice","number",True,"average_price","avg_price","entry_price"),
        _f("currentPrice","number",False,"current_price","last_price","mark_price"),
        _f("marketValue","number",False,"market_value","value"),
        _f("costBasis","number",False,"cost_basis","book_value"),
        _f("pnl","number",False,"unrealized_pnl","unrealised_pnl"),
        _f("pnlPercent","number",False,"pnl_percent","return_pct"),
        _f("exchange","string",False,"venue"),
    ), ("symbol",)),
    "PORTFOLIO": TargetSchema("PORTFOLIO", "Portfolio valuation snapshots", (
        _f("timestamp","date",True,"date","datetime","asof"),
        _f("totalValue","number",True,"total_value","nav","equity"),
        _f("cash","number",False,"cash_balance"),
        _f("invested","number",False,"invested_capital"),
        _f("marketValue","number",False,"market_value","holdings_value"),
        _f("pnl","number",False,"unrealized_pnl","unrealised_pnl"),
        _f("pnlPercent","number",False,"pnl_percent","return_pct"),
        _f("dayPnl","number",False,"day_pnl","daily_pnl"),
    ), ("timestamp",)),
    "INSTRUMENT": TargetSchema("INSTRUMENT", "Instrument master/reference data", (
        _f("symbol","string",True,"ticker","code","instrument_code"),
        _f("name","string",True,"company","instrument_name","description"),
        _f("exchange","string",False,"venue","market"),
        _f("instrumentType","string",False,"instrument_type","asset_class","type"),
        _f("currency","string",False,"ccy"),
        _f("isin","string",False,"security_id"),
        _f("lotSize","number",False,"lot_size","board_lot"),
        _f("tickSize","number",False,"tick_size","min_tick"),
    ), ("symbol",)),
    "TIMESERIES": TargetSchema("TIMESERIES", "Single observation series by date", (
        _f("series","string",False,"series_id","indicator","name"),
        _f("date","date",True,"timestamp","period","observation_date"),
        _f("value","number",True,"observation","amount","close"),
        _f("unit","string",False,"units"),
    ), ("series","date")),
    "MACRO": TargetSchema("MACRO", "Country/indicator observations by financial period", (
        _f("country","string",True,"country_code","economy","geo"),
        _f("indicator","string",True,"series","series_id","indicator_id","metric"),
        _f("period","period",True,"date","year","quarter","month","time_period"),
        _f("value","number",True,"observation","amount"),
        _f("unit","string",False,"units"),
    ), ("country","indicator","period")),
}


def schema_names() -> list[str]:
    return list(SCHEMAS)


def get_schema(name: str) -> TargetSchema:
    try:
        return SCHEMAS[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported target schema: {name}") from exc


def suggest_columns(target_schema: TargetSchema, source_columns: list[Any]) -> dict[str, Any | None]:
    normalized = {str(column).strip().casefold().replace("_","").replace("-","").replace(" ",""): column
                  for column in source_columns}
    suggestions: dict[str, Any | None] = {}
    for field in target_schema.fields:
        candidates = (field.name,) + field.aliases
        suggestions[field.name] = next(
            (normalized[key] for alias in candidates
             if (key := str(alias).strip().casefold().replace("_","").replace("-","").replace(" ","")) in normalized),
            None,
        )
    return suggestions


def validate_schema_output(frame: pd.DataFrame, schema_name: str) -> pd.DataFrame:
    """Cross-field and domain checks after type conversion; never silently edits values."""
    spec = get_schema(schema_name)
    issues: list[dict[str, Any]] = []

    def add_mask(mask: pd.Series, field: str, message: str) -> None:
        for idx in frame.index[mask.fillna(False)]:
            issues.append({"source_row": idx, "field": field, "issue": message})

    for field in spec.fields:
        if field.required and field.name not in frame.columns:
            issues.append({"source_row": None, "field": field.name, "issue": "required schema field is not mapped"})

    if schema_name == "OHLCV":
        price_fields = [name for name in ("open","high","low","close") if name in frame]
        for col in price_fields:
            add_mask(frame[col].notna() & (frame[col] <= 0), col, "price must be positive")
        if {"high","low"}.issubset(frame.columns):
            add_mask(frame["high"].notna() & frame["low"].notna() & (frame["high"] < frame["low"]),
                     "high/low", "high is below low")
            for col in ("open","close"):
                if col in frame:
                    add_mask(frame[col].notna() & frame["high"].notna() & (frame[col] > frame["high"]),
                             col, f"{col} is above high")
                    add_mask(frame[col].notna() & frame["low"].notna() & (frame[col] < frame["low"]),
                             col, f"{col} is below low")
        if "volume" in frame:
            add_mask(frame["volume"].notna() & (frame["volume"] < 0), "volume", "volume cannot be negative")
    elif schema_name == "QUOTE":
        if "price" in frame:
            add_mask(frame["price"].notna() & (frame["price"] <= 0), "price", "last price must be positive")
        if {"bid","ask"}.issubset(frame.columns):
            add_mask(frame["bid"].notna() & frame["ask"].notna() & (frame["bid"] > frame["ask"]),
                     "bid/ask", "bid exceeds ask")
        for col in ("bid","ask"):
            if col in frame:
                add_mask(frame[col].notna() & (frame[col] <= 0), col, f"{col} must be positive")
        for col in ("bidSize","askSize","volume"):
            if col in frame:
                add_mask(frame[col].notna() & (frame[col] < 0), col, f"{col} cannot be negative")
    elif schema_name == "TICK":
        if "price" in frame:
            add_mask(frame["price"].notna() & (frame["price"] <= 0), "price", "trade price must be positive")
        if "quantity" in frame:
            add_mask(frame["quantity"].notna() & (frame["quantity"] <= 0), "quantity", "trade quantity must be positive")
        if "side" in frame:
            allowed = {"BUY","SELL","UNKNOWN"}
            bad = frame["side"].notna() & ~frame["side"].astype(str).str.upper().isin(allowed)
            add_mask(bad, "side", "side must be BUY, SELL or UNKNOWN")
    elif schema_name == "ORDER":
        if "quantity" in frame:
            add_mask(frame["quantity"].notna() & (frame["quantity"] <= 0), "quantity", "order quantity must be positive")
        if {"quantity","filledQuantity"}.issubset(frame.columns):
            add_mask(frame["filledQuantity"].notna() & frame["quantity"].notna() & (
                (frame["filledQuantity"] < 0) | (frame["filledQuantity"] > frame["quantity"])
            ), "filledQuantity", "filled quantity is outside [0, quantity]")
        if "side" in frame:
            bad = frame["side"].notna() & ~frame["side"].astype(str).str.upper().isin({"BUY","SELL"})
            add_mask(bad, "side", "order side must be BUY or SELL")
        if "type" in frame:
            bad = frame["type"].notna() & ~frame["type"].astype(str).str.upper().isin(
                {"MARKET","LIMIT","STOP","STOP_LIMIT","STOP-LIMIT"}
            )
            add_mask(bad, "type", "unsupported order type")
        if "status" in frame:
            allowed = {"PENDING","OPEN","NEW","PARTIALLY_FILLED","FILLED","CANCELLED","CANCELED",
                       "REJECTED","EXPIRED","PENDING_CANCEL","CANCEL_PENDING"}
            bad = frame["status"].notna() & ~frame["status"].astype(str).str.upper().isin(allowed)
            add_mask(bad, "status", "unsupported order status")
        for col in ("price","averagePrice"):
            if col in frame:
                add_mask(frame[col].notna() & (frame[col] <= 0), col, f"{col} must be positive")
    elif schema_name == "POSITION":
        if "averagePrice" in frame:
            add_mask(frame["averagePrice"].notna() & (frame["averagePrice"] <= 0),
                     "averagePrice", "average entry price must be positive")
        if "currentPrice" in frame:
            add_mask(frame["currentPrice"].notna() & (frame["currentPrice"] <= 0),
                     "currentPrice", "current price must be positive")
    elif schema_name == "INSTRUMENT":
        for col in ("lotSize","tickSize"):
            if col in frame:
                add_mask(frame[col].notna() & (frame[col] <= 0), col, f"{col} must be positive")

    return pd.DataFrame(issues, columns=["source_row","field","issue"])
