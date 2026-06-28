"""
Refactored liquidation maker-filter pipeline.

What changed vs the messy day file:
- one run_train, one run_eval, one run_experiment;
- no repeated override blocks;
- no empty/unused train/eval bodies;
- train/eval process all days, but trades are read and processed in chunks;
- external parameters: turnover, chunk_rows, max_chunks_per_day, target_type, LightGBM params;
- Bybit shift is applied once after raw timestamp filtering.
"""

from __future__ import annotations

import gc
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal

import numpy as np
import pandas as pd

try:
    import pyarrow.dataset as ds
except Exception:
    ds = None

Frame = pd.DataFrame
Tau = Literal[30, 120, 300]
Symbol = Literal["btcusdt", "ethusdt"]

TAUS: tuple[int, ...] = (30, 120, 300)
SYMBOLS: tuple[Symbol, ...] = ("btcusdt", "ethusdt")

BYBIT_LAG_US: int = 200_000
NOTIONAL_CLIP: float = 100_000.0
MAKER_REBATE_BPS: float = 0.5
TURNOVER_FLOOR_PER_DAY: float = 500_000.0
US_PER_SECOND: int = 1_000_000

TRAIN_START = pd.Timestamp("2025-12-01", tz="UTC")
TRAIN_END   = pd.Timestamp("2026-02-01", tz="UTC")
VAL_START   = pd.Timestamp("2026-02-01", tz="UTC")
VAL_END     = pd.Timestamp("2026-03-01", tz="UTC")

SPLIT_RANGES: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {
    "train": (TRAIN_START, TRAIN_END),
    "validation": (VAL_START, VAL_END),
}


@dataclass
class ScoreReport:
    tau: int
    score: float
    pnl_all: float
    pnl_kept: float
    pnl_filtered: float
    kept_turnover_per_day: float
    filtered_turnover_per_day: float
    constraint_ok: bool
    n_trades: int
    n_valid: int
    n_kept: int
    n_filtered: int
    n_edge: int


@dataclass
class FeatureConfig:
    liq_halflives_s: tuple[float, ...] = (1.0, 5.0, 30.0)
    flow_windows_s: tuple[float, ...] = (1.0, 5.0, 30.0)
    book_windows_s: tuple[float, ...] = (1.0, 10.0)
    use_opp_side_liq: bool = True


@dataclass
class StrategyParams:
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)
    thresholds: dict[tuple[str, int], float] = field(default_factory=dict)


@dataclass
class FittedPipeline:
    feature_config: FeatureConfig
    models: dict[tuple[str, int], Any] = field(default_factory=dict)
    use_ml: bool = False
    strategy_params: StrategyParams | None = None
    target_turnover_per_day: float = TURNOVER_FLOOR_PER_DAY
    target_type: str = "pnl"
    model_params: dict[str, Any] = field(default_factory=dict)
    feature_cols: dict[str, list[str]] = field(default_factory=dict)
    train_chunk_rows: int | None = None
    max_chunks_per_day: int | None = None


FITTED: FittedPipeline | None = None


# ===========================================================================
# Basic helpers
# ===========================================================================

def _ts_us(x: pd.Timestamp) -> int:
    return int(x.value // 1_000)


def _split_days(split: str) -> list[pd.Timestamp]:
    start, end = SPLIT_RANGES[split]
    return list(pd.date_range(start, end - pd.Timedelta(days=1), freq="D", tz="UTC"))


def _std_side(x: pd.Series) -> pd.Series:
    y = x.astype(str).str.lower().str.strip()
    return y.replace({
        "b": "buy", "s": "sell", "bid": "buy", "ask": "sell",
        "long": "buy", "short": "sell",
    })


def _normalize_timestamp_us(sr: pd.Series) -> pd.Series:
    if np.issubdtype(sr.dtype, np.datetime64):
        return (pd.to_datetime(sr, utc=True).astype("int64") // 1_000).astype("int64")
    v = pd.to_numeric(sr, errors="coerce").astype("float64")
    med = np.nanmedian(np.abs(v.to_numpy())) if len(v) else 0
    if med > 1e17:       # ns
        v = v / 1_000.0
    elif med < 1e14:     # ms
        v = v * 1_000.0
    return v.astype("int64")


def _prepare_frame(df: Frame, kind: str, symbol: str | None = None) -> Frame:
    rename = {
        "ts": "timestamp", "time": "timestamp", "local_timestamp": "timestamp", "event_time": "timestamp",
        "symbol": "ticker", "instrument": "ticker",
        "qty": "amount", "quantity": "amount", "size": "amount",
        "bid": "bid_price", "ask": "ask_price",
        "bid_qty": "bid_amount", "ask_qty": "ask_amount",
        "bid_size": "bid_amount", "ask_size": "ask_amount",
        "best_bid": "bid_price", "best_ask": "ask_price",
    }
    df = df.copy(deep=False)
    df.columns = [rename.get(str(c).lower().strip(), str(c).lower().strip()) for c in df.columns]

    if "timestamp" not in df.columns:
        raise ValueError(f"{kind}: missing timestamp column")

    if not np.issubdtype(df["timestamp"].dtype, np.integer):
        df["timestamp"] = _normalize_timestamp_us(df["timestamp"])
    else:
        df["timestamp"] = df["timestamp"].astype("int64", copy=False)

    if "ticker" not in df.columns:
        if symbol is None:
            raise ValueError(f"{kind}: missing ticker/symbol column")
        df["ticker"] = symbol

    df["ticker"] = (
        df["ticker"].astype(str).str.lower()
        .str.replace("perp:", "", regex=False)
        .astype("category")
    )

    if "side" in df.columns:
        df["side"] = _std_side(df["side"]).astype("category")

    for c in ("price", "amount", "bid_price", "bid_amount", "ask_price", "ask_amount"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce", downcast="float")

    if not df["timestamp"].is_monotonic_increasing:
        df = df.sort_values("timestamp", kind="mergesort")

    if not isinstance(df.index, pd.RangeIndex) or df.index.start != 0 or df.index.step != 1:
        df = df.reset_index(drop=True)

    return df


def _manual_parquet_path(data_dir: str, symbol: str, kind: str) -> str:
    paths = {
        "trades": os.path.join(data_dir, "binance_trades", f"perp_{symbol}.parquet"),
        "bbo": os.path.join(data_dir, "binance_booktickers", f"perp_{symbol}.parquet"),
        "liq_binance": os.path.join(data_dir, "binance_liquidations", f"perp_{symbol}.parquet"),
        "liq_bybit": os.path.join(data_dir, "bybit_liquidations", f"{symbol}.parquet"),
    }
    path = paths[kind]
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def _read_parquet_filtered(path: str, columns: list[str], start: pd.Timestamp, end: pd.Timestamp) -> Frame:
    filters = [("timestamp", ">=", _ts_us(start)), ("timestamp", "<", _ts_us(end))]
    return pd.read_parquet(path, columns=columns, filters=filters)


def _iter_parquet_filtered_batches(
    path: str,
    columns: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    batch_rows: int,
) -> Iterator[Frame]:
    """
    Read parquet filtered batches and combine pyarrow record batches
    into approximately batch_rows rows.
    """
    if ds is None:
        df = _read_parquet_filtered(path, columns, start, end)
        for a in range(0, len(df), int(batch_rows)):
            yield df.iloc[a:a + int(batch_rows)].reset_index(drop=True)
        return

    dataset = ds.dataset(path, format="parquet")
    filt = (ds.field("timestamp") >= _ts_us(start)) & (ds.field("timestamp") < _ts_us(end))

    scanner = dataset.scanner(
        columns=columns,
        filter=filt,
        batch_size=min(int(batch_rows), 1_048_576),
    )

    parts = []
    rows = 0

    for batch in scanner.to_batches():
        if not batch.num_rows:
            continue

        df = batch.to_pandas()
        parts.append(df)
        rows += len(df)

        if rows >= int(batch_rows):
            out = pd.concat(parts, ignore_index=True)
            yield out
            parts = []
            rows = 0

    if parts:
        yield pd.concat(parts, ignore_index=True)

def compute_num_days(trades: Frame) -> float:
    if trades is None or trades.empty:
        return 1.0
    ts = trades["timestamp"].to_numpy("int64")
    span = (np.nanmax(ts) - np.nanmin(ts)) / (US_PER_SECOND * 86400.0)
    return float(max(1e-12, span + 1.0 / 86400.0))


def detect_symbol(trades: Frame) -> Symbol:
    if "ticker" not in trades.columns:
        raise ValueError("trades must contain ticker column")
    vals = trades["ticker"].astype(str).str.lower().str.replace("perp:", "", regex=False)
    found = sorted({v for v in vals.unique() if v in SYMBOLS})
    if len(found) != 1:
        raise ValueError(f"mixed or unknown ticker values: {sorted(vals.unique())[:10]}")
    return found[0]  # type: ignore[return-value]


# ===========================================================================
# Data layer
# ===========================================================================

def load_data_with_required_preprocess(
    data_dir: str,
    symbol: Symbol,
    split: str | None = None,
) -> tuple[Frame, Frame, Frame, Frame]:
    """
    Load frames for one symbol. This function is kept for compatibility.
    For large train/eval, use iter_data_day_chunks() instead.
    """
    if split is None:
        raise ValueError("split=None would read the full parquet; use split or iter_data_day_chunks")

    if split not in SPLIT_RANGES:
        raise ValueError(f"unknown split: {split}")

    start, end = SPLIT_RANGES[split]
    return _load_day_frames(data_dir, symbol, start, end, include_trades=True)


def _load_day_frames(
    data_dir: str,
    symbol: Symbol,
    start: pd.Timestamp,
    end: pd.Timestamp,
    include_trades: bool,
) -> tuple[Frame, Frame, Frame, Frame]:
    paths = {k: _manual_parquet_path(data_dir, symbol, k) for k in ("trades", "bbo", "liq_binance", "liq_bybit")}

    # bbo gets future buffer for markout; liq/bbo get lookback for causal features
    lookback = pd.Timedelta(minutes=5)
    future = pd.Timedelta(minutes=5)

    if include_trades:
        trades = _read_parquet_filtered(
            paths["trades"], ["timestamp", "ticker", "side", "price", "amount"], start, end
        )
        trades = _prepare_frame(trades, "trades", symbol)
    else:
        trades = pd.DataFrame(columns=["timestamp", "ticker", "side", "price", "amount"])

    bbo = _read_parquet_filtered(
        paths["bbo"],
        ["timestamp", "ticker", "bid_price", "bid_amount", "ask_price", "ask_amount"],
        start - lookback,
        end + future,
    )
    liq_binance = _read_parquet_filtered(
        paths["liq_binance"], ["timestamp", "ticker", "side", "price", "amount"],
        start - lookback,
        end,
    )
    # Required invariant: Bybit filtering is raw timestamp, then shifted.
    liq_bybit = _read_parquet_filtered(
        paths["liq_bybit"], ["timestamp", "ticker", "side", "price", "amount"],
        start - lookback,
        end,
    )

    bbo = _prepare_frame(bbo, "bbo", symbol)
    liq_binance = _prepare_frame(liq_binance, "liq_binance", symbol)
    liq_bybit = _prepare_frame(liq_bybit, "liq_bybit", symbol)
    liq_bybit["timestamp"] = liq_bybit["timestamp"].astype("int64", copy=False) + BYBIT_LAG_US

    return trades, bbo, liq_binance, liq_bybit


def iter_data_day_chunks(
    data_dir: str,
    symbol: Symbol,
    split: str,
    trade_chunk_rows: int = 8_000_000,
    max_chunks_per_day: int | None = None,
) -> Iterator[tuple[pd.Timestamp, int, int, Frame, Frame, Frame, Frame]]:
    """
    Yield: day, chunk_index, total_estimate, trades_chunk, bbo_day, liq_bn_day, liq_by_day.
    All days are processed. max_chunks_per_day is only a debug limiter.
    """
    if split not in SPLIT_RANGES:
        raise ValueError(f"unknown split: {split}")

    paths = {k: _manual_parquet_path(data_dir, symbol, k) for k in ("trades", "bbo", "liq_binance", "liq_bybit")}
    _, split_end = SPLIT_RANGES[split]

    for day in _split_days(split):
        start = day
        end = min(day + pd.Timedelta(days=1), split_end)

        _, bbo, liq_bn, liq_by = _load_day_frames(data_dir, symbol, start, end, include_trades=False)

        chunk_i = 0
        for raw_chunk in _iter_parquet_filtered_batches(
            paths["trades"],
            ["timestamp", "ticker", "side", "price", "amount"],
            start,
            end,
            trade_chunk_rows,
        ):
            chunk_i += 1
            if max_chunks_per_day is not None and chunk_i > max_chunks_per_day:
                break
            trades = _prepare_frame(raw_chunk, "trades", symbol)
            yield day, chunk_i, -1, trades, bbo, liq_bn, liq_by


# ===========================================================================
# Markout / PnL
# ===========================================================================

def add_mid(bbo: Frame) -> Frame:
    out = bbo.copy(deep=False)
    out["mid"] = (out["bid_price"].astype(float) + out["ask_price"].astype(float)) / 2.0
    denom = out["bid_amount"].astype(float) + out["ask_amount"].astype(float)
    out["microprice"] = np.where(
        denom > 0,
        (out["bid_price"] * out["ask_amount"] + out["ask_price"] * out["bid_amount"]) / denom,
        out["mid"],
    )
    return out


def compute_markout(trades: Frame, bbo: Frame, taus: tuple[int, ...] = TAUS) -> Frame:
    out = trades.copy(deep=False).reset_index(drop=True)
    b = add_mid(bbo) if "mid" not in bbo.columns else bbo.copy(deep=False)
    b = b[["timestamp", "mid"]].sort_values("timestamp").dropna(subset=["timestamp"])
    max_bbo_ts = int(b["timestamp"].max()) if len(b) else -1

    for tau in taus:
        lookup_ts = out["timestamp"].to_numpy("int64") + int(tau) * US_PER_SECOND
        left = pd.DataFrame({"lookup_ts": lookup_ts, "_ord": np.arange(len(out))}).sort_values("lookup_ts")
        right = b.rename(columns={"timestamp": "lookup_ts"}).sort_values("lookup_ts")
        joined = pd.merge_asof(left, right, on="lookup_ts", direction="backward")
        joined = joined.sort_values("_ord")

        edge = lookup_ts > max_bbo_ts
        mid = joined["mid"].to_numpy("float64").copy()
        mid[edge] = np.nan

        out[f"mid_{tau}"] = mid
        out[f"edge_{tau}"] = edge | ~np.isfinite(mid)

    return out


def compute_pnl(trades_with_markout: Frame, taus: tuple[int, ...] = TAUS) -> Frame:
    out = trades_with_markout.copy(deep=False)
    side = _std_side(out["side"])
    out["s"] = np.where(side.eq("buy"), 1.0, -1.0)

    price = out["price"].astype(float).to_numpy("float64")
    amount = out["amount"].astype(float).to_numpy("float64")
    out["notional"] = price * amount
    out["w"] = np.minimum(np.nan_to_num(out["notional"].to_numpy("float64"), nan=0.0), NOTIONAL_CLIP)

    s = out["s"].to_numpy("float64")
    for tau in taus:
        mid = out[f"mid_{tau}"].to_numpy("float64")
        pnl = -s * (mid - price) / price * 10_000.0 + MAKER_REBATE_BPS
        if f"edge_{tau}" in out.columns:
            pnl[out[f"edge_{tau}"].to_numpy(bool)] = np.nan
        out[f"pnl_{tau}"] = pnl

    return out


# ===========================================================================
# Features
# ===========================================================================

def _last_asof(left_ts: np.ndarray, right: Frame, cols: list[str]) -> Frame:
    left = pd.DataFrame({"timestamp": left_ts.astype("int64"), "_ord": np.arange(len(left_ts))}).sort_values("timestamp")
    r = right[["timestamp"] + cols].sort_values("timestamp")
    out = pd.merge_asof(left, r, on="timestamp", direction="backward", allow_exact_matches=False)
    out = out.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    return out.drop(columns=["timestamp"])


def _safe_div(a, b):
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    return np.divide(a, b, out=np.zeros_like(a, dtype="float64"), where=b != 0)


def _ewma_event_state_at(query_ts: np.ndarray, events: Frame, half_life_s: float) -> np.ndarray:
    if len(query_ts) == 0:
        return np.array([], dtype="float64")
    if events.empty:
        return np.zeros(len(query_ts), dtype="float64")

    ev = events[["timestamp", "notional"]].sort_values("timestamp")
    ts = ev["timestamp"].to_numpy("int64")
    vals = ev["notional"].fillna(0).to_numpy("float64")

    tau_us = half_life_s * US_PER_SECOND / np.log(2.0)
    states = np.empty(len(ev), dtype="float64")
    state = 0.0
    last = ts[0]

    for i, (t, v) in enumerate(zip(ts, vals)):
        if i > 0:
            state *= np.exp(-(t - last) / tau_us)
        state += v
        states[i] = state
        last = t

    idx = np.searchsorted(ts, query_ts, side="left") - 1
    out = np.zeros(len(query_ts), dtype="float64")
    ok = idx >= 0
    out[ok] = states[idx[ok]] * np.exp(-(query_ts[ok] - ts[idx[ok]]) / tau_us)
    return out


def _rolling_sum_count(query_ts: np.ndarray, events: Frame, window_s: float, value_col: str = "notional") -> tuple[np.ndarray, np.ndarray]:
    if events.empty:
        return np.zeros(len(query_ts)), np.zeros(len(query_ts), dtype="int64")
    ev = events.sort_values("timestamp")
    ts = ev["timestamp"].to_numpy("int64")
    val = ev[value_col].fillna(0).to_numpy("float64") if value_col in ev.columns else np.ones(len(ev))
    pref = np.r_[0.0, np.cumsum(val)]
    right = np.searchsorted(ts, query_ts, side="left")
    left = np.searchsorted(ts, query_ts - int(window_s * US_PER_SECOND), side="left")
    return pref[right] - pref[left], right - left


def _clean_feature_frame(features: Frame) -> Frame:
    x = features.copy(deep=False)
    for c in x.columns:
        if not np.issubdtype(x[c].dtype, np.number):
            x[c] = pd.to_numeric(x[c], errors="coerce")
        arr = x[c].to_numpy(dtype="float64", copy=False)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype("float32", copy=False)
        x[c] = arr
    return x.astype("float32", copy=False)


def make_features(
    trades: Frame,
    bbo: Frame,
    liq_binance: Frame,
    liq_bybit: Frame,
    config: FeatureConfig = FeatureConfig(),
) -> Frame:
    tr = _prepare_frame(trades, "trades")
    bb = add_mid(_prepare_frame(bbo, "bbo")) if "mid" not in bbo.columns else _prepare_frame(bbo, "bbo")
    lb = _prepare_frame(liq_binance, "liq_binance")
    ly = _prepare_frame(liq_bybit, "liq_bybit")

    qts = tr["timestamp"].to_numpy("int64")
    n = len(tr)
    feat = pd.DataFrame(index=np.arange(n))

    side = _std_side(tr["side"])
    s = np.where(side.eq("buy"), 1.0, -1.0)

    trade_notional = (tr["price"].astype(float) * tr["amount"].astype(float)).fillna(0).to_numpy("float64")
    trade_w = np.minimum(trade_notional, NOTIONAL_CLIP)

    for df in (lb, ly):
        df["notional"] = (df["price"].astype(float) * df["amount"].astype(float)).fillna(0.0)

    for venue, liq in (("binance", lb), ("bybit", ly)):
        liq_side = _std_side(liq["side"]) if len(liq) else pd.Series([], dtype=str)
        for side_name in ("buy", "sell"):
            ev = liq[liq_side.eq(side_name)] if len(liq) else liq
            for hl in config.liq_halflives_s:
                suffix = f"{int(hl) if float(hl).is_integer() else hl}s"
                feat[f"liq_{venue}_{side_name}_ewm_{suffix}"] = _ewma_event_state_at(qts, ev, float(hl))

        for win in config.flow_windows_s:
            sums, cnt = _rolling_sum_count(qts, liq, float(win), "notional")
            feat[f"liq_{venue}_notional_{int(win)}s"] = sums
            feat[f"liq_{venue}_count_{int(win)}s"] = cnt

        if len(liq):
            ev_ts = liq["timestamp"].sort_values().to_numpy("int64")
            idx_last = np.searchsorted(ev_ts, qts, side="left") - 1
            sec = np.full(n, 1e9, dtype="float64")
            ok = idx_last >= 0
            sec[ok] = (qts[ok] - ev_ts[idx_last[ok]]) / US_PER_SECOND
            feat[f"liq_{venue}_sec_since_last"] = sec
        else:
            feat[f"liq_{venue}_sec_since_last"] = 1e9

    for hl in config.liq_halflives_s:
        suffix = f"{int(hl) if float(hl).is_integer() else hl}s"
        same = np.zeros(n)
        opp = np.zeros(n)
        for venue in ("binance", "bybit"):
            buy = feat.get(f"liq_{venue}_buy_ewm_{suffix}", pd.Series(0, index=feat.index)).to_numpy("float64")
            sell = feat.get(f"liq_{venue}_sell_ewm_{suffix}", pd.Series(0, index=feat.index)).to_numpy("float64")
            same += np.where(s > 0, buy, sell)
            opp += np.where(s > 0, sell, buy)
        feat[f"same_side_liq_ewm_{suffix}"] = same
        feat[f"opp_side_liq_ewm_{suffix}"] = opp
        feat[f"liq_pressure_imb_{suffix}"] = _safe_div(same - opp, same + opp)

    book_cols = ["bid_price", "bid_amount", "ask_price", "ask_amount", "mid", "microprice"]
    book = _last_asof(qts, bb, book_cols)
    for c in book_cols:
        feat[c] = book[c].to_numpy("float64")

    feat["spread_bps"] = _safe_div(feat["ask_price"] - feat["bid_price"], feat["mid"]) * 10_000.0
    feat["book_imbalance"] = _safe_div(feat["bid_amount"] - feat["ask_amount"], feat["bid_amount"] + feat["ask_amount"])
    feat["microprice_dev_bps"] = _safe_div(feat["microprice"] - feat["mid"], feat["mid"]) * 10_000.0
    feat["top_depth"] = feat["bid_amount"].fillna(0) + feat["ask_amount"].fillna(0)

    for win in config.book_windows_s:
        past_ts = qts - int(win * US_PER_SECOND)
        past = _last_asof(past_ts, bb, ["bid_amount", "ask_amount", "mid"])
        feat[f"bid_amount_delta_{int(win)}s"] = feat["bid_amount"].to_numpy("float64") - past["bid_amount"].to_numpy("float64")
        feat[f"ask_amount_delta_{int(win)}s"] = feat["ask_amount"].to_numpy("float64") - past["ask_amount"].to_numpy("float64")
        feat[f"mid_ret_{int(win)}s_bps"] = _safe_div(
            feat["mid"].to_numpy("float64") - past["mid"].to_numpy("float64"),
            past["mid"].to_numpy("float64"),
        ) * 10_000.0

    hist = tr[["timestamp"]].copy()
    hist["signed_w"] = s * trade_w
    hist["abs_w"] = trade_w

    for win in config.flow_windows_s:
        signed, _ = _rolling_sum_count(qts, hist, float(win), "signed_w")
        total, cnt = _rolling_sum_count(qts, hist, float(win), "abs_w")
        feat[f"signed_flow_{int(win)}s"] = signed
        feat[f"taker_imbalance_{int(win)}s"] = _safe_div(signed, total)
        feat[f"trade_count_{int(win)}s"] = cnt

    feat["hour_utc"] = ((qts // (3600 * US_PER_SECOND)) % 24).astype(float)

    return _clean_feature_frame(feat)


# ===========================================================================
# Model / strategy
# ===========================================================================

def strategy_raw_score(features: Frame, trades: Frame) -> np.ndarray:
    n = len(features)
    score = np.zeros(n, dtype="float64")
    for c in ("same_side_liq_ewm_5s", "same_side_liq_ewm_30s", "liq_bybit_notional_30s"):
        if c in features.columns:
            score -= np.log1p(np.maximum(features[c].to_numpy("float64"), 0.0))
    if "spread_bps" in features.columns:
        score -= 0.05 * np.nan_to_num(features["spread_bps"].to_numpy("float64"), nan=0.0)
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


def _target_from_pnl(pnl: pd.Series, target_type: str) -> pd.Series:
    y = pnl.astype("float64")
    tt = target_type.lower()
    if tt in ("pnl", "raw", "regression"):
        return y
    if tt in ("clipped", "clip"):
        return y.clip(-5.0, 5.0)
    if tt in ("downside", "downside_only"):
        return pd.Series(np.minimum(y, 0.0), index=y.index)
    if tt in ("tanh", "squashed"):
        return pd.Series(np.tanh(y / 5.0), index=y.index)
    if tt in ("classification", "classifier", "toxic_cls"):
        return (y < 0).astype("int8")
    raise ValueError(f"unknown target_type={target_type!r}")


def _lgb_native_params(model_params: dict[str, Any] | None, target_type: str, random_seed: int) -> tuple[dict[str, Any], int, bool]:
    params = dict(model_params or {})
    num_boost_round = int(params.pop("num_boost_round_per_chunk", params.pop("num_boost_round_per_day", params.pop("num_boost_round", params.pop("n_estimators", 20)))))
    is_cls = target_type.lower() in ("classification", "classifier", "toxic_cls")

    native = {
        "learning_rate": params.pop("learning_rate", 0.05),
        "num_leaves": params.pop("num_leaves", 31),
        "feature_fraction": params.pop("feature_fraction", params.pop("colsample_bytree", 0.8)),
        "bagging_fraction": params.pop("bagging_fraction", params.pop("subsample", 0.8)),
        "bagging_freq": params.pop("bagging_freq", 1),
        "min_data_in_leaf": params.pop("min_data_in_leaf", 100),
        "verbosity": params.pop("verbosity", -1),
        "seed": params.pop("seed", random_seed),
        "num_threads": params.pop("num_threads", params.pop("n_jobs", -1)),
    }
    if is_cls:
        native.update({"objective": "binary", "metric": "binary_logloss"})
    else:
        native.update({"objective": params.pop("objective", "huber"), "metric": params.pop("metric", "l2")})
    native.update(params)
    return native, num_boost_round, is_cls


def _train_lgb_batch(booster: Any, X: Frame, y: pd.Series, w: pd.Series, params: dict[str, Any], num_boost_round: int) -> Any:
    import lightgbm as lgb

    valid = y.notna() & w.notna()
    if int(valid.sum()) < 100:
        return booster

    Xc = _clean_feature_frame(X.loc[valid])
    dtrain = lgb.Dataset(
        Xc,
        label=y.loc[valid].to_numpy(),
        weight=w.loc[valid].astype("float64").to_numpy(),
        free_raw_data=True,
    )
    return lgb.train(
        params,
        dtrain,
        num_boost_round=int(num_boost_round),
        init_model=booster,
        keep_training_booster=True,
    )


def train_model(features: Frame, pnl: pd.Series, sample_weight: pd.Series, tau: int, symbol: Symbol, model_params: dict[str, Any] | None = None, target_type: str = "pnl") -> Any:
    # Compatibility wrapper: one-batch training.
    params, nround, is_cls = _lgb_native_params(model_params, target_type, 42)
    y = _target_from_pnl(pnl, target_type)
    booster = _train_lgb_batch(None, features, y, sample_weight, params, nround)
    return {
        "kind": "classifier" if is_cls else "regressor",
        "model": booster,
        "target_type": target_type,
        "features": list(features.columns),
    }


def predict_raw_score(model: Any, features: Frame) -> np.ndarray:
    if model is None:
        return np.zeros(len(features), dtype="float64")
    if isinstance(model, dict) and "model" in model:
        cols = model.get("features")
        X = features.reindex(columns=cols, fill_value=0.0) if cols is not None else features
        X = _clean_feature_frame(X)
        pred = np.asarray(model["model"].predict(X), dtype="float64")
        if model.get("kind") == "classifier":
            return -pred
        return pred
    X = _clean_feature_frame(features)
    return np.asarray(model.predict(X), dtype="float64")


def fit_threshold(raw_score: np.ndarray, w: np.ndarray, num_days: float, target_turnover_per_day: float = TURNOVER_FLOOR_PER_DAY) -> float:
    score = np.asarray(raw_score, dtype="float64")
    weights = np.asarray(w, dtype="float64")
    ok = np.isfinite(score) & np.isfinite(weights) & (weights > 0)

    if not np.any(ok):
        return -np.inf

    total = weights[ok].sum()
    need = target_turnover_per_day * max(num_days, 1e-12)

    if total < need:
        warnings.warn("Total turnover is below target; keeping all trades.", RuntimeWarning)
        return -np.inf

    idx = np.argsort(-score[ok], kind="mergesort")
    scores_sorted = score[ok][idx]
    w_sorted = weights[ok][idx]
    k = int(np.searchsorted(np.cumsum(w_sorted), need, side="left"))
    return float(scores_sorted[min(k, len(scores_sorted) - 1)])


def apply_filter(raw_score: np.ndarray, threshold: float, edge_mask: np.ndarray | None = None) -> np.ndarray:
    score = np.asarray(raw_score, dtype="float64")
    f = (score < threshold).astype(np.int8)
    if edge_mask is not None:
        f[np.asarray(edge_mask, dtype=bool)] = 0
    return f


# ===========================================================================
# Scoring
# ===========================================================================

def score_one(pnl: np.ndarray, w: np.ndarray, f: np.ndarray, num_days: float, tau: int) -> ScoreReport:
    pnl = np.asarray(pnl, dtype="float64")
    w = np.asarray(w, dtype="float64")
    f = np.asarray(f, dtype="int8")

    valid = np.isfinite(pnl) & np.isfinite(w) & (w > 0)
    kept = f == 0
    filt = f == 1

    def wavg(mask: np.ndarray) -> float:
        ww = w[mask].sum()
        if ww <= 0:
            return np.nan
        return float(np.sum(w[mask] * pnl[mask]) / ww)

    pnl_all = wavg(valid)
    pnl_kept = wavg(valid & kept)
    pnl_filtered = wavg(valid & filt)

    nd = max(num_days, 1e-12)
    kept_turn = float(w[kept & np.isfinite(w)].sum() / nd)
    filt_turn = float(w[filt & np.isfinite(w)].sum() / nd)

    return ScoreReport(
        tau=int(tau),
        score=float(pnl_kept - pnl_all) if np.isfinite(pnl_kept) and np.isfinite(pnl_all) else np.nan,
        pnl_all=pnl_all,
        pnl_kept=pnl_kept,
        pnl_filtered=pnl_filtered,
        kept_turnover_per_day=kept_turn,
        filtered_turnover_per_day=filt_turn,
        constraint_ok=kept_turn >= TURNOVER_FLOOR_PER_DAY,
        n_trades=int(len(pnl)),
        n_valid=int(valid.sum()),
        n_kept=int((valid & kept).sum()),
        n_filtered=int((valid & filt).sum()),
        n_edge=int((~valid).sum()),
    )


def score_all(trades_with_pnl: Frame, f_by_tau: dict[int, np.ndarray], num_days: float) -> dict[int, ScoreReport]:
    w = trades_with_pnl["w"].to_numpy("float64")
    return {
        int(tau): score_one(trades_with_pnl[f"pnl_{tau}"].to_numpy("float64"), w, f, num_days, int(tau))
        for tau, f in f_by_tau.items()
    }


def _empty_acc() -> dict[str, float | int]:
    return {
        "all_num": 0.0, "all_den": 0.0,
        "kept_num": 0.0, "kept_den": 0.0,
        "filtered_num": 0.0, "filtered_den": 0.0,
        "kept_turnover": 0.0, "filtered_turnover": 0.0,
        "n_trades": 0, "n_valid": 0, "n_kept": 0, "n_filtered": 0, "n_edge": 0,
        "days": 0.0,
    }


def _update_acc(acc: dict[str, float | int], pnl: np.ndarray, w: np.ndarray, f: np.ndarray, num_days: float) -> None:
    valid = np.isfinite(pnl) & np.isfinite(w) & (w > 0)
    keep = f == 0
    filt = f == 1
    kv = valid & keep
    fv = valid & filt

    acc["n_trades"] = int(acc["n_trades"]) + len(pnl)
    acc["n_valid"] = int(acc["n_valid"]) + int(valid.sum())
    acc["n_edge"] = int(acc["n_edge"]) + int((~valid).sum())
    acc["n_kept"] = int(acc["n_kept"]) + int(kv.sum())
    acc["n_filtered"] = int(acc["n_filtered"]) + int(fv.sum())

    acc["all_num"] = float(acc["all_num"]) + float(np.nansum(w[valid] * pnl[valid]))
    acc["all_den"] = float(acc["all_den"]) + float(np.nansum(w[valid]))
    acc["kept_num"] = float(acc["kept_num"]) + float(np.nansum(w[kv] * pnl[kv]))
    acc["kept_den"] = float(acc["kept_den"]) + float(np.nansum(w[kv]))
    acc["filtered_num"] = float(acc["filtered_num"]) + float(np.nansum(w[fv] * pnl[fv]))
    acc["filtered_den"] = float(acc["filtered_den"]) + float(np.nansum(w[fv]))

    acc["kept_turnover"] = float(acc["kept_turnover"]) + float(np.nansum(w[keep]))
    acc["filtered_turnover"] = float(acc["filtered_turnover"]) + float(np.nansum(w[filt]))
    acc["days"] = float(acc["days"]) + float(num_days)


def _finalize_acc(acc: dict[str, float | int], tau: int, target_turnover_per_day: float) -> ScoreReport:
    all_den = float(acc["all_den"])
    kept_den = float(acc["kept_den"])
    filt_den = float(acc["filtered_den"])

    pnl_all = float(acc["all_num"]) / all_den if all_den > 0 else np.nan
    pnl_kept = float(acc["kept_num"]) / kept_den if kept_den > 0 else np.nan
    pnl_filtered = float(acc["filtered_num"]) / filt_den if filt_den > 0 else np.nan
    score = pnl_kept - pnl_all if np.isfinite(pnl_kept) and np.isfinite(pnl_all) else np.nan

    days = max(float(acc["days"]), 1e-12)
    kept_turn = float(acc["kept_turnover"]) / days
    filt_turn = float(acc["filtered_turnover"]) / days

    return ScoreReport(
        tau=int(tau),
        score=float(score),
        pnl_all=float(pnl_all),
        pnl_kept=float(pnl_kept),
        pnl_filtered=float(pnl_filtered),
        kept_turnover_per_day=float(kept_turn),
        filtered_turnover_per_day=float(filt_turn),
        constraint_ok=kept_turn >= float(target_turnover_per_day),
        n_trades=int(acc["n_trades"]),
        n_valid=int(acc["n_valid"]),
        n_kept=int(acc["n_kept"]),
        n_filtered=int(acc["n_filtered"]),
        n_edge=int(acc["n_edge"]),
    )


# ===========================================================================
# Submission
# ===========================================================================

def make_filter(trades: Frame, bbo: Frame, liq_binance: Frame, liq_bybit: Frame) -> dict[int, np.ndarray]:
    global FITTED
    if FITTED is None:
        FITTED = FittedPipeline(
            feature_config=FeatureConfig(),
            use_ml=False,
            strategy_params=StrategyParams(),
            models={},
        )

    symbol = detect_symbol(_prepare_frame(trades, "trades"))
    tr = _prepare_frame(trades, "trades", symbol)
    bb = _prepare_frame(bbo, "bbo", symbol)
    lb = _prepare_frame(liq_binance, "liq_binance", symbol)
    ly = _prepare_frame(liq_bybit, "liq_bybit", symbol)
    ly["timestamp"] = ly["timestamp"].astype("int64") + BYBIT_LAG_US

    features = make_features(tr, bb, lb, ly, FITTED.feature_config)
    w = np.minimum((tr["price"].astype(float) * tr["amount"].astype(float)).fillna(0).to_numpy("float64"), NOTIONAL_CLIP)
    ndays = compute_num_days(tr)

    out: dict[int, np.ndarray] = {}
    for tau in TAUS:
        key = (symbol, int(tau))
        if FITTED.use_ml and key in FITTED.models and FITTED.models[key] is not None:
            raw = predict_raw_score(FITTED.models[key], features)
        else:
            raw = strategy_raw_score(features, tr)
        thr = fit_threshold(raw, w, ndays, FITTED.target_turnover_per_day)
        out[int(tau)] = apply_filter(raw, thr, edge_mask=None)

    return out


# ===========================================================================
# Orchestration
# ===========================================================================

def run_train(
    data_dir: str,
    use_ml: bool = False,
    feature_config: FeatureConfig | None = None,
    model_params: dict[str, Any] | None = None,
    target_type: str = "pnl",
    target_turnover_per_day: float = TURNOVER_FLOOR_PER_DAY,
    symbols: tuple[Symbol, ...] = SYMBOLS,
    train_split: str = "train",
    random_seed: int = 42,
    train_chunk_rows: int = 8_000_000,
    max_chunks_per_day: int | None = None,
    verbose: bool = True,
) -> FittedPipeline:
    """
    Single clean train function.

    All days are read. Trades are streamed by chunks from parquet.
    max_chunks_per_day is only for debug; None means all chunks of every day.
    """
    global FITTED
    if train_split not in SPLIT_RANGES:
        raise ValueError(f"unknown train_split={train_split}")

    cfg = feature_config or FeatureConfig()
    fitted = FittedPipeline(
        feature_config=cfg,
        use_ml=use_ml,
        strategy_params=None if use_ml else StrategyParams(feature_config=cfg),
        target_turnover_per_day=float(target_turnover_per_day),
        target_type=target_type,
        model_params=dict(model_params or {}),
        train_chunk_rows=train_chunk_rows,
        max_chunks_per_day=max_chunks_per_day,
    )

    if not use_ml:
        if verbose:
            print("[train] heuristic mode: no train data is loaded", flush=True)
        for symbol in symbols:
            for tau in TAUS:
                fitted.models[(symbol, int(tau))] = None
        FITTED = fitted
        return fitted

    try:
        import lightgbm  # noqa: F401
    except Exception as e:
        raise ImportError("Training requires lightgbm. Install with: pip install lightgbm") from e

    lgb_params, num_rounds, is_cls = _lgb_native_params(model_params, target_type, random_seed)

    for symbol in symbols:
        if verbose:
            print(f"\n[train] symbol={symbol} split={train_split} chunk_rows={train_chunk_rows:,} turnover/day={target_turnover_per_day:,.0f}", flush=True)

        boosters: dict[int, Any] = {int(tau): None for tau in TAUS}
        feature_schema: list[str] | None = None

        day_chunk_counter = 0
        for day, chunk_i, _, trades, bbo, liq_bn, liq_by in iter_data_day_chunks(
            data_dir, symbol, train_split, train_chunk_rows, max_chunks_per_day
        ):
            day_chunk_counter += 1
            if verbose:
                print(f"[train] {symbol} {day.strftime('%Y-%m-%d')} chunk={chunk_i} rows={len(trades):,}", flush=True)

            bbo_mid = add_mid(bbo)
            labeled = compute_pnl(compute_markout(trades, bbo_mid, TAUS), TAUS)
            X = make_features(trades, bbo, liq_bn, liq_by, cfg)

            if feature_schema is None:
                feature_schema = list(X.columns)
                fitted.feature_cols[symbol] = feature_schema
            else:
                X = X.reindex(columns=feature_schema, fill_value=0.0)

            w = labeled["w"].astype("float32").reset_index(drop=True)

            for tau in TAUS:
                y_raw = labeled[f"pnl_{tau}"].astype("float32").reset_index(drop=True)
                y = _target_from_pnl(y_raw, target_type)
                boosters[int(tau)] = _train_lgb_batch(
                    boosters[int(tau)],
                    X,
                    y.reset_index(drop=True),
                    w,
                    lgb_params,
                    num_rounds,
                )
                if verbose:
                    print(f"    trained tau={int(tau):3d}s batch_rows={int(y.notna().sum()):,}", flush=True)

            del trades, bbo, bbo_mid, liq_bn, liq_by, labeled, X, w, y_raw, y
            gc.collect()

        if verbose:
            print(f"[train] {symbol} finished chunks={day_chunk_counter}", flush=True)

        for tau in TAUS:
            booster = boosters[int(tau)]
            if booster is None:
                warnings.warn(f"No trained booster for {(symbol, int(tau))}", RuntimeWarning)
                continue
            fitted.models[(symbol, int(tau))] = {
                "kind": "classifier" if is_cls else "regressor",
                "model": booster,
                "target_type": target_type,
                "features": feature_schema,
                "streaming": True,
            }

    FITTED = fitted
    return fitted


def run_eval(
    data_dir: str,
    split: str,
    fitted: FittedPipeline,
    symbols: tuple[Symbol, ...] = SYMBOLS,
    target_turnover_per_day: float | None = None,
    eval_chunk_rows: int = 8_000_000,
    max_chunks_per_day: int | None = None,
    verbose: bool = True,
) -> dict[Symbol, dict[int, ScoreReport]]:
    """
    Single clean eval function.

    Reads all days, streams trades by chunks, calibrates threshold per chunk
    with scaled turnover. Keep eval_chunk_rows fixed across experiments.
    """
    if split not in SPLIT_RANGES:
        raise ValueError(f"unknown split={split}")

    if target_turnover_per_day is not None:
        fitted.target_turnover_per_day = float(target_turnover_per_day)

    result: dict[Symbol, dict[int, ScoreReport]] = {}

    for symbol in symbols:
        if verbose:
            print(f"\n[eval] symbol={symbol} split={split} chunk_rows={eval_chunk_rows:,} turnover/day={fitted.target_turnover_per_day:,.0f}", flush=True)

        accs = {int(tau): _empty_acc() for tau in TAUS}

        for day, chunk_i, _, trades, bbo, liq_bn, liq_by in iter_data_day_chunks(
            data_dir, symbol, split, eval_chunk_rows, max_chunks_per_day
        ):
            # num_days for a chunk is proportional to row fraction within day unknown here.
            # For stability and comparability, use actual time span of chunk but at least one tiny day.
            ndays = compute_num_days(trades)

            if verbose:
                print(f"[eval] {symbol} {day.strftime('%Y-%m-%d')} chunk={chunk_i} rows={len(trades):,}", flush=True)

            bbo_mid = add_mid(bbo)
            labeled = compute_pnl(compute_markout(trades, bbo_mid, TAUS), TAUS)
            features = make_features(trades, bbo, liq_bn, liq_by, fitted.feature_config)
            if symbol in fitted.feature_cols:
                features = features.reindex(columns=fitted.feature_cols[symbol], fill_value=0.0)

            w = labeled["w"].to_numpy("float64")

            for tau in TAUS:
                key = (symbol, int(tau))
                if fitted.use_ml and key in fitted.models and fitted.models[key] is not None:
                    raw = predict_raw_score(fitted.models[key], features)
                else:
                    raw = strategy_raw_score(features, trades)

                thr = fit_threshold(raw, w, ndays, fitted.target_turnover_per_day)
                edge = labeled[f"edge_{tau}"].to_numpy(bool)
                f = apply_filter(raw, thr, edge)

                pnl_arr = labeled[f"pnl_{tau}"].to_numpy("float64")
                _update_acc(accs[int(tau)], pnl_arr, w, f, ndays)

                if verbose:
                    rep = score_one(pnl_arr, w, f, ndays, int(tau))
                    print(
                        f"    tau={int(tau):3d}s | score={rep.score:+.4f} | "
                        f"pnl_kept={rep.pnl_kept:+.4f} | pnl_filtered={rep.pnl_filtered:+.4f} | "
                        f"kept/day={rep.kept_turnover_per_day:,.0f}",
                        flush=True,
                    )

            del trades, bbo, bbo_mid, liq_bn, liq_by, labeled, features, w, raw, f
            gc.collect()

        result[symbol] = {
            int(tau): _finalize_acc(accs[int(tau)], int(tau), fitted.target_turnover_per_day)
            for tau in TAUS
        }

        if verbose:
            print(f"\n[eval] {symbol} aggregated result:", flush=True)
            for tau, r in result[symbol].items():
                print(
                    f"  tau={tau:3d}s | score={r.score:+.4f} | pnl_all={r.pnl_all:+.4f} | "
                    f"pnl_kept={r.pnl_kept:+.4f} | pnl_filtered={r.pnl_filtered:+.4f} | "
                    f"kept/day={r.kept_turnover_per_day:,.0f} | constraint={r.constraint_ok}",
                    flush=True,
                )

    return result


def reports_to_frame(reports: dict[Symbol, dict[int, ScoreReport]], experiment: str = "") -> Frame:
    rows: list[dict[str, Any]] = []
    for symbol, by_tau in reports.items():
        for tau, r in by_tau.items():
            rows.append({
                "experiment": experiment,
                "symbol": symbol,
                "tau": tau,
                "score": r.score,
                "pnl_all": r.pnl_all,
                "pnl_kept": r.pnl_kept,
                "pnl_filtered": r.pnl_filtered,
                "kept_turnover/day": r.kept_turnover_per_day,
                "filtered_turnover/day": r.filtered_turnover_per_day,
                "constraint": r.constraint_ok,
                "n_trades": r.n_trades,
                "n_valid": r.n_valid,
                "n_kept": r.n_kept,
                "n_filtered": r.n_filtered,
                "n_edge": r.n_edge,
            })
    return pd.DataFrame(rows)


def run_experiment(
    data_dir: str,
    name: str = "experiment",
    use_ml: bool = False,
    symbols: tuple[Symbol, ...] = ("btcusdt",),
    feature_config: FeatureConfig | None = None,
    model_params: dict[str, Any] | None = None,
    target_type: str = "pnl",
    target_turnover_per_day: float = TURNOVER_FLOOR_PER_DAY,
    train_split: str = "train",
    eval_split: str = "validation",
    random_seed: int = 42,
    train_chunk_rows: int = 8_000_000,
    eval_chunk_rows: int = 8_000_000,
    max_chunks_per_day: int | None = None,
    verbose: bool = True,
) -> tuple[FittedPipeline, dict[Symbol, dict[int, ScoreReport]], Frame]:
    if verbose:
        print(f"\n========== RUN EXPERIMENT: {name} ==========", flush=True)

    fitted = run_train(
        data_dir=data_dir,
        use_ml=use_ml,
        feature_config=feature_config,
        model_params=model_params,
        target_type=target_type,
        target_turnover_per_day=target_turnover_per_day,
        symbols=symbols,
        train_split=train_split,
        random_seed=random_seed,
        train_chunk_rows=train_chunk_rows,
        max_chunks_per_day=max_chunks_per_day,
        verbose=verbose,
    )

    reports = run_eval(
        data_dir=data_dir,
        split=eval_split,
        fitted=fitted,
        symbols=symbols,
        target_turnover_per_day=target_turnover_per_day,
        eval_chunk_rows=eval_chunk_rows,
        max_chunks_per_day=max_chunks_per_day,
        verbose=verbose,
    )

    df = reports_to_frame(reports, experiment=name)
    if verbose:
        print(f"\n========== RESULT: {name} ==========", flush=True)
        print(df)

    return fitted, reports, df


if __name__ == "__main__":
    pass
