import io
import math
import time
import calendar
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI(title="波幅機率表 Pro — 恒指量化引擎 v4")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}
CUSTOM_DATASETS: Dict[str, pd.DataFrame] = {}
CACHE_TTL_SEC = 1800
BASE_DIR = Path(__file__).resolve().parent


def clean_float(val, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def compact_price(val: float) -> float:
    f = float(val)
    return round(f, 2) if abs(f) >= 100 else round(f, 4)


def safe_date(y: int, m: int, d: int) -> date:
    last_day = calendar.monthrange(y, m)[1]
    return date(y, m, min(d, last_day))


def load_market_data(symbol: str, force_refresh: bool = False) -> Tuple[pd.DataFrame, str]:
    """讀取行情：優先支援已匯入的自訂期指 CSV，否則從 Yahoo Finance 拉取並快取"""
    if symbol in CUSTOM_DATASETS:
        return CUSTOM_DATASETS[symbol].copy(), "自訂 CSV（含夜盤／自訂數據）"

    now = time.time()
    if not force_refresh and symbol in DATA_CACHE:
        ts, cached_df = DATA_CACHE[symbol]
        if now - ts < CACHE_TTL_SEC:
            return cached_df.copy(), "Yahoo Finance（快取）"

    df = None
    last_err = None
    for attempt in range(3):
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="max", auto_adjust=False)
            if df is not None and not df.empty:
                break
        except Exception as e:
            last_err = e
        time.sleep(2 * (attempt + 1))

    if df is None or df.empty:
        if last_err:
            raise HTTPException(status_code=502, detail=f"無法連線至 Yahoo Finance：{last_err}")
        raise HTTPException(status_code=404, detail=f"查無標的 {symbol} 的歷史日線數據，請核對代號。")

    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    df = df[["Open", "High", "Low", "Close"]].copy()
    df.index = pd.to_datetime(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna()
    df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]

    if len(df) < 120:
        raise HTTPException(status_code=400, detail=f"標的 {symbol} 有效交易日不足 120 天，無法進行統計。")

    DATA_CACHE[symbol] = (now, df)
    return df.copy(), "Yahoo Finance（即時拉取）"


def compute_annualized_hv(closes: np.ndarray, window: int = 20) -> Tuple[Optional[float], Dict[int, float]]:
    if len(closes) < window + 2:
        return None, {}
    log_ret = np.diff(np.log(closes))
    hv20 = float(np.std(log_ret[-window:], ddof=1) * math.sqrt(252) * 100.0)
    return clean_float(hv20, 2), {}


def compute_yearly_hv(df: pd.DataFrame) -> Dict[int, float]:
    out: Dict[int, float] = {}
    log_ret = np.log(df["Close"] / df["Close"].shift(1)).dropna()
    for yr, grp in log_ret.groupby(log_ret.index.year):
        if len(grp) >= 40:
            out[int(yr)] = float(grp.std(ddof=1) * math.sqrt(252) * 100.0)
    return out


def fast_nanquantile_axis0(arr_2d: np.ndarray, q: float, min_valid: int = 3) -> np.ndarray:
    n_rows, n_cols = arr_2d.shape
    valid_mask = ~np.isnan(arr_2d)
    counts = valid_mask.sum(axis=0)
    filled = np.where(valid_mask, arr_2d, np.inf)
    sorted_arr = np.sort(filled, axis=0)

    res = np.full(n_cols, np.nan, dtype=np.float64)
    ok = counts >= min_valid
    if not np.any(ok):
        return res

    cols = np.where(ok)[0]
    cnt = counts[ok]
    pos = q * (cnt - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    frac = pos - lo
    res[cols] = sorted_arr[lo, cols] * (1.0 - frac) + sorted_arr[hi, cols] * frac
    return res


def build_year_tensors(
    dates_d: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    start_m: int,
    start_d: int,
    num_days: int,
    years: List[int],
    mode: str,
):
    """
    live 與 original 模式均統一於起點休市日向後順延至下一個開市日（對齊原圖 12/06 -> 12/07 行為），
    差異僅在於錨點價格：
    - live：開盤價 Open（無未來函數）
    - original：日內極值（升/最大波幅取 Low，跌波幅取 High）
    """
    n_years = len(years)
    tri_i, tri_j = np.triu_indices(num_days, k=1)
    n_pairs = len(tri_i)

    ret_up = np.full((n_years, n_pairs), np.nan, dtype=np.float64)
    ret_down = np.full((n_years, n_pairs), np.nan, dtype=np.float64)
    ret_max = np.full((n_years, n_pairs), np.nan, dtype=np.float64)
    year_meta: List[Dict] = []

    n_total = len(dates_d)

    for y_idx, y in enumerate(years):
        base = safe_date(y, start_m, start_d)
        cal_arr = np.array([np.datetime64(base + timedelta(days=k), "D") for k in range(num_days)])

        idx_start = np.searchsorted(dates_d, cal_arr, side="left")
        idx_end = np.searchsorted(dates_d, cal_arr, side="right") - 1
        valid_start = (idx_start < n_total) & ((dates_d[np.minimum(idx_start, n_total - 1)] - cal_arr).astype(int) <= 10)
        valid_end = (idx_end >= 0) & ((cal_arr - dates_d[np.maximum(idx_end, 0)]).astype(int) <= 10)

        year_meta.append({
            "year": y,
            "base": base,
            "idx_start": idx_start,
            "idx_end": idx_end,
            "valid_start": valid_start,
            "valid_end": valid_end,
        })

        vs = idx_start[valid_start]
        ve = idx_end[valid_end]
        if len(vs) == 0 or len(ve) == 0:
            continue

        s_min = int(vs.min())
        e_max = int(ve.max())
        if e_max < s_min:
            continue

        h_sub = highs[s_min : e_max + 1]
        l_sub = lows[s_min : e_max + 1]
        m = len(h_sub)

        rmax = np.full((m, m), np.nan, dtype=np.float64)
        rmin = np.full((m, m), np.nan, dtype=np.float64)
        for a in range(m):
            rmax[a, a:] = np.maximum.accumulate(h_sub[a:])
            rmin[a, a:] = np.minimum.accumulate(l_sub[a:])

        a_idx = idx_start[tri_i] - s_min
        b_idx = idx_end[tri_j] - s_min
        ok = valid_start[tri_i] & valid_end[tri_j] & (a_idx >= 0) & (b_idx >= a_idx) & (b_idx < m)
        if not np.any(ok):
            continue

        a_ok = a_idx[ok]
        b_ok = b_idx[ok]
        max_h = rmax[a_ok, b_ok]
        min_l = rmin[a_ok, b_ok]
        abs_start = idx_start[tri_i[ok]]

        if mode == "live":
            anc_up = opens[abs_start]
            anc_down = opens[abs_start]
            anc_max = opens[abs_start]
        else:
            anc_up = lows[abs_start]
            anc_down = highs[abs_start]
            anc_max = lows[abs_start]

        ret_up[y_idx, ok] = (max_h - anc_up) / anc_up
        ret_down[y_idx, ok] = (anc_down - min_l) / anc_down
        ret_max[y_idx, ok] = np.maximum(max_h - anc_max, anc_max - min_l) / anc_max

    return ret_up, ret_down, ret_max, tri_i, tri_j, np.array(years), year_meta


def run_walk_forward_oos(ret_mat, years, tri_i, tri_j, start_m, start_d, q, oos_count=5):
    n_years = len(years)
    if n_years < 8:
        return {
            "available": False,
            "reason": f"完整歷史樣本僅 {n_years} 年（需至少 8 年方可進行 5 年樣本外盲測）",
            "hits": 0,
            "total": 0,
            "hit_rate_pct": None,
            "records": [],
        }

    test_n = min(oos_count, n_years - 5)
    records = []
    hits = 0

    for t in range(n_years - test_n, n_years):
        train_slice = ret_mat[:t, :]
        q_vals = fast_nanquantile_axis0(train_slice, q, min_valid=max(3, min(5, t)))
        if np.all(np.isnan(q_vals)):
            continue
        best_col = int(np.nanargmax(q_vals))
        train_th = float(q_vals[best_col])
        actual_val = float(ret_mat[t, best_col])
        if math.isnan(actual_val):
            continue

        is_hit = actual_val >= train_th
        if is_hit:
            hits += 1

        yr = int(years[t])
        base = safe_date(yr, start_m, start_d)
        d1 = base + timedelta(days=int(tri_i[best_col]))
        d2 = base + timedelta(days=int(tri_j[best_col]))

        records.append({
            "year": yr,
            "picked_range": f"{d1.month}月{d1.day}日 — {d2.month}月{d2.day}日",
            "train_threshold_pct": clean_float(train_th * 100.0, 2),
            "actual_pct": clean_float(actual_val * 100.0, 2),
            "hit": is_hit,
        })

    total = len(records)
    hit_rate = clean_float((hits / total) * 100.0, 1) if total > 0 else None
    return {
        "available": total > 0,
        "hits": hits,
        "total": total,
        "hit_rate_pct": hit_rate,
        "records": records,
    }


def evaluate_live_window(df, dates_d, start_dt, i_off, j_off, kind, mode, threshold, iv_scale, iv_enabled):
    cal_start = start_dt + timedelta(days=i_off)
    cal_end = start_dt + timedelta(days=j_off)
    latest_date = pd.Timestamp(dates_d[-1]).date()

    opens = df["Open"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()

    cal_start_np = np.datetime64(cal_start, "D")
    cal_end_np = np.datetime64(cal_end, "D")

    shifted_warning = None
    is_future_anchor = False

    if cal_start > latest_date:
        is_future_anchor = True
        anchor_date = latest_date
        anchor_price = float(closes[-1])
        anchor_label = f"尚未到達 {cal_start.strftime('%Y-%m-%d')}（暫以 {latest_date.strftime('%Y-%m-%d')} 收盤價模擬）"
    else:
        idx_a = int(np.searchsorted(dates_d, cal_start_np, side="left"))
        if idx_a >= len(dates_d):
            is_future_anchor = True
            anchor_date = latest_date
            anchor_price = float(closes[-1])
            anchor_label = f"{cal_start.strftime('%Y-%m-%d')} 後尚無開市日（暫以最新收盤價模擬）"
        else:
            anchor_date = pd.Timestamp(dates_d[idx_a]).date()
            if mode == "live":
                anchor_price = float(opens[idx_a])
                anchor_label = f"{anchor_date.strftime('%Y年%m月%d日')} 開盤價"
            else:
                if kind == "down":
                    anchor_price = float(highs[idx_a])
                    anchor_label = f"{anchor_date.strftime('%Y年%m月%d日')} 最高價"
                else:
                    anchor_price = float(lows[idx_a])
                    anchor_label = f"{anchor_date.strftime('%Y年%m月%d日')} 最低價"

        if not is_future_anchor and anchor_date != cal_start:
            shifted_warning = f"日曆日 {cal_start.strftime('%m/%d')} 非交易日，已順延對齊實際交易日 {anchor_date.strftime('%m/%d')}"

    eff_th = threshold * iv_scale if iv_enabled else threshold
    if kind == "up":
        raw_targets = [clean_float(anchor_price * (1.0 + threshold), 4)]
        iv_targets = [clean_float(anchor_price * (1.0 + eff_th), 4)]
    elif kind == "down":
        raw_targets = [clean_float(anchor_price * (1.0 - threshold), 4)]
        iv_targets = [clean_float(anchor_price * (1.0 - eff_th), 4)]
    else:
        raw_targets = [
            clean_float(anchor_price * (1.0 + threshold), 4),
            clean_float(anchor_price * (1.0 - threshold), 4),
        ]
        iv_targets = [
            clean_float(anchor_price * (1.0 + eff_th), 4),
            clean_float(anchor_price * (1.0 - eff_th), 4),
        ]

    actual_pct = 0.0
    status_code = "pending"
    status_label = "(未有結果)"

    if is_future_anchor:
        status_code = "future"
        status_label = "(未到達基準日 — 模擬)"
    else:
        idx_s = int(np.searchsorted(dates_d, np.datetime64(anchor_date, "D"), side="left"))
        idx_e = int(np.searchsorted(dates_d, min(cal_end_np, dates_d[-1]), side="right") - 1)
        if idx_e >= idx_s:
            seg_h = float(highs[idx_s : idx_e + 1].max())
            seg_l = float(lows[idx_s : idx_e + 1].min())
            if kind == "up":
                actual_val = max(0.0, (seg_h - anchor_price) / anchor_price)
            elif kind == "down":
                actual_val = max(0.0, (anchor_price - seg_l) / anchor_price)
            else:
                actual_val = max(abs(seg_h - anchor_price), abs(anchor_price - seg_l)) / anchor_price

            actual_pct = actual_val * 100.0
            if actual_val >= threshold:
                status_code = "hit"
                status_label = "(已中)"
            elif latest_date >= cal_end:
                status_code = "missed"
                status_label = "(未中 / 已結束)"
            else:
                status_code = "pending"
                status_label = "(未有結果 / 進行中)"

    return {
        "cal_start": cal_start.isoformat(),
        "cal_end": cal_end.isoformat(),
        "anchor_date": anchor_date.isoformat(),
        "anchor_label": anchor_label,
        "anchor_price": clean_float(anchor_price, 4),
        "shifted_warning": shifted_warning,
        "is_future_anchor": is_future_anchor,
        "raw_targets": raw_targets,
        "iv_targets": iv_targets,
        "actual_pct": clean_float(actual_pct, 2),
        "status_code": status_code,
        "status_label": status_label,
    }


def build_history_rows(df, dates_d, year_meta, ret_series, i_off, j_off, kind, mode, threshold):
    opens = df["Open"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    rows = []

    for y_idx, meta in enumerate(year_meta):
        val = ret_series[y_idx]
        if math.isnan(val):
            continue
        i_s = int(meta["idx_start"][i_off])
        i_e = int(meta["idx_end"][j_off])
        if i_e < i_s:
            continue

        d_s = pd.Timestamp(dates_d[i_s]).date()
        d_e = pd.Timestamp(dates_d[i_e]).date()
        cal_s = meta["base"] + timedelta(days=i_off)
        cal_e = meta["base"] + timedelta(days=j_off)

        seg_h = float(highs[i_s : i_e + 1].max())
        seg_l = float(lows[i_s : i_e + 1].min())
        anc = float(opens[i_s]) if mode == "live" else (float(highs[i_s]) if kind == "down" else float(lows[i_s]))
        extreme = seg_h if kind == "up" else (seg_l if kind == "down" else (seg_h if abs(seg_h - anc) >= abs(anc - seg_l) else seg_l))

        rows.append({
            "year": meta["year"],
            "cal_range": f"{cal_s.strftime('%m-%d')} ~ {cal_e.strftime('%m-%d')}",
            "actual_start": d_s.isoformat(),
            "actual_end": d_e.isoformat(),
            "shifted": d_s != cal_s,
            "anchor_price": clean_float(anc, 2),
            "extreme_price": clean_float(extreme, 2),
            "range_total_pct": clean_float(((seg_h - seg_l) / seg_l) * 100.0, 2),
            "realized_pct": clean_float(val * 100.0, 2),
            "hit": bool(val >= threshold),
        })

    rows.sort(key=lambda r: r["year"], reverse=True)
    return rows


@app.get("/", response_class=HTMLResponse)
def serve_index():
    html_path = BASE_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h3>找不到 index.html</h3>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/ohlc")
def get_ohlc(symbol: str = Query("^HSI"), max_years: int = Query(60, ge=5, le=100), force_refresh: bool = Query(False)):
    df, source_label = load_market_data(symbol, force_refresh=force_refresh)
    cutoff_year = df.index[-1].year - max_years
    sub = df[df.index >= f"{cutoff_year}-01-01"]
    if sub.empty:
        sub = df
    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    rows = [
        [idx.strftime("%Y-%m-%d"), compact_price(r["Open"]), compact_price(r["High"]), compact_price(r["Low"]), compact_price(r["Close"])]
        for idx, r in sub.iterrows()
    ]
    return JSONResponse({
        "symbol": symbol,
        "source": source_label,
        "generated_at": hkt_now,
        "data_start": sub.index[0].strftime("%Y-%m-%d"),
        "data_end": sub.index[-1].strftime("%Y-%m-%d"),
        "rows": len(rows),
        "data": rows,
    })


@app.post("/api/upload_csv")
async def upload_csv(file: UploadFile = File(...), name: str = Query("HSIF_CSV")):
    content = await file.read()
    try:
        raw_df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV 解析失敗：{e}")

    col_map = {c.strip().lower(): c for c in raw_df.columns}
    date_col = next((col_map[k] for k in ("time", "date", "datetime", "timestamp") if k in col_map), None)
    required = ["open", "high", "low", "close"]
    if not date_col or not all(k in col_map for k in required):
        raise HTTPException(
            status_code=400,
            detail="CSV 必須包含 time/date 及 open, high, low, close 欄位（支援 TradingView 直接匯出格式）。",
        )

    dt_series = raw_df[date_col]
    parsed_dt = pd.to_datetime(dt_series, unit="s", errors="coerce") if pd.api.types.is_numeric_dtype(dt_series) else pd.to_datetime(dt_series, errors="coerce")

    df = pd.DataFrame({
        "Open": pd.to_numeric(raw_df[col_map["open"]], errors="coerce"),
        "High": pd.to_numeric(raw_df[col_map["high"]], errors="coerce"),
        "Low": pd.to_numeric(raw_df[col_map["low"]], errors="coerce"),
        "Close": pd.to_numeric(raw_df[col_map["close"]], errors="coerce"),
    })
    df.index = parsed_dt.dt.normalize()
    df = df.dropna()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]

    if len(df) < 120:
        raise HTTPException(status_code=400, detail="有效日線不足 120 根，請匯入更長周期的歷史數據。")

    key = f"CSV:{name.strip() or 'CUSTOM'}"
    CUSTOM_DATASETS[key] = df
    return {
        "symbol": key,
        "rows": len(df),
        "start": df.index[0].strftime("%Y-%m-%d"),
        "end": df.index[-1].strftime("%Y-%m-%d"),
    }


@app.get("/api/analyze")
def analyze(
    symbol: str = Query("^HSI"),
    start_date: str = Query("2026-12-01"),
    end_date: str = Query("2027-01-28"),
    percent: float = Query(90.0, ge=50.0, le=99.0),
    mode: str = Query("live", pattern="^(live|original)$"),
    lookback_years: int = Query(20, ge=5, le=60),
    exclude_years: str = Query(""),
    current_iv: Optional[float] = Query(None, gt=0, le=200),
    iv_scaling: bool = Query(False),
    force_refresh: bool = Query(False),
):
    try:
        s_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        e_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=400, detail="日期格式須為 YYYY-MM-DD")

    num_days = (e_dt - s_dt).days + 1
    if num_days < 2 or num_days > 180:
        raise HTTPException(status_code=400, detail=f"區間天數須介於 2 至 180 天之間（目前為 {num_days} 天）。")

    df, source_label = load_market_data(symbol, force_refresh=force_refresh)
    dates_d = df.index.to_numpy(dtype="datetime64[D]")
    opens = df["Open"].to_numpy(dtype=np.float64)
    highs = df["High"].to_numpy(dtype=np.float64)
    lows = df["Low"].to_numpy(dtype=np.float64)
    closes = df["Close"].to_numpy(dtype=np.float64)

    latest_date = pd.Timestamp(dates_d[-1]).date()
    first_date = pd.Timestamp(dates_d[0]).date()

    excl_set = {int(t.strip()) for t in exclude_years.replace("，", ",").split(",") if t.strip().isdigit()}

    candidate_years = []
    for y in range(first_date.year, s_dt.year):
        win_start = safe_date(y, s_dt.month, s_dt.day)
        win_end = win_start + timedelta(days=num_days - 1)
        if win_start >= first_date and win_end <= latest_date and y not in excl_set:
            candidate_years.append(y)

    if lookback_years < 60:
        candidate_years = candidate_years[-lookback_years:]

    if len(candidate_years) < 3:
        raise HTTPException(status_code=400, detail=f"符合條件的完整歷史樣本僅 {len(candidate_years)} 年（最少需 3 年）。")

    ret_up, ret_down, ret_max, tri_i, tri_j, years_arr, year_meta = build_year_tensors(
        dates_d, opens, highs, lows, s_dt.month, s_dt.day, num_days, candidate_years, mode
    )

    hv20, _ = compute_annualized_hv(closes, window=20)
    yearly_hv_map = compute_yearly_hv(df)
    sample_hvs = [yearly_hv_map[y] for y in candidate_years if y in yearly_hv_map]
    hist_median_hv = clean_float(float(np.median(sample_hvs)), 2) if sample_hvs else None

    iv_ref = current_iv if current_iv is not None else hv20
    iv_scale = float(np.clip(iv_ref / hist_median_hv, 0.5, 2.0)) if (iv_scaling and iv_ref and hist_median_hv and hist_median_hv > 0) else 1.0

    q = (100.0 - percent) / 100.0
    cards = {}
    for kind, title, mat in [("up", "升波幅", ret_up), ("down", "跌波幅", ret_down), ("max", "最大波幅", ret_max)]:
        q_vals = fast_nanquantile_axis0(mat, q, min_valid=3)
        if np.all(np.isnan(q_vals)):
            raise HTTPException(status_code=400, detail=f"{title} 無有效統計結果，請調整日期或參數。")

        best_col = int(np.nanargmax(q_vals))
        i_off = int(tri_i[best_col])
        j_off = int(tri_j[best_col])
        best_th = float(q_vals[best_col])

        col_series = mat[:, best_col]
        valid_col = col_series[~np.isnan(col_series)]
        step_levels = {str(p_lvl): clean_float(float(np.percentile(valid_col, 100 - p_lvl)) * 100.0, 2) for p_lvl in (70, 80, 90)}

        live_info = evaluate_live_window(df, dates_d, s_dt, i_off, j_off, kind, mode, best_th, iv_scale, iv_scaling)
        history_rows = build_history_rows(df, dates_d, year_meta, col_series, i_off, j_off, kind, mode, best_th)
        oos_info = run_walk_forward_oos(mat, years_arr, tri_i, tri_j, s_dt.month, s_dt.day, q, oos_count=5)

        recent5 = history_rows[:5]
        recent5_hits = sum(1 for r in recent5 if r["hit"])

        anc_p = live_info["anchor_price"]
        step_prices = {}
        for p_lvl_str, pct_val in step_levels.items():
            ratio = pct_val / 100.0
            if kind == "up":
                step_prices[p_lvl_str] = [clean_float(anc_p * (1.0 + ratio), 2)]
            elif kind == "down":
                step_prices[p_lvl_str] = [clean_float(anc_p * (1.0 - ratio), 2)]
            else:
                step_prices[p_lvl_str] = [clean_float(anc_p * (1.0 + ratio), 2), clean_float(anc_p * (1.0 - ratio), 2)]

        oos_rate = oos_info.get("hit_rate_pct")
        if oos_rate is None:
            risk_level, risk_text = "unknown", "樣本不足無法驗證"
        elif percent - oos_rate <= 12:
            risk_level, risk_text = "low", "樣本外穩健"
        elif percent - oos_rate <= 28:
            risk_level, risk_text = "medium", "中度過擬合衰減"
        else:
            risk_level, risk_text = "high", "高過擬合風險"

        d1_dt = s_dt + timedelta(days=i_off)
        d2_dt = s_dt + timedelta(days=j_off)

        cards[kind] = {
            "kind": kind,
            "title": title,
            "best_i": i_off,
            "best_j": j_off,
            "range_label": f"{d1_dt.month}月{d1_dt.day}日 — {d2_dt.month}月{d2_dt.day}日",
            "predicted_pct": clean_float(best_th * 100.0, 2),
            "iv_adjusted_pct": clean_float(best_th * iv_scale * 100.0, 2),
            "sample_years_used": len(history_rows),
            "fixed_recent5": f"{recent5_hits}/{len(recent5)}",
            "live": live_info,
            "step_levels_pct": step_levels,
            "step_prices": step_prices,
            "oos": oos_info,
            "overfit_risk": {"level": risk_level, "label": risk_text},
            "history": history_rows,
        }

    chart_start = np.datetime64(s_dt - timedelta(days=25), "D")
    chart_end = np.datetime64(min(e_dt + timedelta(days=10), latest_date), "D")
    c_mask = (dates_d >= chart_start) & (dates_d <= chart_end)
    c_df = df.loc[c_mask] if np.any(c_mask) else df.tail(60)

    candles = [
        {
            "time": idx.strftime("%Y-%m-%d"),
            "open": clean_float(r["Open"], 2),
            "high": clean_float(r["High"], 2),
            "low": clean_float(r["Low"], 2),
            "close": clean_float(r["Close"], 2),
        }
        for idx, r in c_df.iterrows()
    ]

    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")

    return JSONResponse({
        "meta": {
            "symbol": symbol,
            "source": source_label,
            "generated_at": hkt_now,
            "start_date": start_date,
            "end_date": end_date,
            "num_days": num_days,
            "percent": percent,
            "mode": mode,
            "mode_label": "實盤無未來函數（開盤價錨定）" if mode == "live" else "原版日內極值對照（High/Low）",
            "data_start": first_date.isoformat(),
            "data_end": latest_date.isoformat(),
            "latest_close": clean_float(closes[-1], 2),
            "sample_years": candidate_years,
            "sample_count": len(candidate_years),
            "excluded_years": sorted(list(excl_set)),
            "hv20_pct": hv20,
            "hist_median_hv_pct": hist_median_hv,
            "iv_scaling_enabled": iv_scaling,
            "iv_input_pct": clean_float(iv_ref, 2),
            "iv_scale_factor": clean_float(iv_scale, 3),
        },
        "cards": cards,
        "candles": candles,
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
