import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
import server

DATA_DIR = ROOT / "data"
SYMBOLS = {
    "^HSI": "HSI",
    "^NDX": "NDX",
    "^HSCE": "HSCE",
    "^GSPC": "GSPC",
}
MODES = [
    ("live", ""),
    ("original", "_orig"),
]
MAX_OHLC_YEARS = 60


def compact_price(val: float) -> float:
    f = float(val)
    return round(f, 2) if abs(f) >= 100 else round(f, 4)


def write_compact_ohlc(sym: str, code: str) -> None:
    df, _ = server.load_market_data(sym, force_refresh=False)
    cutoff_year = df.index[-1].year - MAX_OHLC_YEARS
    sub = df[df.index >= f"{cutoff_year}-01-01"]
    if sub.empty:
        sub = df

    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    rows = [
        [
            idx.strftime("%Y-%m-%d"),
            compact_price(r["Open"]),
            compact_price(r["High"]),
            compact_price(r["Low"]),
            compact_price(r["Close"]),
        ]
        for idx, r in sub.iterrows()
    ]
    payload = {
        "symbol": sym,
        "code": code,
        "source": "Yahoo Finance",
        "generated_at": hkt_now,
        "data_start": sub.index[0].strftime("%Y-%m-%d"),
        "data_end": sub.index[-1].strftime("%Y-%m-%d"),
        "rows": len(rows),
        "data": rows,
    }
    ohlc_file = DATA_DIR / f"ohlc_{code}.json"
    ohlc_file.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    size_kb = ohlc_file.stat().st_size / 1024
    print(f"Wrote {ohlc_file} ({sym}, {len(rows)} rows, {size_kb:.1f} KB)")


def main():
    client = TestClient(server.app)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ok_symbols = 0

    for sym, code in SYMBOLS.items():
        try:
            server.load_market_data(sym, force_refresh=True)
            write_compact_ohlc(sym, code)
            ok_symbols += 1
        except Exception as e:
            print(f"WARN: Failed to export OHLC for {sym}: {e}")
            continue

        for mode, suffix in MODES:
            try:
                resp = client.get(
                    "/api/analyze",
                    params={
                        "symbol": sym,
                        "start_date": "2026-12-01",
                        "end_date": "2027-01-28",
                        "percent": 90.0,
                        "mode": mode,
                        "lookback_years": 20,
                        "iv_scaling": False,
                        "force_refresh": False,
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
                out_file = DATA_DIR / f"latest_{code}{suffix}.json"
                out_file.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(f"Wrote {out_file} ({sym}, mode={mode})")

                if sym == "^HSI" and mode == "live":
                    default_file = DATA_DIR / "latest.json"
                    default_file.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    print(f"Wrote {default_file} (default ^HSI live)")
            except Exception as e:
                print(f"WARN: Failed to build snapshot for {sym} (mode={mode}): {e}")

    if ok_symbols == 0:
        raise SystemExit("ERROR: All symbols failed to fetch OHLC data.")


if __name__ == "__main__":
    main()
