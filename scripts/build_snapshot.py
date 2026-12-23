import json
import sys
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


def main():
    client = TestClient(server.app)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for sym, code in SYMBOLS.items():
        for idx, (mode, suffix) in enumerate(MODES):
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
                        "force_refresh": (idx == 0),  # 僅首輪強制刷新，第二輪復用快取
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


if __name__ == "__main__":
    main()
