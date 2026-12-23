import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
import server

DATA_DIR = ROOT / "data"
SYMBOLS = {
    "^HSI": "latest_HSI.json",
    "^NDX": "latest_NDX.json",
    "^HSCE": "latest_HSCE.json",
    "^GSPC": "latest_GSPC.json",
}


def main():
    client = TestClient(server.app)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for sym, filename in SYMBOLS.items():
        try:
            resp = client.get(
                "/api/analyze",
                params={
                    "symbol": sym,
                    "start_date": "2026-12-01",
                    "end_date": "2027-01-28",
                    "percent": 90.0,
                    "mode": "live",
                    "lookback_years": 20,
                    "iv_scaling": False,
                    "force_refresh": True,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            out_file = DATA_DIR / filename
            out_file.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Wrote {out_file} ({sym})")

            # Default fallback for backwards compatibility
            if sym == "^HSI":
                default_file = DATA_DIR / "latest.json"
                default_file.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(f"Wrote {default_file} (default ^HSI)")
        except Exception as e:
            print(f"WARN: Failed to build snapshot for {sym}: {e}")


if __name__ == "__main__":
    main()
