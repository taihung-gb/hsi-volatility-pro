import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
import server

OUT_FILE = ROOT / "data" / "latest.json"


def main():
    client = TestClient(server.app)
    resp = client.get(
        "/api/analyze",
        params={
            "symbol": "^HSI",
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
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(resp.json(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
