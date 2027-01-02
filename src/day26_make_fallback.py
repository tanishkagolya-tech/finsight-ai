import sys
sys.path.insert(0, ".")
import json
from datetime import datetime, timezone

from fincore import data, vol

out = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
       "note": "Derived volatility forecasts only (no raw prices). Source: Yahoo Finance via yfinance.",
       "forecasts": {}}
for sym in ["BTC", "ETH"]:
    out["forecasts"][sym] = vol.forecast(data.load_close(sym))
with open("app_data/last_forecast.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))