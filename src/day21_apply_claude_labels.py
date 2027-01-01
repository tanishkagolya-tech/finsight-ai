import pandas as pd

code = (
    "nunuuuuppu"   # ids 1-10
    "unpuupuuun"   # 11-20
    "unupunpppu"   # 21-30
    "unppunpuup"   # 31-40
    "nuppuunnuu"   # 41-50
    "puuuupupnu"   # 51-60
    "uppppuuunp"   # 61-70
    "pnupupuuup"   # 71-80
    "npppppunnp"   # 81-90
    "uupuunupnp"   # 91-100
)
m = {"p": "pos", "n": "neg", "u": "neu"}

sheet = pd.read_csv("data/news/label_sheet.csv", encoding="utf-8-sig")
assert len(code) == 100 and len(sheet) == 100, "unexpected sheet length"
assert sheet.loc[0, "title"].startswith("Bitcoin [BTC]: A sell-off"), "sheet order differs"
assert sheet.loc[99, "title"].startswith("Galaxy Digital"), "sheet order differs"
sheet["label_claude"] = [m[c] for c in code]
sheet.to_csv("data/news/label_sheet_claude.csv", index=False, encoding="utf-8-sig")
print(sheet["label_claude"].value_counts().to_string())
print("Saved data/news/label_sheet_claude.csv")