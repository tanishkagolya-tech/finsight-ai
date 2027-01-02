import sqlite3
import pandas as pd

conn = sqlite3.connect("data/finsight.db")
te = pd.read_sql("SELECT * FROM transactions_split WHERE split = 'test'", conn)
conn.close()

fr = te[te["class"] == 1].sample(40, random_state=42)
no = te[te["class"] == 0].sample(160, random_state=42)
s = pd.concat([fr, no]).sample(frac=1, random_state=42).reset_index(drop=True)
s = s.drop(columns=["time", "split"]).rename(columns={"class": "actual_class"})
s.insert(0, "tx_id", range(1, len(s) + 1))
s.to_csv("app_data/sample_transactions.csv", index=False)
print(s.shape, "| frauds:", int(s["actual_class"].sum()))
print(list(s.columns))