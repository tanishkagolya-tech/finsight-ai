import csv
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = "data/news/label_sheet2.csv"
OUT = "data/news/label_sheet2_human.csv"

try:
    rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig", newline="")))
except UnicodeDecodeError:
    rows = list(csv.DictReader(open(SRC, encoding="cp1252", newline="")))

done = {}
if os.path.exists(OUT):
    for r in csv.DictReader(open(OUT, encoding="utf-8-sig", newline="")):
        done[r["id"]] = r["label_human"]


def save():
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "title", "label_human"])
        for r in rows:
            if r["id"] in done:
                w.writerow([r["id"], r["title"], done[r["id"]]])


todo = [r for r in rows if r["id"] not in done]
print(f"{len(done)} already done, {len(todo)} to go.")
print("p = good news for crypto | n = bad news | u = neutral, question or analysis")
print("s = skip (I do not understand it) | q = quit and save")
print("Give each title at least 10 seconds. Skipping is better than guessing.\n")
for r in todo:
    while True:
        a = input(f"[{r['id']}] {r['title']}\n   > ").strip().lower()
        if a in ("p", "n", "u", "s", "q"):
            break
        print("   Type only p, n, u, s or q.")
    if a == "q":
        break
    done[r["id"]] = {"p": "pos", "n": "neg", "u": "neu", "s": "skip"}[a]
    save()
save()
kept = sum(1 for v in done.values() if v != "skip")
print(f"\nSaved. Labeled: {kept} | skipped: {len(done) - kept}")