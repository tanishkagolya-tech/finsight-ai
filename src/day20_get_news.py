import os
import shutil
from huggingface_hub import HfApi, hf_hub_download

REPO = "maryamfakhari/crypto-news-coindesk-2020-2025"
MAX_GB = 1.5

info = HfApi().dataset_info(REPO, files_metadata=True)
print("Files in the dataset repo:")
files = []
for s in info.siblings:
    size = s.size or 0
    print(f"  {s.rfilename:55s} {size / 1e6:9.1f} MB")
    files.append((s.rfilename, size))

csvs = [(n, sz) for n, sz in files if n.lower().endswith(".csv")]
if not csvs:
    print("\nNo CSV found. Send me the list above.")
    raise SystemExit
name, size = max(csvs, key=lambda x: x[1])
print(f"\nCSV chosen: {name} ({size / 1e9:.2f} GB)")
if size == 0:
    print("Size unknown. Open the Files tab on the dataset page, check the size, and tell me.")
    raise SystemExit
free = shutil.disk_usage(".").free / 1e9
print(f"Free disk space: {free:.1f} GB")
if size / 1e9 > MAX_GB or free < size / 1e9 * 2 + 2:
    print("Too large for the safety limits. Not downloading. Send me this output.")
    raise SystemExit

os.makedirs("data/news", exist_ok=True)
path = hf_hub_download(REPO, name, repo_type="dataset", local_dir="data/news")
print("Saved to", path)