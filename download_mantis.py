import os
import json
import requests

FILES = {
    "config.json":       "https://huggingface.co/paris-noah/Mantis-8M/resolve/main/config.json",
    "model.safetensors": "https://huggingface.co/paris-noah/Mantis-8M/resolve/main/model.safetensors",
}
TARGET = "models/Mantis-8M"
os.makedirs(TARGET, exist_ok=True)

for fname, url in FILES.items():
    dst = os.path.join(TARGET, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        print(f"SKIP {fname} ({os.path.getsize(dst):,} bytes)")
        continue
    print(f"Downloading {fname} ...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
    print(f"  OK: {os.path.getsize(dst):,} bytes")


with open(os.path.join(TARGET, "config.json"), encoding="utf-8") as f:
    cfg = json.load(f)
print(f"config.json valid, keys={len(cfg)}")
