"""Download and verify the pinned IL_Replay_1115 replay shards (four threads max)."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "90273c9116825a50c9f4bea0b643368cb77bff56"
BASE = f"https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/resolve/{REVISION}"
ROOT = Path("artifacts/il_replay_1115")


def fetch(entry):
    target = ROOT / entry["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == entry["bytes"]:
        data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() == entry["sha256"]:
            return entry["path"], "cached"
    data = urlopen(f"{BASE}/{entry['path']}", timeout=120).read()
    assert len(data) == entry["bytes"], entry["path"]
    assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["path"]
    temp = target.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(target)
    return entry["path"], "downloaded"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "manifest.json"
    if not manifest_path.exists():
        manifest_path.write_bytes(urlopen(f"{BASE}/manifest.json", timeout=30).read())
    manifest = json.loads(manifest_path.read_text())
    entries = [e for e in manifest["files"] if e["path"].startswith("replays/")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, entry) for entry in entries]
        for future in as_completed(futures):
            path, status = future.result()
            print(path, status, flush=True)
    print(f"Verified {len(entries)} replay shards at revision {REVISION}")


if __name__ == "__main__":
    main()
