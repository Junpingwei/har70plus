from pathlib import Path
from urllib.request import urlretrieve
import json
import hashlib

root=Path(__file__).resolve().parent
cfg=json.loads((root/"settings.json").read_text())
target=root/"data"/"har70.zip"
if not target.exists():
    urlretrieve(cfg["dataset"],target)
if hashlib.sha256(target.read_bytes()).hexdigest()!=cfg["archive_sha256"]:
    raise ValueError("Incorrect archive checksum")
print("Verified UCI archive")
