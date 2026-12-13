import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
cfg = json.loads((root / "settings.json").read_text())
labels = np.array(cfg["labels"])
activities = cfg["activities"]
locations = ["back", "thigh"]
channels = [s + "_" + a for s in locations for a in "xyz"]
features = [s + "_" + a + "_" + stat for s in locations
            for a in ["x", "y", "z", "mag"] for stat in ["mean", "std"]]
sensors = {"both": features, "back": features[:8], "thigh": features[8:]}


def summarize(x):
    parts = []
    for a in np.split(x, 2, axis=2):
        mag = np.linalg.norm(a, axis=2, keepdims=True)
        z = np.concatenate([a, mag], axis=2)
        parts.append(np.stack([z.mean(axis=1), z.std(axis=1)], axis=2).reshape(len(x), 8))
    return np.hstack(parts)


def get_windows(df, sid):
    t = pd.to_datetime(df.timestamp, format="mixed")
    x = df[channels].to_numpy(dtype=float)
    y = df.label.to_numpy()
    dt = np.diff(t.to_numpy(dtype="datetime64[ns]")) / np.timedelta64(1, "ms")
    assert np.isfinite(x).all() and np.isin(y, labels).all()
    assert not df.isna().any().any() and (dt > 0).all()
    size = cfg["window"]
    cuts = np.r_[0, np.flatnonzero(dt > cfg["gap_ms"]) + 1, len(y)]
    start = np.concatenate([np.arange(a, b - size + 1, size, dtype=int)
                            for a, b in zip(cuts[:-1], cuts[1:])])
    idx = start[:, None] + np.arange(size)
    end = idx[:, -1]
    assert np.all(np.diff(start) >= size)
    assert dt[idx[:, :-1]].max() <= cfg["gap_ms"]
    mixed = (y[idx] != y[end, None]).any(axis=1)
    frame = pd.DataFrame(dict(subject=sid, start=start, end=end,
                              begin=t.iloc[start].to_numpy(), decision=t.iloc[end].to_numpy(),
                              mixed=mixed.astype(int), target=y[end]))
    frame[features] = summarize(x[idx])
    audit = dict(subject=sid, rows=len(df), gaps=len(cuts)-2, max_gap_ms=dt.max(),
                 tail_rows=len(df)-len(frame)*size, windows=len(frame),
                 mixed_windows=mixed.sum(), first=t.iloc[0], last=t.iloc[-1])
    counts = []
    for label, activity in zip(labels, activities):
        counts.append([sid, label, activity, (y == label).sum(), (y[end] == label).sum()])
    return frame, audit, counts


def prepare(out):
    archive = root / "data/har70.zip"
    if not archive.exists():
        urlretrieve(cfg["dataset"], archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != cfg["archive_sha256"]:
        raise ValueError("Unexpected UCI archive. Check data/har70.zip.")
    frames, audits, counts = [], [], []
    with ZipFile(archive) as z:
        for row in pd.read_csv(root / "data/manifest.csv").itertuples():
            sid = int(row.filename.split(".")[0])
            name = "har70plus/" + row.filename
            assert hashlib.sha256(z.read(name)).hexdigest() == row.sha256
            with z.open(name) as f:
                df = pd.read_csv(f)
            frame, audit, c = get_windows(df, sid)
            assert len(df) == row.samples
            assert all(v[3] == getattr(row, f"label_{v[1]}") for v in c)
            frames.append(frame)
            audits.append(audit)
            counts.extend(c)
    data = pd.concat(frames, ignore_index=True)
    data.insert(0, "window_id", np.arange(len(data)))
    audit = pd.DataFrame(audits)
    assert audit.subject.tolist() == list(range(501, 519))
    assert audit.rows.sum() == 2259597
    assert audit.loc[:14, "windows"].sum() == 18217
    assert audit.loc[:14, "gaps"].sum() == 211
    assert audit.loc[:14, "tail_rows"].sum() == 10860
    data.to_csv(out / "windows.csv.gz", index=False, compression={"method":"gzip", "mtime":0})
    audit.to_csv(out / "audit.csv", index=False)
    counts = pd.DataFrame(counts, columns=["subject","label","activity","rows","windows"])
    counts.to_csv(out / "activity_counts.csv", index=False)
    return data
