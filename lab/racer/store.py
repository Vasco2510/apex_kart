"""On-disk training episodes: JPEG half-resolution frames plus one float label row per frame."""
from __future__ import annotations
import io
import uuid
from pathlib import Path
import numpy as np
from PIL import Image

# Episodes written before "curv" existed have only the first 14 columns; racer/labels.py fills it in.
# "forced" (1 while a collector chaos event overrode the executed action) is absent before round 3: read as 0.
COLUMNS = ("steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue", "speed", "energy", "position",
           "powerup", "on_road", "prev_drift", "tick", "curv", "forced")
INDEX = {name: i for i, name in enumerate(COLUMNS)}
LEGACY_WIDTH = 14


def state_labels(kart, tick):
    """Label columns that come from the privileged state of the observed kart."""
    return {"speed": kart["speed"], "energy": kart["energy"], "position": kart["position"],
            "powerup": kart["powerup"]["type"], "on_road": float(bool(kart["is_on_road"])), "tick": tick}


class EpisodeWriter:
    def __init__(self, folder, track, kart, quality=85):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.name = uuid.uuid4().hex
        self.track, self.kart, self.quality = track, kart, quality
        self.blobs, self.rows = [], []

    def add(self, half, **labels):
        buffer = io.BytesIO()
        Image.fromarray(half).save(buffer, "JPEG", quality=self.quality)
        self.blobs.append(buffer.getvalue())
        self.rows.append([float(labels.get(c, 0.0)) for c in COLUMNS])

    def finish(self):
        if not self.blobs:
            return None
        offsets = np.cumsum([0] + [len(b) for b in self.blobs], dtype=np.int64)
        (self.folder/f"{self.name}.bin").write_bytes(b"".join(self.blobs))
        np.savez(self.folder/f"{self.name}.npz", labels=np.asarray(self.rows, np.float32), offsets=offsets,
                 track=self.track, kart=self.kart)
        return self.folder/f"{self.name}.bin"


def decode(blob):
    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"), np.uint8)


def episodes(folders):
    return sorted(p for folder in folders for p in Path(folder).glob("*.npz"))
