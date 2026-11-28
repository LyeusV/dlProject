"""Read and validate the parent project's existing memory-mapped log-Mel shards."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset/openmic-2018"
CACHE = ROOT / "dataset/logMelCache"
SHAPE = (1 + (10 * SAMPLE_RATE - FRAME) // HOP, BANDS)


def feature_hash():
    return hashlib.sha256((ROOT / "src/audioFeatures.py").read_bytes()).hexdigest()


def groups():
    result = defaultdict(list)
    keys = []
    for split in ("train", "validation"):
        keys.extend((ROOT / "dataset/preparedSplits" / f"{split}.csv").read_text().splitlines())
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate keys in training/validation")
    for key in sorted(keys):
        result[key[:3]].append(key)
    return result


def describe(keys, version):
    items = []
    for key in keys:
        stat = audio_path(key).stat()
        items.append((key, stat.st_size, stat.st_mtime_ns))
    signature = hashlib.sha256(json.dumps([version, items]).encode()).hexdigest()
    return CACHE / f"mel{keys[0][:3]}{signature}.npy"


def audio_path(key):
    return DATA / "audio" / key[:3] / f"{key}.ogg"


def open_shard(path, count):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != (count, *SHAPE) or array.dtype != np.float32 or path.stat().st_size != array.offset + array.nbytes:
        raise ValueError(f"Invalid feature shard {path}")
    return array


def read_cache():
    index = {}
    version = feature_hash()
    for keys in groups().values():
        path = describe(keys, version)
        try:
            array = open_shard(path, len(keys))
        except (OSError, ValueError, EOFError) as error:
            raise RuntimeError("Feature cache missing or invalid. Expected the existing parent project cache.") from error
        index.update((key, (array, row)) for row, key in enumerate(keys))
    return index
