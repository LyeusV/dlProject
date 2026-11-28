"""Build shared, memory-mapped log-Mel shards for training and validation."""
import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Concurrent feature jobs already provide CPU parallelism.
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from src.data.audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE, log_mel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset/openmic-2018"
CACHE = ROOT / "dataset/logMelCache"
SHAPE = (1 + (10 * SAMPLE_RATE - FRAME) // HOP, BANDS)


def feature_hash():
    source = Path(__file__).with_name("audioFeatures.py").read_bytes()
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()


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
            raise RuntimeError("Feature cache missing or invalid. Run python -m src.data.prepareFeatures first.") from error
        index.update((key, (array, row)) for row, key in enumerate(keys))
    return index


def prepare():
    started = time.perf_counter()
    CACHE.mkdir(exist_ok=True)
    version = feature_hash()
    created = reused = 0
    compute = write = check = 0.0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for keys in groups().values():
            tick = time.perf_counter()
            path = describe(keys, version)
            try:
                open_shard(path, len(keys))
            except (OSError, ValueError, EOFError):
                pass
            else:
                reused += len(keys)
                check += time.perf_counter() - tick
                continue
            check += time.perf_counter() - tick
            tick = time.perf_counter()
            arrays = np.stack(list(pool.map(log_mel, map(audio_path, keys))))
            if arrays.shape != (len(keys), *SHAPE) or arrays.dtype != np.float32 or not np.isfinite(arrays).all():
                raise ValueError(f"Invalid extracted features in {path.name}")
            compute += time.perf_counter() - tick
            tick = time.perf_counter()
            with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                with temporary.open("wb") as stream:
                    np.save(stream, arrays, allow_pickle=False)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            created += len(keys)
            write += time.perf_counter() - tick
    print(f"created={created} reused={reused} checks={check:.2f}s extraction={compute:.2f}s "
          f"write={write:.2f}s total={time.perf_counter()-started:.2f}s", flush=True)


if __name__ == "__main__":
    prepare()
