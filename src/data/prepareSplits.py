"""Build artist-disjoint OpenMIC manifests from the official partitions."""

import csv
import random
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2] / "dataset"
    source = root / "openmic-2018"
    with (source / "openmic-2018-metadata.csv").open(encoding="utf-8", newline="") as stream:
        artists = {row["sample_key"]: row["artist_id"] for row in csv.DictReader(stream)}

    def read_partition(name):
        return set((source / "partitions" / f"split01_{name}.csv").read_text().splitlines())

    pool = read_partition("train")
    test = read_partition("test")
    if pool & test or pool | test != set(artists) or not all(artists.values()):
        raise ValueError("Official partitions and artist metadata do not agree")

    test_artists = {artists[key] for key in test}
    excluded = {key for key in pool if artists[key] in test_artists}
    eligible = pool - excluded
    groups = sorted({artists[key] for key in eligible})
    random.Random(42).shuffle(groups)
    validation_artists = set(groups[:round(len(groups) * 0.2)])
    validation = {key for key in eligible if artists[key] in validation_artists}
    output = root / "preparedSplits"
    output.mkdir(exist_ok=True)
    for name, keys in (("train", eligible - validation), ("validation", validation),
                       ("test", test), ("excluded", excluded)):
        (output / f"{name}.csv").write_text(
            "".join(f"{key}\n" for key in sorted(keys)), encoding="ascii"
        )
        print(name, len(keys), "clips,", len({artists[key] for key in keys}), "artists")


if __name__ == "__main__":
    main()
