"""Text columns of the published NuRisk dataset (about 60 MB of the 126 GB).

The parquet files are read with HTTP range requests, so the images are never
downloaded. A finished shard is not fetched again.
"""
import os
import sys
import time

import fsspec
import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/Yuan-avs/Nurisk/resolve/main/data/"
COLUMNS = ["image.path", "question", "answer", "scenario", "ego_length", "ego_width"]
SHARDS = [f"train-{i:05d}-of-00060.parquet" for i in range(60)]
SHARDS += [f"validation-{i:05d}-of-00007.parquet" for i in range(7)]


def fetch(name, target, tries=6):
    for attempt in range(tries):
        try:
            fs = fsspec.filesystem("http", skip_instance_cache=True)
            with fs.open(BASE + name, block_size=2**17, cache_type="readahead") as f:
                table = pq.ParquetFile(f).read(columns=COLUMNS, use_threads=False)
            pq.write_table(table, target + ".tmp")
            os.replace(target + ".tmp", target)
            return table.num_rows
        except (OSError, ValueError) as err:
            print(f"{name}: attempt {attempt + 1} failed: {err}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"cannot fetch {name}")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name in SHARDS:
        target = os.path.join(out, name)
        if not os.path.exists(target):
            print(name, fetch(name, target), flush=True)


if __name__ == "__main__":
    main()
