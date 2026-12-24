"""Check the default SE374 backup and package the team's handoff without raw images."""
import argparse
import csv
import math
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def pack(backup):
    root = backup / "course/full"
    run = root / "seed42"
    metrics = run / "metrics"
    with (root / "split.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if (Counter(r["split"] for r in rows) != {"train": 10500, "val": 2250, "test": 2250}
            or len({r["image_id"] for r in rows}) != 15000
            or any(r["used"].lower() != "true" for r in rows)):
        raise ValueError("Expected the full internal split with 15,000 distinct images")

    files = {root / "config.json": "config.json", root / "split.csv": "split.csv"}
    for name in ("rajaraman_resnet_bs.pt", "hmchuong_ae.pt", "yolo11s.pt"):
        files[root / "initial_weights" / name] = "initial_weights/" + name
    for code in ("A", "B1", "B2"):
        if not (run / (code + ".done")).is_file():
            raise ValueError(f"{code} incomplete")
        files[run / code / "weights/best.pt"] = f"weights/{code}_best.pt"
        for name in ("results.csv", "args.yaml", "run_info.json"):
            files[run / code / name] = f"{code}/{name}"
        table = metrics / (code + ".csv")
        with table.open(encoding="utf-8-sig") as f:
            records = list(csv.DictReader(f))
        if len(records) != 15 or len({r["class"] for r in records}) != 15:
            raise ValueError(f"{code}: expected 14 classes and ALL")
        overall = next(r for r in records if r["class"] == "ALL")
        for key in ("AP50", "AP50_95"):
            if not 0 <= float(overall[key]) <= 1:
                raise ValueError(f"Invalid {code} {key}")
        print(code, "mAP50", overall["AP50"], "mAP50-95", overall["AP50_95"])
        files[table] = "metrics/" + table.name
    for metric in ("AP50", "AP50_95"):
        for ext in ("csv", "md", "png"):
            name = f"compare_{metric}.{ext}"
            files[metrics / name] = "metrics/" + name
        with (metrics / f"compare_{metric}.csv").open(encoding="utf-8-sig") as f:
            compared = list(csv.DictReader(f))
        for code in ("A", "B1", "B2"):
            with (metrics / f"{code}.csv").open(encoding="utf-8-sig") as f:
                values = {r["class"]: float(r[metric]) for r in csv.DictReader(f)}
            if ({r["class"] for r in compared} != values.keys() or len(compared) != 15
                    or any(not math.isclose(float(r[code]), values[r["class"]], abs_tol=1e-10)
                           for r in compared)):
                raise ValueError(f"Recheck {metric} for {code}")
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty: {path}")
    output = backup / "SE374_KetQua.zip"
    tmp = output.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=1) as z:
        for path, dest in files.items():
            z.write(path, dest)
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP verification failed")
    tmp.replace(output)
    print("Verified:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path, default=os.getenv("BACKUP"))
    args = parser.parse_args()
    if not args.backup:
        parser.error("Set BACKUP or pass --backup")
    pack(args.backup)
