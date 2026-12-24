"""Run from the repository root with python -m scripts.run_suite."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts.run_experiment import ROOT, PRETRAINED, find_inputs

BASE = ROOT / "SE374_results/data"
NAMES = dict(zip(("A", "B1", "B2"), ("A_original", *PRETRAINED)))
ALL = [*NAMES, "C0", "C1", "C2"]


def call(module, *args):
    command = [sys.executable, "-m", module, *map(str, args)]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def split_for(mode):
    df = pd.read_csv(BASE / "vindr_splits.csv")
    expected_counts = {"train": 10500, "val": 2250, "test": 2250}
    if (len(df) != 15000 or not df.image_id.is_unique or df.image_id.isna().any()
            or df.split.value_counts().to_dict() != expected_counts
            or df.used.dtype != bool
            or df[df.used].split.value_counts().to_dict() != {"train": 4538, "val": 966, "test": 987}):
        raise ValueError("Unexpected reference split")
    if mode == "full":
        df["used"] = True
    elif mode == "sampled":
        df.loc[df.split == "test", "used"] = True
    elif mode == "legacy":
        df["used"] = df.split == "test"
    return df


def pin(path, config):
    text = json.dumps(config, indent=2, sort_keys=True, default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf8") != text:
        raise SystemExit(f"Different configuration at {path}. Use another --tag.")
    path.write_text(text, encoding="utf8")


def prepare(code, root, inputs, df, device):
    import yaml
    from tqdm import tqdm
    from src.common.io import imread_gray, imwrite
    from src.detection.make_fused import fuse
    from src.detection.prepare_vindr import place_image

    data = root / "datasets"
    original = data / "A"
    dst = data / code
    raw = inputs["images_dir"]
    split = root / "split.csv"
    if code == "A":
        for part in ("train", "val", "test"):
            (original / "images" / part).mkdir(parents=True, exist_ok=True)
        call("src.detection.prepare_vindr", "--csv", inputs["csv"], "--meta-csv", inputs["meta_csv"],
             "--images-dir", raw, "--splits-csv", split, "--out-root", original, "--link", "hardlink")
    else:
        source = raw
        if code != "C0":
            method = NAMES["B" + code[1]]
            source = data / method
            if set(df.image_id) - {f.stem for f in source.glob("*.png")}:
                call("src.bone_suppression.infer", "--ckpt", ROOT / PRETRAINED[method][0],
                     "--input", raw, "--output", source, "--ids", split, "--skip-existing",
                     "--device", f"cuda:{device}" if device.isdigit() else device)
        for row in tqdm(df.itertuples(), total=len(df), desc=code):
            name = row.image_id + ".png"
            target = dst / "images" / row.split / name
            if not target.exists():
                if code.startswith("C"):
                    img = imread_gray(raw / name)
                    other = img if code == "C0" else imread_gray(source / name)
                    tmp = data / "writing.png"
                    imwrite(tmp, fuse(img, other))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp.replace(target)
                else:
                    place_image(source / name, target, "hardlink")
            label = Path("labels") / row.split / (row.image_id + ".txt")
            place_image(original / label, dst / label, "hardlink")
        cfg = yaml.safe_load((original / "data.yaml").read_text(encoding="utf8"))
        cfg["path"] = str(dst)
        (dst / "data.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
    for part, group in df.groupby("split"):
        actual = {p.stem for p in (dst / "images" / part).glob("*.png") if p.stat().st_size}
        if actual != set(group.image_id):
            raise ValueError(f"Unexpected image set in {dst}/{part}")
    return dst / "data.yaml"


def top_two(runs):
    scores = {}
    for code, folder in runs.items():
        if code != "A":
            history = pd.read_csv(folder / "results.csv")
            history.columns = history.columns.str.strip()
            scores[code] = float(history["metrics/mAP50-95(B)"].max())
    if not all(pd.notna(v) for v in scores.values()):
        raise ValueError("Invalid validation scores")
    return sorted(scores, key=scores.get, reverse=True)[:2]


def compare(folder, codes):
    for metric in ("AP50", "AP50_95"):
        call("src.detection.compare", "--metric", metric, "--out", folder / f"compare_{metric}",
             *(f"{c}={folder / (c + '.csv')}" for c in codes))


def restore(project, saved, codes):
    """Restore missing local runs when the persisted volume survived a restart."""
    if (saved / "metrics").exists() and not (project / "metrics").exists():
        shutil.copytree(saved / "metrics", project / "metrics")
    for code in codes:
        run = project / code
        previous = saved / code
        if not run.exists() and (previous / "weights/last.pt").is_file():
            shutil.copytree(previous, run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--course", action="store_true", help="Full split, A/B1/B2 only, seed 42")
    p.add_argument("--mode", choices=["full", "sampled", "legacy"], default="full")
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    p.add_argument("--legacy", type=Path, help="Old runs/vindr directory for --mode legacy")
    p.add_argument("--backup", type=Path, required=True, help="Persistent storage outside the run directory")
    p.add_argument("--tag", default="v1")
    p.add_argument("--device", default="0")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repeat-seed", type=int, default=123, help="0 disables repeats")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    course = vars(args).pop("course")
    if course:
        if args.mode != "full":
            p.error("--course requires --mode full")
        args.repeat_seed = 0
        if args.tag == "v1":
            args.tag = "course"
        print("SE374: A -> B1 -> B2 -> compare -> stop (seed 42)", flush=True)
    if not args.tag.replace("-", "").replace("_", "").isalnum() or args.repeat_seed == 42:
        p.error("Use a simple tag and a repeat seed different from 42")
    legacy = args.mode == "legacy"
    if legacy != bool(args.legacy):
        p.error("Use --mode legacy and --legacy together")
    root = ROOT / "runs/suite" / args.tag / args.mode
    backup = args.backup.resolve() / args.tag / args.mode
    if root in backup.parents or backup in root.parents or root == backup:
        p.error("Separate --backup from the working directory")
    df = split_for(args.mode)
    used = df[df.used]
    print(used.split.value_counts(), flush=True)
    inputs = find_inputs(args.raw.resolve())
    inputs["meta_csv"] = inputs["meta_csv"] or BASE / "raw/vindr_1024/train_meta.csv"
    print(inputs, flush=True)
    if not inputs["csv"] or not inputs["images_dir"]:
        p.error("Missing train.csv or PNG directory under --raw")
    ids = set(used.image_id)
    for path in (inputs["csv"], inputs["meta_csv"]):
        if ids - set(pd.read_csv(path).image_id):
            p.error(f"Missing IDs in {path}")
    if ids - {f.stem for f in inputs["images_dir"].glob("*.png")}:
        p.error("Missing input PNG files")
    weights = [ROOT / v[0] for v in PRETRAINED.values()]
    if legacy:
        weights.extend(args.legacy.resolve() / name / "weights/best.pt" for name in NAMES.values())
    for path in weights:
        if not path.is_file():
            p.error(f"Missing {path}")
    import torch
    from ultralytics import YOLO
    from src.bone_suppression.models import load_checkpoint
    from ensemble_boxes import weighted_boxes_fusion  # validate dependency before long jobs
    if args.device.isdigit() and int(args.device) >= torch.cuda.device_count():
        p.error("CUDA device unavailable")
    for path in weights[:2]:
        load_checkpoint(path, "cpu")
    if legacy:
        for path in weights[2:]:
            YOLO(str(path))
    else:
        model = YOLO("yolo11s.pt")
        weights.append(Path(model.ckpt_path).resolve())
    config = dict(vars(args), inputs=inputs, files={str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                  for f in [*weights, inputs["csv"], inputs["meta_csv"], BASE / "vindr_splits.csv"]})
    config.pop("check")
    if course:
        config["experiments"] = list(NAMES)
    for dest in (root, backup):
        pin(dest / "config.json", config)
        df.to_csv(dest / "split.csv", index=False)
    print("Free GB:", round(shutil.disk_usage(root).free / 1e9, 1))
    if args.check:
        return
    if course:
        initial = backup / "initial_weights"
        initial.mkdir(exist_ok=True)
        for weight in weights:
            shutil.copy2(weight, initial / weight.name)

    datasets = {}
    codes = list(NAMES) if legacy or course else ALL
    for seed in ([42, args.repeat_seed] if not legacy and args.repeat_seed else [42]):
        key = "old" if legacy else f"seed{seed}"
        project = root / key
        results = project / "metrics"
        saved = backup / key
        if seed != 42:
            codes = ["A", *top_two({c: root / "seed42" / c for c in ALL})]
            print("Selected by validation mAP50-95:", codes, flush=True)
        restore(project, saved, codes)
        for code in codes:
            run = project / code
            done = saved / (code + ".done")
            out = results / (code + ".csv")
            if done.exists() and out.exists() and (legacy or (run / "results.csv").exists()):
                print("Completed", key, code)
                continue
            if code not in datasets:
                datasets[code] = prepare(code, root, inputs, used, args.device)
            common = ["--data", datasets[code], "--batch", args.batch, "--device", args.device]
            if legacy:
                best = args.legacy.resolve() / NAMES[code] / "weights/best.pt"
            else:
                best = run / "weights/best.pt"
                trained = run / "trained.done"
                if not trained.exists():
                    resume = ["--resume"] if (best.parent / "last.pt").exists() else []
                    call("src.detection.train_yolo", *common, "--project", project, "--name", code,
                         "--epochs", args.epochs, "--workers", args.workers, "--seed", seed,
                         "--no-hsv", "--backup-dir", saved / code, *resume)
                    trained.touch()
                shutil.copytree(run, saved / code, dirs_exist_ok=True)
            call("src.detection.evaluate_yolo", *common, "--weights", best, "--out", out, "--save-json")
            metrics = saved / "metrics"
            metrics.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, metrics / out.name)
            plots = results / "val_plots" / code
            if plots.exists():
                shutil.copytree(plots, metrics / "val_plots" / code, dirs_exist_ok=True)
            done.touch()
        compare(results, codes)
        for table in results.glob("compare_*"):
            shutil.copy2(table, saved / "metrics" / table.name)
    if course:
        print(f"SE374 complete. Results: {backup / 'seed42/metrics'}", flush=True)


if __name__ == "__main__":
    main()
