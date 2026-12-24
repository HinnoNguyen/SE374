"""CPU integration check on generated images. Run with python -m scripts.check_suite."""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scripts.run_suite import ALL, call, find_inputs, prepare, split_for, top_two
from scripts.smoke_test import make_vindr


def main():
    full = split_for("full")
    sampled = split_for("sampled")
    legacy = split_for("legacy")
    assert full.used.all() and sampled.used.sum() == 7754
    assert legacy.used.sum() == 2250
    assert full.split.equals(sampled.split) and full.image_id.equals(legacy.image_id)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        raw = root / "raw"
        make_vindr(raw, 8, 128, np.random.default_rng(0))
        inputs = find_inputs(raw)
        df = pd.read_csv(inputs["meta_csv"])[["image_id"]]
        df["split"] = ["train"] * 4 + ["val"] * 2 + ["test"] * 2
        df["used"] = True
        df.to_csv(root / "split.csv", index=False)
        for code in ALL:
            data = prepare(code, root, inputs, df, "cpu")
            assert len(list((data.parent / "labels").rglob("*.txt"))) == 8
            if code.startswith("C"):
                def image(folder):
                    return cv2.imread(str(root / "datasets" / folder / "images/test/img0007.png"))
                fused = image(code)
                assert np.array_equal(fused[:, :, 0], image("A")[:, :, 0])
                assert np.array_equal(fused[:, :, 1], image({"C0": "A", "C1": "B1", "C2": "B2"}[code])[:, :, 0])
        args = ["--data", data, "--device", "cpu", "--imgsz", "128", "--batch", "2"]
        call("src.detection.train_yolo", *args, "--model", "yolo11n.yaml", "--project", root,
             "--name", "tiny", "--epochs", "1", "--workers", "0", "--no-hsv",
             "--backup-dir", root / "backup")
        for name in ("best.pt", "last.pt"):
            assert (root / "backup/weights" / name).is_file()
        call("src.detection.evaluate_yolo", *args, "--weights", root / "tiny/weights/best.pt",
             "--out", root / "test.csv", "--save-json")
        assert "ALL" in pd.read_csv(root / "test.csv")["class"].values
        assert top_two({"A": root, "C2": root / "tiny"}) == ["C2"]
    print("Suite smoke test passed")


if __name__ == "__main__":
    main()
