"""
Build the YOLO training set from xView3 GRD scenes.

Each scene under data/raw/scenes/{train,validate}/*.SAFE is calibrated (SceneCalibrator),
tiled 640 px with 512 stride, and written as 3-channel [VV, VH, VV-VH] PNGs with
YOLO-format labels (class 0 = vessel; boxes synthesized from vessel_length_m via box_side).
All vessel-bearing tiles are kept plus ~10% of empty tiles as negatives, sampled with a
fixed seed so the dataset is reproducible.

    python scripts/make_chips.py [--neg-frac 0.1] [--seed 0]
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from calibration import SceneCalibrator, box_side

ROOT = Path(__file__).resolve().parents[1]
CHIP, STRIDE = 640, 512


def load_labels():
    m = pd.read_csv(ROOT / "data/labels/ESA_xView3_sceneName_mapping.csv",
                    usecols=["ESA_SCENENAME", "XVIEW3_SCENENAME"]).drop_duplicates()
    esa_to_xv = dict(zip(m.ESA_SCENENAME, m.XVIEW3_SCENENAME))      # folder name -> xView3 id
    lab = pd.read_csv(ROOT / "data/labels/GRD_train.csv",
                      usecols=["scene_id", "detect_scene_row", "detect_scene_column",
                               "vessel_length_m", "is_vessel"])
    return esa_to_xv, lab[lab.is_vessel == True]                    # noqa: E712 (NaN-safe)


def chip_scene(scene_dir, split, esa_to_xv, labels, rng, neg_frac):
    xv_id = esa_to_xv[scene_dir.name.removesuffix(".SAFE")]
    ves = labels[labels.scene_id == xv_id]
    img_dir = ROOT / "data/chips/images" / split
    lbl_dir = ROOT / "data/chips/labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with SceneCalibrator(scene_dir) as cal:
        for r0, c0 in product(range(0, cal.height - CHIP + 1, STRIDE),
                              range(0, cal.width - CHIP + 1, STRIDE)):
            inside = ves[(ves.detect_scene_row >= r0) & (ves.detect_scene_row < r0 + CHIP) &
                         (ves.detect_scene_column >= c0) & (ves.detect_scene_column < c0 + CHIP)]
            if inside.empty and rng.random() > neg_frac:
                continue
            chip = cal.chip(r0, c0, CHIP, CHIP)
            if (chip == 0).mean() > 0.5:
                continue
            stem = f"{xv_id}_{r0}_{c0}"
            Image.fromarray((chip * 255).astype("uint8")).save(img_dir / f"{stem}.png")
            with open(lbl_dir / f"{stem}.txt", "w") as f:
                for d in inside.itertuples():
                    s = box_side(d.vessel_length_m) / CHIP
                    f.write(f"0 {(d.detect_scene_column - c0) / CHIP:.6f} "
                            f"{(d.detect_scene_row - r0) / CHIP:.6f} {s:.6f} {s:.6f}\n")
            n += 1
    print(f"{split}/{scene_dir.name}: {n} chips")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--neg-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    esa_to_xv, labels = load_labels()
    rng = np.random.default_rng(args.seed)
    for split in ("train", "validate"):
        for d in sorted((ROOT / "data/raw/scenes" / split).iterdir()):
            if d.is_dir():
                chip_scene(d, split, esa_to_xv, labels, rng, args.neg_frac)


if __name__ == "__main__":
    main()
