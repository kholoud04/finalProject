import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

TARGET_CLASSES = {
    "person": 0,
    "car": 1,
    "truck": 2,
    "bus": 3,
    "motorcycle": 4,
    "bicycle": 5,
}


def coco_to_yolo_box(bbox, img_w, img_h):
    x_min, y_min, w, h = bbox  #left  up 
    x_max = x_min + w          #right down
    y_max = y_min + h          #right down
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(img_w, x_max)
    y_max = min(img_h, y_max)
    w = x_max - x_min
    h = y_max - y_min
    if w <= 0 or h <= 0:
        return None
    x_center = (x_min + w / 2.0) / img_w
    y_center = (y_min + h / 2.0) / img_h
    norm_w = w / img_w
    norm_h = h / img_h
    return x_center, y_center, norm_w, norm_h


def convert_and_split(coco_json_path, raw_images_dir, out_dir, max_images=2500, seed=42):
    random.seed(seed)  #same split for data without random
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
                            #It builds a dictionary that maps the index of
                            #  each category in COCO to its new index in 
                            # TARGET_CLASSES, for the requested categories only.
    cat_id_to_target = {}
    for cat in coco["categories"]:
        name = cat["name"].lower().strip()
        if name in TARGET_CLASSES:
            cat_id_to_target[cat["id"]] = TARGET_CLASSES[name]




    images_map = {img["id"]: img for img in coco["images"]}
    anns_by_img = defaultdict(list)
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        if ann["category_id"] in cat_id_to_target and ann["bbox"][2] > 0 and ann["bbox"][3] > 0:
            anns_by_img[ann["image_id"]].append(ann)

    raw_imgs_path = Path(raw_images_dir)
    valid_images = [
        img
        for img_id, img in images_map.items()
        if len(anns_by_img[img_id]) > 0 and (raw_imgs_path / img["file_name"]).exists()
    ]

    random.shuffle(valid_images)
    selected_images = valid_images[:max_images]

    seq_to_images = defaultdict(list)
    for img in selected_images:
        seq_to_images[str(img["id"])].append(img)
    sequences = list(seq_to_images.keys())
    random.shuffle(sequences)

    n_total = len(sequences)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    split_seqs = {
        "train": set(sequences[:n_train]),
        "val": set(sequences[n_train : n_train + n_val]),
        "test": set(sequences[n_train + n_val :]),
    }                #Selecting images, assembling them, and splitting them into train, val, and test sets

    out_path = Path(out_dir)
    for split in ["train", "val", "test"]:
        (out_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest = {"train": [], "val": [], "test": []}

    for split, seq_set in split_seqs.items():
        for seq in seq_set:
            for img in seq_to_images[seq]:
                src_img = raw_imgs_path / img["file_name"]
                dst_img = out_path / "images" / split / src_img.name
                dst_lbl = out_path / "labels" / split / f"{src_img.stem}.txt"
                shutil.copy2(src_img, dst_img)

                lines = []
                for ann in anns_by_img[img["id"]]:
                    cls_id = cat_id_to_target[ann["category_id"]]
                    box = coco_to_yolo_box(ann["bbox"], img["width"], img["height"])
                    if box is None:
                        continue
                    xc, yc, nw, nh = box
                    lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")


                dst_lbl.write_text("\n".join(lines), encoding="utf-8")
                manifest[split].append({"file": src_img.name, "sequence": seq})

    (out_path / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done! Processed {len(selected_images)} images into {out_dir}")  #Create YOLO folders, copy images, write .txt files, and log


if __name__ == "__main__":
    convert_and_split(
        coco_json_path="datasets/raw/annotations/instances_val2017.json",
        raw_images_dir="datasets/raw/images",
        out_dir="datasets/processed",
        max_images=2500,
    )