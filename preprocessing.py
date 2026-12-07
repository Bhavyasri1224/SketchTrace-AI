"""Dataset pairing and image preprocessing utilities for SketchTrace."""
from pathlib import Path
import re
import cv2
import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def normalize_name(filename: str) -> str:
    """Normalize CUFS-style sketch/photo names for pairing."""
    name = Path(filename).stem.lower()
    name = re.sub(r"-sz1$", "", name)
    return name

def create_pairs(data_dir="data"):
    data_dir = Path(data_dir)
    photo_dir = data_dir / "photos"
    sketch_dir = data_dir / "sketches"

    if not photo_dir.exists() or not sketch_dir.exists():
        raise FileNotFoundError(
            "Expected data/photos and data/sketches folders. "
            "Extract the dataset archive into the data folder first."
        )

    photos = {
        normalize_name(f.name): str(f.resolve())
        for f in photo_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    }
    sketches = {
        normalize_name(f.name): str(f.resolve())
        for f in sketch_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    }

    common_ids = sorted(set(photos) & set(sketches))
    pairs = pd.DataFrame([
        {"person_id": person_id,
         "photo_path": photos[person_id],
         "sketch_path": sketches[person_id]}
        for person_id in common_ids
    ])
    pairs.to_csv(data_dir / "pairs.csv", index=False)
    return pairs

def preprocess_pairs(pairs_csv="data/pairs.csv", output_dir="data/processed", image_size=112):
    df = pd.read_csv(pairs_csv)
    output_dir = Path(output_dir)
    photo_out = output_dir / "photos"
    sketch_out = output_dir / "sketches"
    photo_out.mkdir(parents=True, exist_ok=True)
    sketch_out.mkdir(parents=True, exist_ok=True)

    for index, row in df.iterrows():
        photo = cv2.imread(row["photo_path"])
        sketch = cv2.imread(row["sketch_path"])
        if photo is None or sketch is None:
            print(f"Skipping unreadable pair at row {index}")
            continue
        photo = cv2.resize(photo, (image_size, image_size))
        sketch = cv2.resize(sketch, (image_size, image_size))
        cv2.imwrite(str(photo_out / f"{index}.jpg"), photo)
        cv2.imwrite(str(sketch_out / f"{index}.jpg"), sketch)
    print(f"Preprocessed {len(df)} pairs to {image_size}x{image_size}.")
