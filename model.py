"""InsightFace embedding extraction and sketch-to-photo retrieval."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from insightface.app import FaceAnalysis

def load_face_model(det_size=(640, 640)):
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=det_size)
    return app

def largest_face(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

def extract_embeddings(app, pairs_csv="data/pairs.csv", output_path="data/face_embeddings.npz"):
    df = pd.read_csv(pairs_csv)
    photo_embeddings, sketch_embeddings, valid_pairs = [], [], []

    for index, row in tqdm(df.iterrows(), total=len(df), desc="Extracting embeddings"):
        photo = cv2.imread(row["photo_path"])
        sketch = cv2.imread(row["sketch_path"])
        if photo is None or sketch is None:
            continue

        photo_face = largest_face(app.get(photo))
        sketch_face = largest_face(app.get(sketch))
        if photo_face is None or sketch_face is None:
            continue

        photo_embeddings.append(photo_face.normed_embedding)
        sketch_embeddings.append(sketch_face.normed_embedding)
        valid_pairs.append(index)

    photo_embeddings = np.asarray(photo_embeddings)
    sketch_embeddings = np.asarray(sketch_embeddings)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path,
             photo_embeddings=photo_embeddings,
             sketch_embeddings=sketch_embeddings,
             valid_pairs=np.asarray(valid_pairs, dtype=int))
    print("Photo embeddings:", photo_embeddings.shape)
    print("Sketch embeddings:", sketch_embeddings.shape)
    print("Valid pairs:", len(valid_pairs))
    return photo_embeddings, sketch_embeddings, np.asarray(valid_pairs, dtype=int)

def retrieve_top_k(app, sketch_image_rgb, photo_embeddings, k=5):
    """Return (candidate embedding indices, cosine similarity scores)."""
    if sketch_image_rgb is None:
        return [], []
    sketch_bgr = cv2.cvtColor(sketch_image_rgb, cv2.COLOR_RGB2BGR)
    face = largest_face(app.get(sketch_bgr))
    if face is None:
        return [], []
    query = face.normed_embedding
    # InsightFace normed embeddings are unit vectors, so dot product is cosine similarity.
    scores = np.dot(photo_embeddings, query)
    indices = np.argsort(scores)[::-1][:k]
    return indices, scores[indices]
