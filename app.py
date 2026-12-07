"""Gradio demo for SketchTrace AI."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import gradio as gr
from model import load_face_model, retrieve_top_k

DATA_DIR = Path("data")
pairs = pd.read_csv(DATA_DIR / "pairs.csv")
saved = np.load(DATA_DIR / "face_embeddings.npz")
photo_embeddings = saved["photo_embeddings"]
valid_pairs = saved["valid_pairs"].astype(int)
app_model = load_face_model()

def search_sketch(sketch_image):
    if sketch_image is None:
        return [], "Please upload a facial sketch."
    indices, scores = retrieve_top_k(app_model, sketch_image, photo_embeddings, k=5)
    if len(indices) == 0:
        return [], "No face detected in the uploaded sketch."

    gallery_items = []
    for rank, (candidate_index, score) in enumerate(zip(indices, scores), start=1):
        source_pair_index = int(valid_pairs[candidate_index])
        photo_path = pairs.iloc[source_pair_index]["photo_path"]
        photo = Image.open(photo_path).convert("RGB").copy()
        gallery_items.append((photo, f"Rank {rank} | Similarity: {float(score):.3f}"))
    return gallery_items, "Search completed. Similarity is a retrieval score, not proof of identity."

with gr.Blocks(title="SketchTrace AI") as demo:
    gr.Markdown("# 🔍 SketchTrace AI")
    gr.Markdown("### AI-powered sketch-to-photo retrieval")
    gr.Markdown("Upload a facial sketch to retrieve the five most similar photographs from the indexed dataset.")
    sketch_input = gr.Image(label="Upload Facial Sketch", type="numpy")
    search_button = gr.Button("Find Matching Photos", variant="primary")
    status = gr.Textbox(label="Status", interactive=False)
    gallery = gr.Gallery(label="Top 5 Matching Photos", columns=5, height="auto", object_fit="contain")
    search_button.click(search_sketch, inputs=sketch_input, outputs=[gallery, status])

if __name__ == "__main__":
    demo.launch()
