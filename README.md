# SketchTrace AI — Sketch-to-Photo Retrieval

SketchTrace is a prototype that accepts a facial sketch and retrieves the top five visually similar photographs from a paired photo gallery. It uses InsightFace (`buffalo_l`) embeddings and cosine similarity, with a Gradio interface.

## Workflow

1. Prepare paired photo and sketch images.
2. Normalize filenames and create `data/pairs.csv`.
3. Resize copies to 112×112 for preprocessing.
4. Detect faces in the original images using InsightFace.
5. Extract 512-dimensional normalized embeddings.
6. Compare a query sketch embedding with the photo embedding gallery using cosine similarity.
7. Rank candidates and display the top five in Gradio.

## Preliminary results

On the current paired set of 100 samples, the notebook reported:

| Metric | Result |
||---|---:|
| Rank-1 | 97.00% |
| Rank-5 | 100.00% |
| Rank-10 | 100.00% |

**Evaluation caveat:** These are preliminary results evaluated on this current paired set, where candidate gallery identities are drawn from the same set. This is not an identity-separated held-out evaluation and should not be presented as validated real-world or forensic-grade performance. Similarity scores are retrieval scores, not proof of identity.

## Repository layout

```text
SketchTrace-AI/
├── app.py
├── model.py
├── preprocessing.py
├── evaluation.py
├── SketchTrace.ipynb
├── requirements.txt
├── README.md
├── .gitignore
└── assets/
    └── interface_demo.png
```

The dataset and generated embedding file are intentionally excluded from Git using `.gitignore`. Ensure you have permission to use and share your dataset. For a public repository, do not upload private or restricted dataset content.

## Setup

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Place your data in this structure:

```text
data/
├── photos/
└── sketches/
```

Create the pair manifest and preprocess:

```bash
python -c "from preprocessing import create_pairs, preprocess_pairs; p=create_pairs('data'); print('Pairs:', len(p)); preprocess_pairs('data/pairs.csv')"
```

Extract embeddings and evaluate from the notebook (`SketchTrace.ipynb`) or by using the functions in `model.py` and `evaluation.py`.

Launch the interface after `data/pairs.csv` and `data/face_embeddings.npz` exist:

```bash
python app.py
```

## Responsible use

Sketch-to-photo matching can be inaccurate, particularly across sketch styles, image quality, demographic variation, or unfamiliar identities. This prototype is for educational/research demonstration. It must not be used to make decisions about a person or to assert identity without independent validation and appropriate safeguards.
