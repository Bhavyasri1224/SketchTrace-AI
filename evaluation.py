"""Preliminary Rank-k evaluation for paired sketch/photo retrieval."""
import numpy as np

def evaluate_rank_k(sketch_embeddings, photo_embeddings, valid_pairs=None):
    if len(sketch_embeddings) != len(photo_embeddings):
        raise ValueError("Sketch and photo embedding arrays must have equal lengths.")
    similarity = np.dot(sketch_embeddings, photo_embeddings.T)
    ranks = []
    for query_index, scores in enumerate(similarity):
        ranking = np.argsort(scores)[::-1]
        correct_rank = int(np.where(ranking == query_index)[0][0]) + 1
        ranks.append(correct_rank)
    ranks = np.asarray(ranks)
    metrics = {
        "total_evaluated": len(ranks),
        "rank1_percent": float(np.mean(ranks <= 1) * 100),
        "rank5_percent": float(np.mean(ranks <= 5) * 100),
        "rank10_percent": float(np.mean(ranks <= 10) * 100),
    }
    print("Preliminary retrieval evaluation")
    print("--------------------------------")
    print("Total evaluated pairs:", metrics["total_evaluated"])
    print(f"Rank-1 Accuracy: {metrics['rank1_percent']:.2f}%")
    print(f"Rank-5 Accuracy: {metrics['rank5_percent']:.2f}%")
    print(f"Rank-10 Accuracy: {metrics['rank10_percent']:.2f}%")
    return metrics, ranks
