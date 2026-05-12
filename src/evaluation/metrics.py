from typing import List
import numpy as np


def mean_reciprocal_rank(ground_truth: List[str], predictions: List[List[str]], k: int = 5) -> float:
    reciprocal_ranks = []

    for true_id, pred_list in zip(ground_truth, predictions):
        true_id_norm = str(true_id).strip()
        rank = k + 1
        for i, pred_id in enumerate(pred_list[:k], 1):
            if str(pred_id).strip() == true_id_norm:
                rank = i
                break

        if rank <= k:
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
