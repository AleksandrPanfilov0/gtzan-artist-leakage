import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from src.data import GENRES


def compute_ece(probs, y_true, n_bins=15):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    #разобъем на корзины
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs = []
    bin_confs = []
    bin_counts = []
    n = len(y_true)
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= low) & (confidences <= high) if i == 0 else (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        bin_counts.append(count)
        if count > 0:
            avg_acc = float(accuracies[mask].mean())
            avg_conf = float(confidences[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
            bin_accs.append(avg_acc)
            bin_confs.append(avg_conf)
        else:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
    #уверенность на ошибках
    mean_conf_wrong = float(confidences[accuracies == 0].mean()) if (accuracies == 0).any() else 0.0
    mean_conf_correct = float(confidences[accuracies == 1].mean()) if (accuracies == 1).any() else 0.0
    return {"ece": float(ece), "n_bins": n_bins, "bin_edges": bin_edges.tolist(), "bin_accs": bin_accs, "bin_confs": bin_confs, "bin_counts": bin_counts, "mean_confidence": float(confidences.mean()), "mean_confidence_wrong": mean_conf_wrong, "mean_confidence_correct": mean_conf_correct}


def compute_classification_metrics(probs, y_true, n_bins=15):
    #точность, f1, матрица
    y_pred = probs.argmax(axis=1)
    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0)
    per_class_f1_arr = f1_score(y_true, y_pred, labels=list(range(len(GENRES))), average=None, zero_division=0)
    per_class_f1 = {genre: float(score * 100.0) for genre, score in zip(GENRES, per_class_f1_arr)}
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(GENRES)))).tolist()
    ece_stats = compute_ece(probs, y_true, n_bins=n_bins)
    return {"accuracy": acc, "macro_f1": macro_f1, "per_class_f1": per_class_f1, "confusion_matrix": cm, **ece_stats}
