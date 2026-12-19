import argparse
import csv
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.data import GENRES
from src.metrics import compute_ece


def load_experiment_runs(exp_dir):
    runs = []
    for metrics_path in sorted(exp_dir.glob("fold*_seed*/metrics.json")):
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_run_dir"] = metrics_path.parent
        runs.append(data)
    return runs


def aggregate_experiment(runs):
    seeds = sorted({r["seed"] for r in runs})
    per_seed = {"acc": [], "f1": [], "loss": [], "ece": [], "conf_wrong": [], "per_class_f1": {g: [] for g in GENRES}}
    #усредняем фолды внутри сида
    for s in seeds:
        s_runs = [r for r in runs if r["seed"] == s]
        per_seed["acc"].append(float(np.mean([r["accuracy"] for r in s_runs])))
        per_seed["f1"].append(float(np.mean([r["macro_f1"] for r in s_runs])))
        per_seed["loss"].append(float(np.mean([r["test_loss"] for r in s_runs])))
        per_seed["ece"].append(float(np.mean([r["ece"] for r in s_runs])))
        per_seed["conf_wrong"].append(float(np.mean([r["mean_confidence_wrong"] for r in s_runs])))
        for g in GENRES:
            per_seed["per_class_f1"][g].append(float(np.mean([r["per_class_f1"][g] for r in s_runs])))

    #среднее и разброс сидов
    def ms(vals):
        arr = np.array(vals, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

    #объединяем предсказания
    all_probs, all_y = [], []
    for r in runs:
        npz_path = r["_run_dir"] / "predictions.npz"
        if npz_path.exists():
            d = np.load(npz_path)
            all_probs.append(d["probs"])
            all_y.append(d["y_true"])

    pooled_probs = np.concatenate(all_probs, axis=0) if all_probs else None
    pooled_y = np.concatenate(all_y, axis=0) if all_y else None
    cm_sum = np.sum([np.array(r["confusion_matrix"]) for r in runs], axis=0)
    return {"n_runs": len(runs), "n_seeds": len(seeds), "acc": ms(per_seed["acc"]), "f1": ms(per_seed["f1"]), "loss": ms(per_seed["loss"]), "ece": ms(per_seed["ece"]), "conf_wrong": ms(per_seed["conf_wrong"]), "per_class_f1": {g: ms(per_seed["per_class_f1"][g]) for g in GENRES}, "cm_sum": cm_sum, "pooled_probs": pooled_probs, "pooled_y": pooled_y, "total_time_min": float(sum(r.get("total_time_sec", 0.0) for r in runs) / 60.0)}


def plot_accuracy_bar(agg, out_path):
    #сравнение точностей
    order = [("core_random_full", "Random Full\n(999 tracks)"), ("core_random_clean", "Random Clean\n(947 tracks)"), ("core_sturm_filtered", "Sturm Filtered\n(947 tracks)"), ("specaug_random_full", "Random Full\n+ SpecAugment"), ("specaug_sturm_filtered", "Sturm Filtered\n+ SpecAugment")]
    present = [(k, lbl) for k, lbl in order if k in agg]
    if not present:
        return
    labels = [lbl for _, lbl in present]
    means = [agg[k]["acc"][0] for k, _ in present]
    stds = [agg[k]["acc"][1] for k, _ in present]
    colors = ["#4C72B0", "#64B5CD", "#C44E52", "#55A868", "#DD8452"][: len(present)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, means, yerr=stds, capsize=6, color=colors, edgecolor="black", alpha=0.9)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 1.2, f"{m:.1f}±{s:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("GTZAN ResNet-18: Test Accuracy Across Splits & SpecAugment (3-fold × 3 seeds)")
    ax.set_ylim(0, min(108, max(m + s for m, s in zip(means, stds)) + 10))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_per_class_f1(agg, out_path):
    if "core_random_full" not in agg or "core_sturm_filtered" not in agg:
        return
    rf = agg["core_random_full"]["per_class_f1"]
    sf = agg["core_sturm_filtered"]["per_class_f1"]
    #сорт жанров по падению
    drops = [(g, rf[g][0] - sf[g][0]) for g in GENRES]
    drops.sort(key=lambda x: x[1], reverse=True)
    genres_sorted = [g for g, _ in drops]
    x = np.arange(len(genres_sorted))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - w / 2, [rf[g][0] for g in genres_sorted], w, yerr=[rf[g][1] for g in genres_sorted], capsize=3, label="Random Full", color="#4C72B0")
    ax.bar(x + w / 2, [sf[g][0] for g in genres_sorted], w, yerr=[sf[g][1] for g in genres_sorted], capsize=3, label="Sturm Filtered", color="#C44E52")
    for i, g in enumerate(genres_sorted):
        delta = rf[g][0] - sf[g][0]
        top = max(rf[g][0] + rf[g][1], sf[g][0] + sf[g][1]) + 2.0
        ax.text(i, top, f"Δ={delta:+.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(genres_sorted, rotation=25, ha="right")
    ax.set_ylabel("F1-score (%)")
    ax.set_title("Per-Genre F1-Score: Random Split vs. Sturm Artist-Filtered Split (sorted by Δ)")
    ax.set_ylim(0, 108)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_confusion_matrices(agg, out_path):
    if "core_random_full" not in agg or "core_sturm_filtered" not in agg:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), layout="constrained")
    for ax, (key, title) in zip(axes, [("core_random_full", "Random Full Split (normalized)"), ("core_sturm_filtered", "Sturm Artist-Filtered Split (normalized)")]):
        cm = agg[key]["cm_sum"].astype(np.float64)
        #нормируем матрицу ошибок
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(GENRES)))
        ax.set_yticks(range(len(GENRES)))
        ax.set_xticklabels(GENRES, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticklabels(GENRES, fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(len(GENRES)):
            for j in range(len(GENRES)):
                val = cm_norm[i, j]
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=7.5)
    fig.colorbar(im, ax=axes, shrink=0.84, pad=0.02)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagrams(agg, out_path):
    keys = [("core_random_full", "Random Full Split"), ("core_sturm_filtered", "Sturm Filtered Split")]
    present = [(k, t) for k, t in keys if k in agg and agg[k]["pooled_probs"] is not None]
    if not present:
        return
    fig, axes = plt.subplots(1, len(present), figsize=(6.0 * len(present), 5.0))
    if len(present) == 1:
        axes = [axes]
    for ax, (key, title) in zip(axes, present):
        #диаграмма калибровки ece
        stats = compute_ece(agg[key]["pooled_probs"], agg[key]["pooled_y"], n_bins=15)
        edges = np.array(stats["bin_edges"])
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = edges[1] - edges[0]
        accs = np.array(stats["bin_accs"])
        counts = np.array(stats["bin_counts"])
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        non_empty = counts > 0
        ax.bar(centers[non_empty], accs[non_empty], width=width * 0.9, alpha=0.75, edgecolor="black", color="#4C72B0" if "random" in key else "#C44E52", label="Empirical accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(f"{title}\nPooled ECE = {stats['ece']:.4f} | Mean conf (wrong) = {stats['mean_confidence_wrong']:.3f}")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_learning_curves(results_dir, out_path):
    #средние кривые по эпохам
    pairs = [("core_random_full", "Random Full", "#4C72B0"), ("core_sturm_filtered", "Sturm Filtered", "#C44E52"), ("specaug_random_full", "Random + SpecAug", "#55A868"), ("specaug_sturm_filtered", "Sturm + SpecAug", "#DD8452")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    any_plotted = False
    for exp_name, label, color in pairs:
        exp_dir = results_dir / exp_name
        csv_files = sorted(exp_dir.glob("fold*_seed*/history.csv"))
        if not csv_files:
            continue
        any_plotted = True
        tr_accs = {}
        te_accs = {}
        for cf in csv_files:
            with open(cf, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    ep = int(row["epoch"])
                    tr_accs.setdefault(ep, []).append(float(row["train_acc"]))
                    if row.get("test_acc"):
                        te_accs.setdefault(ep, []).append(float(row["test_acc"]))
        ep_tr = sorted(tr_accs.keys())
        axes[0].plot(ep_tr, [np.mean(tr_accs[e]) for e in ep_tr], label=label, color=color, linewidth=2)
        ep_te = sorted(te_accs.keys())
        axes[1].plot(ep_te, [np.mean(te_accs[e]) for e in ep_te], marker="o", label=label, color=color, linewidth=2)
    if not any_plotted:
        plt.close(fig)
        return

    axes[0].set_title("Mean Train Accuracy vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Accuracy (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Mean Test Accuracy vs. Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    agg = {}
    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name in ("plots", "mlruns"):
            continue
        runs = load_experiment_runs(exp_dir)
        if runs:
            agg[exp_dir.name] = aggregate_experiment(runs)
    if not agg:
        print(f"в папке {results_dir} нет готовых прогонов")
        return
    #собираем таблицы для удобства
    md_lines = ["# Experiment Summary Tables", "", "## 1. Main Comparison (3-fold CV averaged per seed, reported as mean ± std across 3 seeds)", "", "| Experiment | Runs | Test Accuracy (%) | Macro F1 (%) | Test Loss | ECE ↓ | Mean Conf (Wrong) | GPU Time (min) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, d in agg.items():
        md_lines.append(f"| `{name}` | {d['n_runs']} | {d['acc'][0]:.2f} ± {d['acc'][1]:.2f} | {d['f1'][0]:.2f} ± {d['f1'][1]:.2f} | {d['loss'][0]:.4f} ± {d['loss'][1]:.4f} | {d['ece'][0]:.4f} ± {d['ece'][1]:.4f} | {d['conf_wrong'][0]:.3f} ± {d['conf_wrong'][1]:.3f} | {d['total_time_min']:.1f} |")
    if "core_random_full" in agg and "core_sturm_filtered" in agg:
        delta_core = agg["core_random_full"]["acc"][0] - agg["core_sturm_filtered"]["acc"][0]
        md_lines.extend(["", f"**Core Δ (Random Full − Sturm Filtered):** `{delta_core:+.2f}` percentage points."])
        #декомпозиция утечки и дубликатов
        if "core_random_clean" in agg:
            delta_fault = agg["core_random_full"]["acc"][0] - agg["core_random_clean"]["acc"][0]
            delta_artist = agg["core_random_clean"]["acc"][0] - agg["core_sturm_filtered"]["acc"][0]
            md_lines.append(f"**Decomposition:** Fault/duplicate removal = `{delta_fault:+.2f}` pp; Pure artist/album leakage = `{delta_artist:+.2f}` pp.")
    if "specaug_random_full" in agg and "specaug_sturm_filtered" in agg:
        delta_sa = agg["specaug_random_full"]["acc"][0] - agg["specaug_sturm_filtered"]["acc"][0]
        md_lines.append(f"**SpecAugment Δ (Random Full + SA − Sturm Filtered + SA):** `{delta_sa:+.2f}` percentage points.")
    if "core_random_full" in agg and "core_sturm_filtered" in agg:
        md_lines.extend(["", "## 2. Per-Class F1 Drop (H1: Random Full vs. Sturm Filtered)", "", "| Genre | Random Full F1 (%) | Sturm Filtered F1 (%) | Δ F1 (pp) |", "|---|---:|---:|---:|"])
        rf = agg["core_random_full"]["per_class_f1"]
        sf = agg["core_sturm_filtered"]["per_class_f1"]
        rows = [(g, rf[g], sf[g], rf[g][0] - sf[g][0]) for g in GENRES]
        rows.sort(key=lambda r: r[3], reverse=True)
        for g, r_val, s_val, delta in rows:
            md_lines.append(f"| {g} | {r_val[0]:.2f} ± {r_val[1]:.2f} | {s_val[0]:.2f} ± {s_val[1]:.2f} | {delta:+.2f} |")
    summary_md = "\n".join(md_lines) + "\n"
    summary_path = results_dir / "summary_tables.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    print(summary_md)
    plot_accuracy_bar(agg, plots_dir / "accuracy_comparison.png")
    plot_per_class_f1(agg, plots_dir / "per_class_f1_drop.png")
    plot_confusion_matrices(agg, plots_dir / "confusion_matrices.png")
    plot_reliability_diagrams(agg, plots_dir / "reliability_diagrams.png")
    plot_learning_curves(results_dir, plots_dir / "learning_curves.png")
    print(f"сохранили графики в {plots_dir} и таблицы в {summary_path}")


if __name__ == "__main__":
    main()
