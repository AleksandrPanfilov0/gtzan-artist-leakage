import argparse
import csv
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.data import CachedGTZANDataset, load_mel_cache
from src.metrics import compute_classification_metrics
from src.model import SpecAugment, build_resnet18
from src.splits import build_folds
from src.utils import get_env_info, load_config, save_json, set_seed

try:
    import mlflow
except ImportError:
    mlflow = None


def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs = []
    all_labels = []
    all_tids = []
    #оценка без градиентов
    with torch.no_grad():
        for x, y, tids in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            #логиты в вероятности
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            total_loss += loss.item() * x.size(0)
            total_n += x.size(0)
            all_probs.append(probs)
            all_labels.append(y.cpu().numpy())
            all_tids.extend(list(tids))
    avg_loss = total_loss / max(total_n, 1)
    return avg_loss, np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0), all_tids


def train_single_run(cfg, fold_idx, seed, train_ids, test_ids, mel_cache, run_dir, device, use_mlflow):
    set_seed(seed, deterministic=False)
    train_cfg = cfg["training"]
    aug_cfg = cfg["augmentation"]
    model_cfg = cfg["model"]
    train_ds = CachedGTZANDataset(train_ids, mel_cache)
    test_ds = CachedGTZANDataset(test_ids, mel_cache)
    #фикс перемешивание батчей
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"), generator=g)
    test_loader = DataLoader(test_ds, batch_size=train_cfg["batch_size"], shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    model = build_resnet18(num_classes=model_cfg["num_classes"], pretrained=model_cfg.get("pretrained", False)).to(device)
    spec_aug = None
    if aug_cfg.get("spec_augment", False):
        spec_aug = SpecAugment(freq_mask_param=aug_cfg["freq_mask_param"], time_mask_param=aug_cfg["time_mask_param"], n_freq_masks=aug_cfg.get("n_freq_masks", 2), n_time_masks=aug_cfg.get("n_time_masks", 2)).to(device)
    #оптимизатор + косинусный lr
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    epochs = int(train_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=train_cfg.get("eta_min", 1e-5)) if train_cfg.get("scheduler", "none") == "cosine" else None
    use_amp = bool(train_cfg.get("use_amp", True)) and (device.type == "cuda")
    #скейлер только cuda
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    history = []
    final_eval = None
    final_metrics = None
    t_start = time.time()
    #логируем параметры mlflow
    mlflow_ctx = None
    if use_mlflow and mlflow is not None:
        mlflow_ctx = mlflow.start_run(run_name=f"{cfg['experiment_name']}_f{fold_idx}_s{seed}")
        mlflow.log_params({"experiment_name": cfg["experiment_name"], "split_type": cfg["split_type"], "fold": fold_idx, "seed": seed, "epochs": epochs, "batch_size": train_cfg["batch_size"], "lr": train_cfg["lr"], "weight_decay": train_cfg["weight_decay"], "scheduler": train_cfg.get("scheduler", "none"), "spec_augment": aug_cfg.get("spec_augment", False), "pretrained": model_cfg.get("pretrained", False), "n_train": len(train_ds), "n_test": len(test_ds)})

    try:
        #обуч эпох
        for epoch in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            tr_loss_sum = 0.0
            tr_correct = 0
            tr_total = 0
            for x, y, _ in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                #аугментация на gpu
                if spec_aug is not None:
                    x = spec_aug(x)
                optimizer.zero_grad(set_to_none=True)
                #шаг оптимизации amp
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                tr_loss_sum += loss.item() * x.size(0)
                tr_correct += (logits.argmax(dim=1) == y).sum().item()
                tr_total += x.size(0)
            if scheduler is not None:
                scheduler.step()
            train_loss = tr_loss_sum / max(tr_total, 1)
            train_acc = 100.0 * tr_correct / max(tr_total, 1)
            ep_time = time.time() - ep_t0
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": train_loss, "train_acc": train_acc, "epoch_time_sec": ep_time}
            #без early stopping
            if epoch % 5 == 0 or epoch == epochs or epoch == 1:
                te_loss, probs, y_true, tids = evaluate(model, test_loader, criterion, device, use_amp)
                te_metrics = compute_classification_metrics(probs, y_true, n_bins=15)
                row["test_loss"] = te_loss
                row["test_acc"] = te_metrics["accuracy"]
                row["test_macro_f1"] = te_metrics["macro_f1"]
                row["test_ece"] = te_metrics["ece"]
                if epoch == epochs:
                    final_eval = (te_loss, probs, y_true, tids)
                    final_metrics = te_metrics
                print(f"{cfg['experiment_name']} f{fold_idx} s{seed} эп {epoch:02d}/{epochs} ({ep_time:.1f} сек) tr_loss:{train_loss:.4f} tr_acc:{train_acc:.1f}% te_loss:{te_loss:.4f} te_acc:{te_metrics['accuracy']:.2f}% ece:{te_metrics['ece']:.4f}")
            history.append(row)
            if use_mlflow and mlflow is not None:
                log_dict = {"train_loss": train_loss, "train_acc": train_acc}
                if "test_loss" in row:
                    log_dict.update({"test_loss": row["test_loss"], "test_acc": row["test_acc"], "test_macro_f1": row["test_macro_f1"], "test_ece": row["test_ece"]})
                mlflow.log_metrics(log_dict, step=epoch)

        total_time = time.time() - t_start
        #финальный прогон
        if final_eval is None or final_metrics is None:
            final_eval = evaluate(model, test_loader, criterion, device, use_amp)
            final_metrics = compute_classification_metrics(final_eval[1], final_eval[2], n_bins=15)
        final_test_loss, final_probs, final_y_true, final_tids = final_eval
        final_metrics.update({"experiment_name": cfg["experiment_name"], "split_type": cfg["split_type"], "fold": fold_idx, "seed": seed, "n_train": len(train_ds), "n_test": len(test_ds), "train_loss_final": history[-1]["train_loss"], "train_acc_final": history[-1]["train_acc"], "test_loss": final_test_loss, "total_time_sec": total_time, "env": get_env_info()})

        #метрики и предсказания
        run_dir.mkdir(parents=True, exist_ok=True)
        save_json(final_metrics, run_dir / "metrics.json")
        np.savez_compressed(run_dir / "predictions.npz", probs=final_probs.astype(np.float32), y_true=final_y_true.astype(np.int64), track_ids=np.array(final_tids))
        with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "lr", "train_loss", "train_acc", "epoch_time_sec", "test_loss", "test_acc", "test_macro_f1", "test_ece"])
            writer.writeheader()
            writer.writerows(history)
        if use_mlflow and mlflow is not None:
            mlflow.log_metrics({"final_test_acc": final_metrics["accuracy"], "final_test_macro_f1": final_metrics["macro_f1"], "final_test_loss": final_test_loss, "final_test_ece": final_metrics["ece"], "total_time_sec": total_time})
            mlflow.log_artifact(str(run_dir / "metrics.json"))
            mlflow.log_artifact(str(run_dir / "history.csv"))
        return final_metrics
    finally:
        if mlflow_ctx is not None:
            mlflow.end_run()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--no_skip", action="store_true")
    parser.add_argument("--no_mlflow", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_dir = Path(args.data_dir)
    cache_path = data_dir / "gtzan_mel_fp16.pt"
    sturm_dir = data_dir / "sturm_splits"
    out_root = Path(args.output_dir)
    exp_dir = out_root / cfg["experiment_name"]
    exp_dir.mkdir(parents=True, exist_ok=True)

    if not cache_path.exists():
        raise FileNotFoundError(f"mel cache not found at {cache_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_info = get_env_info()
    print(f"окружение: {env_info}")
    print(f"загружаем кэш из {cache_path}")
    mel_cache = load_mel_cache(cache_path)
    available_labels = {tid: label for tid, (_, label) in mel_cache.items()}
    #строим три фолда
    folds = build_folds(split_type=cfg["split_type"], available_labels=available_labels, sturm_dir=sturm_dir, split_seed=cfg.get("split_seed", 42))
    #локальный трекер mlflow
    use_mlflow = (not args.no_mlflow) and (mlflow is not None)
    if use_mlflow:
        mlflow_db = (out_root / "mlflow.db").resolve()
        mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.as_posix()}")
        mlflow.set_experiment(cfg["experiment_name"])
        print(f"mlflow пишет в {mlflow_db}")

    all_run_metrics = []
    for seed in cfg["seeds"]:
        for fold_idx in cfg["folds"]:
            run_dir = exp_dir / f"fold{fold_idx}_seed{seed}"
            metrics_file = run_dir / "metrics.json"
            #пропуск готовых прогонов
            if metrics_file.exists() and not args.no_skip:
                print(f"пропускаем готовый {metrics_file}")
                with open(metrics_file, "r", encoding="utf-8") as f:
                    all_run_metrics.append(json.load(f))
                continue
            train_ids, test_ids = folds[fold_idx]
            print(f"запуск {cfg['experiment_name']} фолд {fold_idx} сид {seed} (train:{len(train_ids)}, test:{len(test_ids)})")
            m = train_single_run(cfg=cfg, fold_idx=fold_idx, seed=seed, train_ids=train_ids, test_ids=test_ids, mel_cache=mel_cache, run_dir=run_dir, device=device, use_mlflow=use_mlflow)
            all_run_metrics.append(m)

    #среднее фолдов сида
    per_seed_acc = []
    per_seed_f1 = []
    per_seed_ece = []
    per_seed_loss = []
    for seed in cfg["seeds"]:
        seed_runs = [r for r in all_run_metrics if r["seed"] == seed]
        if not seed_runs:
            continue
        per_seed_acc.append(float(np.mean([r["accuracy"] for r in seed_runs])))
        per_seed_f1.append(float(np.mean([r["macro_f1"] for r in seed_runs])))
        per_seed_ece.append(float(np.mean([r["ece"] for r in seed_runs])))
        per_seed_loss.append(float(np.mean([r["test_loss"] for r in seed_runs])))

    #итоги по трём сидам
    summary = {"experiment_name": cfg["experiment_name"], "split_type": cfg["split_type"], "n_runs": len(all_run_metrics), "seeds": cfg["seeds"], "folds": cfg["folds"], "per_seed_accuracy": per_seed_acc, "accuracy_mean": float(np.mean(per_seed_acc)), "accuracy_std": float(np.std(per_seed_acc, ddof=1)) if len(per_seed_acc) > 1 else 0.0, "macro_f1_mean": float(np.mean(per_seed_f1)), "macro_f1_std": float(np.std(per_seed_f1, ddof=1)) if len(per_seed_f1) > 1 else 0.0, "ece_mean": float(np.mean(per_seed_ece)), "ece_std": float(np.std(per_seed_ece, ddof=1)) if len(per_seed_ece) > 1 else 0.0, "test_loss_mean": float(np.mean(per_seed_loss)), "test_loss_std": float(np.std(per_seed_loss, ddof=1)) if len(per_seed_loss) > 1 else 0.0, "total_gpu_time_sec": float(sum(r.get("total_time_sec", 0.0) for r in all_run_metrics)), "env": env_info}
    save_json(summary, exp_dir / "summary.json")
    print(f"итого {cfg['experiment_name']}: acc {summary['accuracy_mean']:.2f}±{summary['accuracy_std']:.2f}%, f1 {summary['macro_f1_mean']:.2f}±{summary['macro_f1_std']:.2f}%, ece {summary['ece_mean']:.4f}±{summary['ece_std']:.4f}, время {summary['total_gpu_time_sec']/60:.1f} мин")


if __name__ == "__main__":
    main()
