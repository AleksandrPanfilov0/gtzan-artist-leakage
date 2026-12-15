from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from src.data import CORRUPTED_TRACKS, TRACK_PATTERN, track_id_str

def parse_sturm_file(split_file):
    #парсим списки штурма
    track_ids = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            m = TRACK_PATTERN.search(line)
            if not m:
                continue
            genre, num = m.group(1).lower(), m.group(2)
            if (genre, num) in CORRUPTED_TRACKS:
                continue
            track_ids.append(track_id_str(genre, num))
    return track_ids


def get_sturm_folds(sturm_dir):
    sturm_dir = Path(sturm_dir)
    folds = {}
    for fold_idx in (1, 2, 3):
        train_ids = parse_sturm_file(sturm_dir / f"f{fold_idx}_train.txt")
        test_ids = parse_sturm_file(sturm_dir / f"f{fold_idx}_evaluate.txt")
        folds[fold_idx] = (train_ids, test_ids)
    return folds


def get_sturm_clean_universe(sturm_dir):
    #объединяем чистые треки
    folds = get_sturm_folds(sturm_dir)
    universe = set()
    for tr, te in folds.values():
        universe.update(tr)
        universe.update(te)
    return sorted(universe)


def get_random_stratified_folds(track_ids, labels, n_splits=3, split_seed=42):
    sorted_ids = sorted(track_ids)
    y = np.array([labels[tid] for tid in sorted_ids])
    #стратификация по жанрам
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    folds = {}
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(sorted_ids, y), start=1):
        folds[fold_idx] = ([sorted_ids[i] for i in train_idx], [sorted_ids[i] for i in test_idx])
    return folds


def build_folds(split_type, available_labels, sturm_dir, split_seed=42):
    if split_type == "sturm_filtered":
        raw_folds = get_sturm_folds(sturm_dir)
        folds = {k: ([t for t in tr if t in available_labels], [t for t in te if t in available_labels]) for k, (tr, te) in raw_folds.items()}
    elif split_type == "random_full":
        folds = get_random_stratified_folds(list(available_labels.keys()), available_labels, n_splits=3, split_seed=split_seed)
    elif split_type == "random_clean":
        clean_ids = [t for t in get_sturm_clean_universe(sturm_dir) if t in available_labels]
        folds = get_random_stratified_folds(clean_ids, available_labels, n_splits=3, split_seed=split_seed)
    else:
        raise ValueError(f"unknown split_type: {split_type}")
    #проверка отсутствия утечки
    for fold_idx, (tr, te) in folds.items():
        assert set(tr).isdisjoint(set(te)), f"leakage in fold {fold_idx}"
    return folds
