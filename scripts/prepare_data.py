import argparse
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import kagglehub
import torch
import torchaudio.transforms as T
from src.data import compute_log_mel, scan_gtzan_audio

STURM_REPO_URL = "https://github.com/julianofoleiss/gtzan_sturm_filter_3folds_stratified.git"
KAGGLE_DEFAULT_DIR = Path("/kaggle/input/gtzan-dataset-music-genre-classification")


def resolve_dataset_dir(explicit_dir):
    if explicit_dir:
        return explicit_dir
    if KAGGLE_DEFAULT_DIR.exists():
        print(f"берем датасет из {KAGGLE_DEFAULT_DIR}")
        return str(KAGGLE_DEFAULT_DIR)
    print("скачиваем gtzan через kagglehub")
    return kagglehub.dataset_download("andradaolteanu/gtzan-dataset-music-genre-classification")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--sample_rate", type=int, default=22050)
    parser.add_argument("--duration_sec", type=int, default=30)
    parser.add_argument("--n_mels", type=int, default=128)
    parser.add_argument("--n_fft", type=int, default=2048)
    parser.add_argument("--hop_length", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    sturm_dir = data_dir / "sturm_splits"
    cache_path = data_dir / "gtzan_mel_fp16.pt"
    #качаем сплиты штурма
    if not sturm_dir.exists():
        print(f"клонируем сплиты штурма в {sturm_dir}")
        subprocess.run(["git", "clone", "--depth", "1", STURM_REPO_URL, str(sturm_dir)], check=True)
    else:
        print(f"сплиты штурма уже есть в {sturm_dir}")
    if cache_path.exists() and not args.force:
        print(f"кэш уже есть в {cache_path}")
        return
    dataset_path = resolve_dataset_dir(args.dataset_dir)
    audio_map = scan_gtzan_audio(dataset_path)
    print(f"нашли {len(audio_map)} wav файлов")
    #защита от пустоты
    if len(audio_map) < 900:
        raise RuntimeError(f"expected ~999 wav files in {dataset_path}, found {len(audio_map)}")
    mel_transform = T.MelSpectrogram(sample_rate=args.sample_rate, n_fft=args.n_fft, hop_length=args.hop_length, n_mels=args.n_mels)
    db_transform = T.AmplitudeToDB()
    print(f"считаем mel кэш в {cache_path}")
    t0 = time.time()
    #считаем кэш один раз
    mel_cache = {}
    for tid, (wav_path, label) in sorted(audio_map.items()):
        mel = compute_log_mel(wav_path, sample_rate=args.sample_rate, duration_sec=args.duration_sec, n_mels=args.n_mels, n_fft=args.n_fft, hop_length=args.hop_length, mel_transform=mel_transform, db_transform=db_transform)
        mel_cache[tid] = (mel, label)
    #сохраняем кэш
    torch.save(mel_cache, cache_path)
    elapsed = time.time() - t0
    size_mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"сохранили {len(mel_cache)} спектрограмм ({size_mb:.1f} мб) за {elapsed:.1f} сек")


if __name__ == "__main__":
    main()
