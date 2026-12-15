import os
import re
import soundfile as sf
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset

GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]
LABEL_TO_IDX = {g: i for i, g in enumerate(GENRES)}
TRACK_PATTERN = re.compile(r"(blues|classical|country|disco|hiphop|jazz|metal|pop|reggae|rock)[\._-]?(\d{5})", re.IGNORECASE)
#исключаем битый файл
CORRUPTED_TRACKS = {("jazz", "00054")}


def track_id_str(genre, num):
    return f"{genre}.{num}"


def scan_gtzan_audio(dataset_dir):
    #карта аудиофайлов
    audio_map = {}
    for root, _, files in os.walk(dataset_dir):
        for fname in sorted(files):
            if not fname.lower().endswith(".wav"):
                continue
            m = TRACK_PATTERN.search(fname)
            if not m:
                continue
            genre, num = m.group(1).lower(), m.group(2)
            if (genre, num) in CORRUPTED_TRACKS:
                continue
            tid = track_id_str(genre, num)
            audio_map[tid] = (os.path.join(root, fname), LABEL_TO_IDX[genre])
    return audio_map


def compute_log_mel(file_path, sample_rate=22050, duration_sec=30, n_mels=128, n_fft=2048, hop_length=512, mel_transform=None, db_transform=None):
    #читаем через soundfile
    try:
        data, sr = sf.read(file_path, dtype="float32")
        waveform = torch.from_numpy(data).unsqueeze(0) if data.ndim == 1 else torch.from_numpy(data.T)
    except Exception:
        waveform, sr = torchaudio.load(file_path)
    #приводим к 22050 гц
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    #моно и ровно 30с
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    target_len = sample_rate * duration_sec
    if waveform.shape[1] > target_len:
        waveform = waveform[:, :target_len]
    elif waveform.shape[1] < target_len:
        waveform = torch.nn.functional.pad(waveform, (0, target_len - waveform.shape[1]))
    if mel_transform is None:
        mel_transform = T.MelSpectrogram(sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    if db_transform is None:
        db_transform = T.AmplitudeToDB()
    #перевод в log-mel
    mel = db_transform(mel_transform(waveform))
    #нормализация по треку
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
    return mel.to(torch.float16)


def load_mel_cache(cache_path):
    return torch.load(cache_path, map_location="cpu", weights_only=False)


class CachedGTZANDataset(Dataset):
    def __init__(self, track_ids, mel_cache):
        self.track_ids = [tid for tid in track_ids if tid in mel_cache]
        self.mel_cache = mel_cache

    def __len__(self):
        return len(self.track_ids)

    def __getitem__(self, idx):
        tid = self.track_ids[idx]
        mel_fp16, label = self.mel_cache[tid]
        #дублируем канал под resnet
        mel = mel_fp16.float().repeat(3, 1, 1)
        return mel, label, tid
