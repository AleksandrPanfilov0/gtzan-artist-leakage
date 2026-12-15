import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
import yaml


def set_seed(seed, deterministic=False):
    #фиксируем случайность
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_env_info():
    #версии окружения
    import torchaudio
    import torchvision
    return {"python": sys.version.split()[0], "torch": torch.__version__, "torchaudio": torchaudio.__version__, "torchvision": torchvision.__version__, "cuda_available": str(torch.cuda.is_available()), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}
