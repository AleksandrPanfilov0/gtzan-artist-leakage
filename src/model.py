import torch.nn as nn
import torchaudio.transforms as T
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes=10, pretrained=False):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    #меняем голову под жанры
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class SpecAugment(nn.Module):
    def __init__(self, freq_mask_param=16, time_mask_param=80, n_freq_masks=2, n_time_masks=2):
        super().__init__()
        #независимые маски батча
        self.freq_masks = nn.ModuleList([T.FrequencyMasking(freq_mask_param=freq_mask_param, iid_masks=True) for _ in range(n_freq_masks)])
        self.time_masks = nn.ModuleList([T.TimeMasking(time_mask_param=time_mask_param, iid_masks=True) for _ in range(n_time_masks)])

    def forward(self, x):
        #одна маска каналам
        single = x[:, :1, :, :]
        for fm in self.freq_masks:
            single = fm(single)
        for tm in self.time_masks:
            single = tm(single)
        return single.repeat(1, x.shape[1], 1, 1)
