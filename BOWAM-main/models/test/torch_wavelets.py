import torch
import torch.nn as nn
import torch.nn.functional as F

from models.wtconv.util import wavelet


class DWT_2D(nn.Module):
    def __init__(self, wave='haar'):
        super().__init__()
        self.wave = wave
        self._filter_cache = {}

    def _filters(self, x):
        key = (x.shape[1], x.dtype, x.device)
        if key not in self._filter_cache:
            dec_filters, _ = wavelet.create_wavelet_filter(
                self.wave, x.shape[1], x.shape[1], x.dtype
            )
            self._filter_cache[key] = dec_filters.to(x.device)
        return self._filter_cache[key]

    def forward(self, x):
        h_pad = x.shape[2] % 2
        w_pad = x.shape[3] % 2
        if h_pad or w_pad:
            x = F.pad(x, (0, w_pad, 0, h_pad))

        y = wavelet.wavelet_transform(x, self._filters(x))
        b, c, bands, h, w = y.shape
        return y.reshape(b, c * bands, h, w)


class IDWT_2D(nn.Module):
    def __init__(self, wave='haar'):
        super().__init__()
        self.wave = wave
        self._filter_cache = {}

    def _filters(self, x, channels):
        key = (channels, x.dtype, x.device)
        if key not in self._filter_cache:
            _, rec_filters = wavelet.create_wavelet_filter(
                self.wave, channels, channels, x.dtype
            )
            self._filter_cache[key] = rec_filters.to(x.device)
        return self._filter_cache[key]

    def forward(self, x):
        b, channels4, h, w = x.shape
        if channels4 % 4 != 0:
            raise ValueError(f'Expected channel count divisible by 4, got {channels4}')
        channels = channels4 // 4
        x = x.reshape(b, channels, 4, h, w)
        return wavelet.inverse_wavelet_transform(x, self._filters(x, channels))
