import torch.nn as nn
import pywt
from .utils_3d import prep_filt_3d, afb3d, upsample_3d
from einops import rearrange
import torch


class SWTForward3d(nn.Module):
    def __init__(self, wave='db1', level=1, mode='periodic'):
        super(SWTForward3d, self).__init__()
        if isinstance(wave, str):
            wave = pywt.Wavelet(wave)
        low_col, high_col = wave.dec_lo, wave.dec_hi
        low_row, high_row = low_col, high_col
        low_dep, high_dep = low_col, high_col
        low_col, high_col, low_row, high_row, low_dep, high_dep = \
            low_col[::-1], high_col[::-1], low_row[::-1], high_row[::-1], low_dep[::-1], high_dep[::-1]
        low_col, high_col, low_row, high_row, low_dep, high_dep = \
            prep_filt_3d(low_col, high_col, low_row, high_row, low_dep, high_dep)
        self.low_col = nn.Parameter(low_col, requires_grad=False)
        self.high_col = nn.Parameter(high_col, requires_grad=False)
        self.low_row = nn.Parameter(low_row, requires_grad=False)
        self.high_row = nn.Parameter(high_row, requires_grad=False)
        self.low_dep = nn.Parameter(low_dep, requires_grad=False)
        self.high_dep = nn.Parameter(high_dep, requires_grad=False)
        self.mode = mode
        self.level = level

    def forward(self, x):
        filts = [self.low_col, self.high_col, self.low_row, self.high_row, self.low_dep, self.high_dep]
        ll = x
        high_coeffs = []
        for j in range(self.level):
            y = afb3d(ll, filts, self.mode)
            high_coeffs += y[1:]
            ll = y[0]
            filts = upsample_3d(filts)
        return ll, high_coeffs


class SWT_full_3d(nn.Module):
    def __init__(self, wave='db1', level=1, split=False, LL=True):
        super(SWT_full_3d, self).__init__()
        self.fun1 = SWTForward3d(wave, level)
        self.split = split
        self.LL = LL

    def forward_swt(self, x):
        B, C, H, W, D = x.size()
        x = rearrange(x, 'b c h w d -> (b c) 1 h w d', b=B, c=C)
        ll, h = self.fun1(x)
        ll = rearrange(ll, '(b c) 1 h w d -> b c h w d', b=B, c=C)
        hl = [rearrange(ht, '(b c) 1 h w d -> b c h w d', b=B, c=C) for ht in h]
        hh = torch.cat(hl, 1)
        if self.split:
            if self.LL:
                return (ll, hh)
            else:
                lls = torch.cat([ll] + hl[:-1], 1)
                return (lls, hl[-1])
        else:
            return torch.cat([ll, hh], 1)
