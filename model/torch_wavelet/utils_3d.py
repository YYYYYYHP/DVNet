import numpy as np
import torch
import torch.nn.functional as F

def wave_pad(x, padding, mode='periodic', value=0):
    if mode == 'periodic':
        # # only vertical
        # if padding[0] == 0 and padding[1] == 0:
        #     x_pad = np.arange(x.shape[-2])
        #     x_pad = np.pad(x_pad, (padding[2], padding[3]), mode='wrap')
        #     return x[:, :, x_pad, :]
        # # only horizontal
        # elif padding[2] == 0 and padding[3] == 0:
        #     x_pad = np.arange(x.shape[-1])
        #     x_pad = np.pad(x_pad, (padding[0], padding[1]), mode='wrap')
        #     return x[:, :, :, x_pad]
        # # both
        # else:
        x_pad_col = np.arange(x.shape[-3])
        x_pad_col = np.pad(x_pad_col, (padding[4], padding[5]), mode='wrap')
        x_pad_row = np.arange(x.shape[-2])
        x_pad_row = np.pad(x_pad_row, (padding[0], padding[1]), mode='wrap')
        x_pad_dep = np.arange(x.shape[-1])
        x_pad_dep = np.pad(x_pad_dep, (padding[2], padding[3]), mode='wrap')
        # col = np.outer(x_pad_col, np.ones(x_pad_row.shape[0]))
        col = x_pad_col[:, np.newaxis, np.newaxis] * np.ones(x_pad_row.shape[0])[np.newaxis, :, np.newaxis] * np.ones(x_pad_dep.shape[0])[np.newaxis, np.newaxis, :]
        # row = np.outer(np.ones(x_pad_col.shape[0]), x_pad_row)
        row = np.ones(x_pad_col.shape[0])[:, np.newaxis, np.newaxis] * x_pad_row[np.newaxis, :, np.newaxis] * np.ones(x_pad_dep.shape[0])[np.newaxis, np.newaxis, :]
        dep = np.ones(x_pad_col.shape[0])[:, np.newaxis, np.newaxis] * np.ones(x_pad_row.shape[0])[np.newaxis, :, np.newaxis] * x_pad_dep[np.newaxis, np.newaxis, :]
        return x[:, :, col, row, dep]
    elif mode == 'constant' or mode == 'reflect' or mode == 'replicate':
        return F.pad(x, padding, mode, value)
    else:
        raise ValueError("Unknown padding mode".format(mode))

def prep_filt_3d(low_col, high_col, low_row, high_row, low_dep, high_dep):
    low_col = np.array(low_col).ravel()
    high_col = np.array(high_col).ravel()
    low_row = np.array(low_row).ravel()
    high_row = np.array(high_row).ravel()
    low_dep = np.array(low_dep).ravel()
    high_dep = np.array(high_dep).ravel()

    low_col = torch.from_numpy(low_col).reshape((1, 1, -1, 1, 1)).float()
    high_col = torch.from_numpy(high_col).reshape((1, 1, -1, 1, 1)).float()
    low_row = torch.from_numpy(low_row).reshape((1, 1, 1, -1, 1)).float()
    high_row = torch.from_numpy(high_row).reshape((1, 1, 1, -1, 1)).float()
    low_dep = torch.from_numpy(low_dep).reshape((1, 1, 1, 1, -1)).float()
    high_dep = torch.from_numpy(high_dep).reshape((1, 1, 1, 1, -1)).float()

    return low_col, high_col, low_row, high_row, low_dep, high_dep

def upsample_3d(filts):
    new_filts = []
    for f in filts:
        if f.shape[3] == 1 and f.shape[4] == 1:
            new = torch.zeros((f.shape[0], f.shape[1], 2 * f.shape[2], f.shape[3], f.shape[4]), dtype=torch.float, device=f.device)
            new[:, :, ::2, :, :] = f.clone()
        elif f.shape[3] == 1:
            new = torch.zeros((f.shape[0], f.shape[1], f.shape[2], f.shape[3], 2 * f.shape[4]), dtype=torch.float, device=f.device)
            new[:, :, :, :, ::2] = f.clone()
        else:
            new = torch.zeros((f.shape[0], f.shape[1], f.shape[2], 2 * f.shape[3], f.shape[4]), dtype=torch.float, device=f.device)
            new[:, :, :, ::2, :] = f.clone()
        new_filts.append(new)
    return new_filts


def afb1d(x_pad, low, high, dim):
    """
    :param x: Tensor (N, C, H, W)
    :param low: low-pass filter
    :param high: high-pass filter
    :param dilation:
    :return:
        low: Tensor (N, C, H, W)
        high: Tensor (N, C, H, W)
    """
    if not isinstance(low, torch.Tensor):
        low = torch.tensor(np.copy(np.array(low).ravel()[::-1]),
                           dtype=torch.float, device=low.device)
    if not isinstance(high, torch.Tensor):
        high = torch.tensor(np.copy(np.array(high).ravel()[::-1]),
                            dtype=torch.float, device=high.device)
    shape = [1, 1, 1, 1, 1]
    shape[dim] = low.numel()
    # If filter aren't in the right shape, make them so
    if low.shape != tuple(shape):
        low = low.reshape(*shape)
    if high.shape != tuple(shape):
        high = high.reshape(*shape)

    low_band = F.conv3d(x_pad, low)
    high_band = F.conv3d(x_pad, high)

    return low_band, high_band



def afb3d(x, filts, mode):
    """
    :param x: Tensor (N, C, H, W)
    :param filts:
    :param mode:
    :param dilation:
    :return:
        cA, cH, cV, cD: Tensor (N, C, H, W) four sub bands
    """
    low_col = filts[0].float()
    high_col = filts[1].float()
    low_row = filts[2].float()
    high_row = filts[3].float()
    low_dep = filts[4].float()
    high_dep = filts[5].float()
    pad_size = low_col.numel() // 2

    channel = x.shape[1]
    height = x.shape[2]
    width = x.shape[3]
    depth = x.shape[4]
    if channel == 1:
        padding = (pad_size, pad_size, pad_size, pad_size, pad_size, pad_size)
    elif channel == 3:
        padding = (pad_size, pad_size, pad_size, pad_size, pad_size, pad_size, 0, 0)
    else:
        raise ValueError('channel should be 1 or 3')
    x_pad = wave_pad(x, padding, mode)
    x_pad = wave_pad(x_pad, padding, 'constant')
    low, high = afb1d(x_pad, low_dep, high_dep, dim=4)
    cA, cH = afb1d(low, low_row, high_row, dim=3)
    # cA = cA[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    # cH = cH[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    cV, cD = afb1d(high, low_row, high_row, dim=3)
    # cV = cV[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    # cD = cD[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()

    f11, f12 = afb1d(cA, low_col, high_col, dim=2)
    f11 = f11[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    f12 = f12[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    f21, f22 = afb1d(cH, low_col, high_col, dim=2)
    f21 = f21[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    f22 = f22[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    f31, f32 = afb1d(cV, low_col, high_col, dim=2)
    f31 = f31[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    f32 = f32[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    f41, f42 = afb1d(cD, low_col, high_col, dim=2)
    f41 = f41[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()
    f42 = f42[:, :, pad_size*2:height+pad_size*2, pad_size*2:width+pad_size*2, pad_size*2:depth+pad_size*2].clone()

    return f11, f12, f21, f22, f31, f32, f41, f42