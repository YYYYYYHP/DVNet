"""
DVNet: Dark Vision Network for Medical Image Segmentation (IJCAI 2025)

This module implements the three core components of DVNet:
  - WDPM: Wavelet-Driven Perception Module  (Section 3.1)
  - MEFM: Mamba-Enhanced Fusion Module      (Section 3.2)
  - SGRM: Spatial-Guided Refinement Module  (Section 3.3)

DVNet is plug-and-play and inserts into the skip connections of any
U-shaped segmentation network.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import copy
import torch
import torch.nn as nn
from torch.nn import Dropout, Softmax, Conv3d, LayerNorm
from torch.nn.modules.utils import _triple
from mamba_ssm import Mamba
from .torch_wavelet.SWT_3d import SWT_full_3d


class Spatial_Embeddings(nn.Module):
    """Patch + position embeddings (WDPM output tokenizer)."""

    def __init__(self, embedding_channels, patchsize, img_size, in_channels):
        super().__init__()
        img_size = _triple(img_size)
        patch_size = _triple(patchsize)
        self.img_size = img_size
        self.patch_size = patch_size
        n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1]) * (img_size[2] // patch_size[2])
        self.patch_embeddings = Conv3d(in_channels=in_channels,
                                       out_channels=embedding_channels,
                                       kernel_size=patch_size,
                                       stride=patch_size)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, embedding_channels))

    def forward(self, x):
        if x is None:
            return None
        x = self.patch_embeddings(x)
        x = x.flatten(2)
        x = x.transpose(-1, -2)
        embeddings = x + self.position_embeddings
        return embeddings


# -------------------------------------------------------------------------
# SGRM: Spatial-Guided Refinement Module (Section 3.3)
# Restores token sequences back to the original spatial resolution via
# MLP -> Reshape -> ConvTranspose3d, then adds a residual skip from E_e.
# -------------------------------------------------------------------------
class SGRM(nn.Module):
    def __init__(self, embedding_channels, patchsize, img_size, final_dim):
        super().__init__()
        self.patch_size = [patchsize, patchsize, patchsize]
        self.img_size = [img_size, img_size, img_size]
        self.decoder_linear = nn.Linear(embedding_channels, embedding_channels)
        self.fold = nn.ConvTranspose3d(
            in_channels=embedding_channels,
            out_channels=final_dim,
            kernel_size=patchsize,
            stride=patchsize
        )

    def forward(self, x):
        x = self.decoder_linear(x)
        x = x.transpose(-1, -2)
        D, H, W = self.img_size
        x = x.unflatten(2, (D // self.patch_size[0],
                            H // self.patch_size[1],
                            W // self.patch_size[2]))
        return self.fold(x)


class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

    def forward(self, x):
        B, C = x.shape[:2]
        x_skip = x
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)
        out = x_mamba.reshape(B, C, *img_dims)
        return out + x_skip


class Attention(nn.Module):
    def __init__(self, embedding_channels, channel_num, mlayers, KV_size):
        super().__init__()
        self.mambal = nn.Sequential(
            *[MambaLayer(dim=KV_size) for _ in range(mlayers)]
        )
        self.KV_size = KV_size
        self.embedding_channels = embedding_channels
        self.num_attention_heads = 4
        self.attention_head_size = embedding_channels // self.num_attention_heads
        self.in_nums = len(channel_num)
        self.query_list = nn.ModuleList(
            [nn.Linear(embedding_channels, embedding_channels, bias=False) for _ in range(self.in_nums)]
        )
        self.key_list = nn.ModuleList(
            [nn.Linear(embedding_channels, embedding_channels, bias=False) for _ in range(self.in_nums)]
        )
        self.value_list = nn.ModuleList(
            [nn.Linear(embedding_channels, embedding_channels, bias=False) for _ in range(self.in_nums)]
        )
        self.psi2 = nn.InstanceNorm2d(self.num_attention_heads)
        self.softmax = Softmax(dim=3)
        self.outs = nn.ModuleList(
            [nn.Linear(embedding_channels, embedding_channels, bias=False) for _ in range(self.in_nums)]
        )
        self.attn_dropout = Dropout(0.1)
        self.proj_dropout = Dropout(0.1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, inputs):
        Ts, T = inputs[:-1], inputs[-1]
        T_hat = self.mambal(T)
        KV_S = torch.split(T_hat, self.KV_size // len(Ts), 2)
        KV_Si = [torch.cat(KV_S[:i] + KV_S[i + 1:], dim=1) for i in range(len(Ts))]

        Q_list = [self.transpose_for_scores(self.query_list[i](Ts[i])) for i in range(len(Ts))]
        K_list = [self.transpose_for_scores(self.key_list[i](KV_Si[i])).transpose(-1, -2) for i in range(len(Ts))]
        V_list = [self.transpose_for_scores(self.value_list[i](KV_Si[i])) for i in range(len(Ts))]

        attn_list = [torch.matmul(Q_list[i], K_list[i]) for i in range(len(Ts))]
        sp_similarity_matrix = [self.attn_dropout(self.softmax(self.psi2(attn_list[i]))) for i in range(len(Ts))]
        context_layer_list = [torch.matmul(sp_similarity_matrix[i], V_list[i]) for i in range(len(Ts))]

        context_layer_list[0] = context_layer_list[0].permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer_list[0].size()[:-2] + (self.embedding_channels,)
        for i in range(len(Ts)):
            context_layer_list[i] = self.proj_dropout(
                self.outs[i](context_layer_list[i].view(*new_context_layer_shape)))
        return context_layer_list


class Mlp(nn.Module):
    def __init__(self, in_channel, mlp_channel):
        super().__init__()
        self.fc1 = nn.Linear(in_channel, mlp_channel)
        self.fc2 = nn.Linear(mlp_channel, in_channel)
        self.act_fn = nn.GELU()
        self.dropout = Dropout(0.1)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.dropout(x)


class SqueezeExcitation(nn.Module):
    def __init__(self, input_channels, squeeze_channels):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Conv1d(input_channels, squeeze_channels, 1)
        self.fc2 = nn.Conv1d(squeeze_channels, input_channels, 1)
        self.activation = nn.ReLU()
        self.scale_activation = nn.Sigmoid()

    def forward(self, x):
        x = x.transpose(-1, -2)
        scale = self.scale_activation(self.fc2(self.activation(self.fc1(self.avgpool(x)))))
        return (scale * x).transpose(-1, -2)


class SqueezeExcitation3d(nn.Module):
    def __init__(self, input_channels, squeeze_channels):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(input_channels, squeeze_channels, 1)
        self.fc2 = nn.Conv3d(squeeze_channels, input_channels, 1)
        self.activation = nn.ReLU()
        self.scale_activation = nn.Sigmoid()

    def forward(self, x):
        x = x.transpose(-1, -2)
        scale = self.scale_activation(self.fc2(self.activation(self.fc1(self.avgpool(x)))))
        return (scale * x).transpose(-1, -2)


class Block_ViT(nn.Module):
    def __init__(self, embedding_channels, channel_num, mlayers):
        super().__init__()
        self.in_nums = len(channel_num)
        self.KV_size = embedding_channels
        self.attn_norms = nn.ModuleList(
            [LayerNorm(embedding_channels, eps=1e-6) for _ in range(self.in_nums)])
        self.attn_norm_C = LayerNorm(self.KV_size * self.in_nums, eps=1e-6)
        self.channel_attn = Attention(embedding_channels, channel_num, mlayers, self.KV_size * self.in_nums)
        self.ffn_norms = nn.ModuleList(
            [LayerNorm(embedding_channels, eps=1e-6) for _ in range(self.in_nums)])
        self.ffns = nn.ModuleList(
            [Mlp(embedding_channels, embedding_channels * 2) for _ in range(self.in_nums)])
        self.ses = nn.ModuleList(
            [SqueezeExcitation(embedding_channels, embedding_channels // 16) for _ in range(self.in_nums)])

    def forward(self, inputs):
        org_inputs = inputs
        emb_C = torch.cat(org_inputs, dim=2)
        cx_list = [self.attn_norms[i](inputs[i]) for i in range(len(inputs))]
        emb_C = self.attn_norm_C(emb_C)
        cx_list = self.channel_attn(cx_list + [emb_C])
        cx_list = [self.ses[i](org_inputs[i] + cx_list[i]) for i in range(len(inputs))]
        org_inputs = cx_list
        return [org_inputs[i] + self.ffns[i](self.ffn_norms[i](cx_list[i])) for i in range(len(inputs))]


# -------------------------------------------------------------------------
# MEFM: Mamba-Enhanced Fusion Module (Section 3.2)
# Stacks L=4 Block_ViT layers, each performing:
#   Mamba (global context) -> cross-branch attention -> SE -> MLP
# -------------------------------------------------------------------------
class MEFM(nn.Module):
    def __init__(self, embedding_channels, channel_num, mlayers, num_layers=4):
        super().__init__()
        self.in_nums = len(channel_num)
        self.encoder_norms = nn.ModuleList(
            [LayerNorm(embedding_channels, eps=1e-6) for _ in range(self.in_nums)])
        self.layers = nn.ModuleList(
            [copy.deepcopy(Block_ViT(embedding_channels, channel_num, mlayers))
             for _ in range(num_layers)])

    def forward(self, inputs):
        outs = inputs
        for layer in self.layers:
            outs = layer(outs)
        return [self.encoder_norms[i](outs[i]) for i in range(len(outs))]


# -------------------------------------------------------------------------
# DVNet: plug-and-play module (WDPM + MEFM + SGRM)
# Insert into the skip connections of any U-shaped network.
#
# WDPM (Section 3.1): swt_f + dwconv_list + se_list + embeddings_list
#   Decomposes each encoder feature map E_e via 3D SWT, concatenates
#   the subbands with E_e, applies Conv+SE recalibration, then converts
#   to patch token sequences S_e = T^0_c.
# -------------------------------------------------------------------------
class DVNet(nn.Module):
    def __init__(self, embedding_channels, img_size, channel_num, patchSize_list, mlayers):
        super().__init__()
        self.in_nums = len(channel_num)
        self.patchSize_list = patchSize_list
        self.img_size_list = [img_size // 2 ** i for i in range(self.in_nums)]

        # WDPM components
        self.swt_f = SWT_full_3d(split=False)
        self.dwconv_list = nn.ModuleList(
            [nn.Conv3d(channel_num[i] * 9, channel_num[i], 1, 1, groups=8) for i in range(self.in_nums)])
        self.se_list = nn.ModuleList(
            [SqueezeExcitation3d(channel_num[i], channel_num[i] // 16) for i in range(self.in_nums)])
        self.embeddings_list = nn.ModuleList(
            [Spatial_Embeddings(embedding_channels, self.patchSize_list[i],
                                img_size=self.img_size_list[i], in_channels=channel_num[i])
             for i in range(self.in_nums)])

        # MEFM
        self.mefm = MEFM(embedding_channels, channel_num, mlayers)

        # SGRM
        self.restore_list = nn.ModuleList([
            SGRM(embedding_channels, self.patchSize_list[i], self.img_size_list[i], channel_num[i])
            for i in range(self.in_nums)])

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.normal_(m.bias, std=1e-6)

    def forward(self, en_list):
        # WDPM: SWT -> concat -> conv+SE -> patch embedding
        swt_list = [self.swt_f.forward_swt(en_list[i]) for i in range(len(en_list))]
        swt_org_list = [torch.cat([swt_list[i], en_list[i]], dim=1) for i in range(len(en_list))]
        se_out_list = [self.se_list[i](self.dwconv_list[i](swt_org_list[i])) for i in range(len(en_list))]
        emb_se_list = [self.embeddings_list[i](se_out_list[i]) for i in range(len(en_list))]

        # MEFM
        outs = self.mefm(emb_se_list)

        # SGRM: MLP -> Reshape -> ConvTranspose3d + residual E_e
        return [self.restore_list[i](outs[i]) + en_list[i] for i in range(len(outs))]
