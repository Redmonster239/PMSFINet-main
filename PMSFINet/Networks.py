
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

from einops import rearrange
import logging

from lib.pvtv2 import pvt_v2_b2, pvt_v2_b5, pvt_v2_b0
from PMSFINet.Decoder import  LSMDecoder

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import torch.nn.init as init


import math



logger = logging.getLogger(__name__)




class Attention_global1(nn.Module):
    def __init__(self, dim, heads=2, dim_head=64, dropout=0.):
        super().__init__()

        inner_dim = dim  # 128

        self.dim = dim
        self.heads = heads

        head_dim = dim // heads
        self.scale = head_dim ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, c1, c2):
        B, _, C = c1.shape  # b 3136 64

        # print('start')
        q = self.to_q(c2)  # .reshape(B, N, 2, 64).permute(0, 2, 1, 3)
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)  # b 2 784 64

        k = self.to_k(c1)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.heads)
        v = self.to_v(c1)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.heads)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')

        out = self.to_out(out)
        return out


class CPA1(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim=1024, dropout=0., num_patches=128):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        self.Attention = Attention_global1(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.feedforward = FeedForward(dim, mlp_dim, dropout=dropout)
        self.drop_path = nn.Dropout(dropout)

    def forward(self, c1, x):
        # attn + mlp
        x = x + self.drop_path(self.Attention(self.norm1(c1), self.norm2(x)))
        x = x + self.drop_path(self.feedforward(self.norm3(x)))
        return x


class Fusion(nn.Module):
    def __init__(self, in_dim=32, imagesize=14):
        super(Fusion, self).__init__()
        self.chanel_in = in_dim
        self.imagesize = imagesize

        self.query_conv = nn.Conv2d(in_dim, in_dim, 3, 1, 1, bias=True)
        self.key_conv = nn.Conv2d(in_dim, in_dim, 3, 1, 1, bias=True)

        self.gamma1 = nn.Conv2d(in_dim * 2, 2, 3, 1, 1, bias=True)
        self.gamma2 = nn.Conv2d(in_dim * 2, 2, 3, 1, 1, bias=True)
        self.sig = nn.Sigmoid()
        self.downsample = nn.Conv2d(in_dim, in_dim, 3, 1, 1, bias=False)

        self.transformer1 = CrossAtten(in_channels=in_dim, in_channels2=in_dim,
                                       out_channels=in_dim,
                                       imagesize=imagesize, depth=1, heads=4, patch_size=1)
        self.transformer2 = CrossAtten(in_channels=in_dim, in_channels2=in_dim,
                                       out_channels=in_dim,
                                       imagesize=imagesize, depth=1, heads=4, patch_size=1)
        self.windows = 7

    def forward(self, x, y):
        x_q = self.query_conv(x)
        y_k = self.key_conv(y)
        energy = x_q * y_k
        attention = self.sig(energy)
        attention_x = x * attention
        attention_y = y * attention

        x_gamma = self.gamma1(torch.cat((x, attention_x), dim=1))
        x_out = x * x_gamma[:, [0], :, :] + attention_x * x_gamma[:, [1], :, :]

        y_gamma = self.gamma2(torch.cat((y, attention_y), dim=1))
        y_out = y * y_gamma[:, [0], :, :] + attention_y * y_gamma[:, [1], :, :]

        y_out = self.transformer1(y_out, x_out)
        x_out = self.transformer2(x_out, y_out)

        # x_s = torch.cat((x_out, y_out), dim=1)
        #  x_s = x_out + y_out
        # x_s = self.downsample(x_s)
        return x_out, y_out


class CrossAtten(nn.Module):

    def __init__(self, in_channels, in_channels2, out_channels, imagesize, depth, patch_size, heads, dim_head=128,
                 dropout=0.1,
                 emb_dropout=0.1):
        # in_chan=128 out_chan=128 img=28 patch=1
        super().__init__()
        image_height, image_width = pair(imagesize)  # 28 28
        patch_height, patch_width = pair(patch_size)  # 1 1
        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'
        num_patches = (image_height // patch_height) * (image_width // patch_width)  # 28 28
        self.patch_dim = in_channels * patch_height * patch_width  # 64
        self.dmodel = out_channels  # 128
        self.mlp_dim = self.dmodel * 8  # 512
        self.to_patch_embedding_c1 = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            # 196 256 不变 14 14 256
            nn.Linear(in_channels, self.dmodel),
        )
        self.to_patch_embedding_c2 = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            # 196 256 不变 14 14 256
            nn.Linear(in_channels2, self.dmodel),
        )

        self.transformer = CPA1(self.dmodel, depth, heads, dim_head, self.mlp_dim, dropout,
                                num_patches)

        self.recover_patch_embedding = nn.Sequential(
            Rearrange('b (h w) c -> b c h w', h=image_height // patch_height),  # image_height // patch_height
        )

    def forward(self, c1, c2):
        c1 = self.to_patch_embedding_c1(c1)  # (b, n, h, w) -> (b, num_patches, dim_patches)

        c2 = self.to_patch_embedding_c2(c2)

        # transformer layer
        ax = self.transformer(c1, c2)
        out = self.recover_patch_embedding(ax)
        return out


def window_partition(x, window_size):
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    # print(x.shape)
    windows = x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size * window_size, C)
    return windows


def window_reverse(windows, window_size, H, W, B):
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 5, 1, 3, 2, 4).reshape(B, windows.shape[2], H, W)
    return x


def compute_similarity(input_tensor, k=3, dilation=1, sim='cos'):
    B, C, H, W = input_tensor.shape

    unfold_tensor = F.unfold(input_tensor, k, padding=(k // 2) * dilation, dilation=dilation)  # B, CxKxK, HW
    # print(unfold_tensor.shape)
    unfold_tensor = unfold_tensor.reshape(B, C, k ** 2, H, W)
    if sim == 'cos':
        similarity = F.cosine_similarity(unfold_tensor[:, :, k * k // 2:k * k // 2 + 1], unfold_tensor[:, :, :], dim=1)
    elif sim == 'dot':
        similarity = unfold_tensor[:, :, k * k // 2:k * k // 2 + 1] * unfold_tensor[:, :, :]
        similarity = similarity.sum(dim=1)
    else:
        raise NotImplementedError
    similarity = torch.cat((similarity[:, :k * k // 2], similarity[:, k * k // 2 + 1:]), dim=1)
    similarity = similarity.view(B, k * k - 1, H, W)
    return similarity


class CMlp(nn.Module):
    """
    Multi-Layer Perceptron (MLP) block
    """

    def __init__(self,
                 in_features,
                 hidden_features=None,
                 out_features=None,
                 act_layer=nn.GELU,
                 drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x_size = x.size()
        x = x.view(-1, x_size[-1])
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        x = x.view(x_size)
        return x


def constant_init(module, val, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)




def gumbel_softmax(logits: torch.Tensor, tau: float = 1, dim: int = -2) -> torch.Tensor:
    gumbel_dist = torch.distributions.gumbel.Gumbel(
        torch.tensor(0., device=logits.device, dtype=logits.dtype),
        torch.tensor(1., device=logits.device, dtype=logits.dtype))
    gumbels = gumbel_dist.sample(logits.shape)

    gumbels = (logits + gumbels) / tau
    y_soft = gumbels.softmax(dim)

    return y_soft


class DSWIA(nn.Module):


    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 sr_ratio=1.,
                 window_size=7,
                 last=False,
                 layer_scale=None,
                 ct_size=1,
                 do_propagation=False):
        super().__init__()

        self.pos_embed = PosEmbMLPSwinv1D(dim=dim, rank=2, seq_length=window_size ** 2)
        self.norm1 = norm_layer(dim)

        cr_tokens_per_window = ct_size ** 2 if sr_ratio > 1 else 0

        self.cr_window = ct_size
        self.attn = WindowAttention(dim,
                                    num_heads=num_heads,
                                    qkv_bias=qkv_bias,
                                    qk_scale=qk_scale,
                                    attn_drop=attn_drop,
                                    proj_drop=drop,
                                    resolution=window_size,
                                    seq_length=(window_size**2+(math.ceil(window_size/2))**2))

        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = CMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.window_size = window_size

        use_layer_scale = layer_scale is not None and type(layer_scale) in [int, float]
        self.gamma3 = nn.Parameter(layer_scale * torch.ones(dim)) if use_layer_scale else 1
        self.gamma4 = nn.Parameter(layer_scale * torch.ones(dim)) if use_layer_scale else 1
        self.cr_window = ct_size

    def forward(self, x, carrier_tokens):
        B, T, N = x.shape
        ct = carrier_tokens
        x = self.pos_embed(x)

        # if self.sr_ratio > 1:
        Bg, Ng, Hg = ct.shape

        x = torch.cat((ct, x), dim=1)

        # window attention together with carrier tokens
        x = x + self.drop_path(self.gamma3 * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.gamma4 * self.mlp(self.norm2(x)))

        ctr, x = x.split([x.shape[1] - self.window_size * self.window_size, self.window_size * self.window_size], dim=1)
        ct = ctr.reshape(Bg, Ng, Hg) # reshape carrier tokens.

        return x, ct







class ResDWC(nn.Module):
    def __init__(self, dim, kernel_size=3):
        super().__init__()

        self.dim = dim
        self.kernel_size = kernel_size

        self.conv = nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2, groups=dim)


    def forward(self, x):
        # return F.conv2d(x, self.conv.weight+self.conv_constant, self.conv.bias, stride=1, padding=self.kernel_size//2, groups=self.dim) # equal to x + conv(x)
        return x + self.conv(x)




def pair(t):
    return t if isinstance(t, tuple) else (t, t)


class PosEmbMLPSwinv2D(nn.Module):
    def __init__(self,
                 window_size,
                 pretrained_window_size,
                 num_heads, seq_length,
                 ct_correct=False,
                 no_log=False):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(512, num_heads, bias=False))
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h,
                            relative_coords_w])).permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)

        if not no_log:
            relative_coords_table *= 8  # normalize to -8, 8
            relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
                torch.abs(relative_coords_table) + 1.0) / np.log2(8)

        self.register_buffer("relative_coords_table", relative_coords_table)
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        self.grid_exists = False
        self.pos_emb = None
        self.deploy = False
        relative_bias = torch.zeros(1, num_heads, seq_length, seq_length)
        self.seq_length = seq_length
        self.register_buffer("relative_bias", relative_bias)
        self.ct_correct = ct_correct

    def switch_to_deploy(self):
        self.deploy = True

    def forward(self, input_tensor, local_window_size):
        if self.deploy:
            input_tensor += self.relative_bias
            return input_tensor
        else:
            self.grid_exists = False

        if not self.grid_exists:
            self.grid_exists = True

            relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
            relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1],
                -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
            relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
            n_global_feature = input_tensor.shape[2] - local_window_size
            if n_global_feature > 0 and self.ct_correct:

                step_for_ct = self.window_size[0] / (n_global_feature ** 0.5 + 1)
                seq_length = int(n_global_feature ** 0.5)
                indices = []
                for i in range(seq_length):
                    for j in range(seq_length):
                        ind = (i + 1) * step_for_ct * self.window_size[0] + (j + 1) * step_for_ct
                        indices.append(int(ind))

                top_part = relative_position_bias[:, indices, :]
                lefttop_part = relative_position_bias[:, indices, :][:, :, indices]
                left_part = relative_position_bias[:, :, indices]
            relative_position_bias = torch.nn.functional.pad(relative_position_bias, (n_global_feature,
                                                                                      0,
                                                                                      n_global_feature,
                                                                                      0)).contiguous()
            if n_global_feature > 0 and self.ct_correct:
                relative_position_bias = relative_position_bias * 0.0
                relative_position_bias[:, :n_global_feature, :n_global_feature] = lefttop_part
                relative_position_bias[:, :n_global_feature, n_global_feature:] = top_part
                relative_position_bias[:, n_global_feature:, :n_global_feature] = left_part

            self.pos_emb = relative_position_bias.unsqueeze(0)
            self.relative_bias = self.pos_emb

        input_tensor += self.pos_emb
        return input_tensor


class WindowAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop=0.,
                 proj_drop=0.,
                 resolution=0,
                 seq_length=0):
        super().__init__()

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # attention positional bias
        self.pos_emb_funct = PosEmbMLPSwinv2D(window_size=[resolution, resolution],
                                              pretrained_window_size=[resolution, resolution],
                                              num_heads=num_heads,
                                              seq_length=seq_length)

        self.resolution = resolution
        self.tau = nn.Parameter(torch.tensor([0.5]), requires_grad=True)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, -1, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.pos_emb_funct(attn, self.resolution ** 2)

        #  attn = attn * self.distance_weights.view(1, 1, self.resolution, self.resolution)
        attn = gumbel_softmax(attn, dim=-1, tau=self.tau)

        # attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, -1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class PosEmbMLPSwinv1D(nn.Module):
    def __init__(self,
                 dim,
                 rank=2,
                 seq_length=4,
                 conv=False):
        super().__init__()
        self.rank = rank
        if not conv:
            self.cpb_mlp = nn.Sequential(nn.Linear(self.rank, 512, bias=True),
                                         nn.ReLU(),
                                         nn.Linear(512, dim, bias=False))
        else:
            self.cpb_mlp = nn.Sequential(nn.Conv1d(self.rank, 512, 1, bias=True),
                                         nn.ReLU(),
                                         nn.Conv1d(512, dim, 1, bias=False))
        self.grid_exists = False
        self.pos_emb = None
        self.deploy = False
        relative_bias = torch.zeros(1, seq_length, dim)
        self.register_buffer("relative_bias", relative_bias)
        # self.conv = conv

    def switch_to_deploy(self):
        self.deploy = True

    def forward(self, input_tensor):
        seq_length = input_tensor.shape[1] if not False else input_tensor.shape[2]
        if self.deploy:
            return input_tensor + self.relative_bias
        else:
            self.grid_exists = False
        if not self.grid_exists:
            self.grid_exists = True
            if self.rank == 1:
                relative_coords_h = torch.arange(0, seq_length, device=input_tensor.device, dtype=input_tensor.dtype)
                relative_coords_h -= seq_length // 2
                relative_coords_h /= (seq_length // 2)
                relative_coords_table = relative_coords_h
                self.pos_emb = self.cpb_mlp(relative_coords_table.unsqueeze(0).unsqueeze(2))
                self.relative_bias = self.pos_emb
            else:
                seq_length = int(seq_length ** 0.5)
                relative_coords_h = torch.arange(0, seq_length, device=input_tensor.device, dtype=input_tensor.dtype)
                relative_coords_w = torch.arange(0, seq_length, device=input_tensor.device, dtype=input_tensor.dtype)
                relative_coords_table = torch.stack(
                    torch.meshgrid([relative_coords_h, relative_coords_w])).contiguous().unsqueeze(0)
                relative_coords_table -= seq_length // 2
                relative_coords_table /= (seq_length // 2)
                if not False:
                    self.pos_emb = self.cpb_mlp(relative_coords_table.flatten(2).transpose(1, 2))
                else:
                    self.pos_emb = self.cpb_mlp(relative_coords_table.flatten(2))
                self.relative_bias = self.pos_emb

        input_tensor = input_tensor + self.pos_emb
        return input_tensor













class PVT_PMSFINet(nn.Module):
    def __init__(self, n_class=1, img_size=224, k=11, padding=5, conv='mr', gcb_act='gelu', activation='relu',
                 skip_aggregation='additive'):
        super(PVT_PMSFINet, self).__init__()

        self.skip_aggregation = skip_aggregation
        self.n_class = n_class

        # conv block to convert single channel to 3 channels
        self.conv_1cto3c = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )

        # backbone network initialization with pretrained weight
        self.backbone = pvt_v2_b2()  # [64, 128, 320, 512]
        path = './pretrained_pth/pvt/pvt_v2_b2.pth'
        save_model = torch.load(path)
        model_dict = self.backbone.state_dict()
        state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
        model_dict.update(state_dict)
        self.backbone.load_state_dict(model_dict)

        self.channels = [512, 320, 128, 64]
        self.out_head1 = nn.Conv2d(self.channels[3], self.n_class, 1)
        self.out_head2 = nn.Conv2d(self.channels[2], self.n_class, 1)
        self.out_head3 = nn.Conv2d(self.channels[1], self.n_class, 1)
        self.out_head4 = nn.Conv2d(self.channels[3], self.n_class, 1)

        # decoder initialization
        if self.skip_aggregation == 'additive':
            self.decoder = LSMDecoder(channels=self.channels, img_size=img_size, k=k, padding=padding, conv=conv,
                                    gcb_act=gcb_act, activation=activation)
        # elif self.skip_aggregation == 'concatenation':
        #     self.decoder = GCASCADE_Cat(channels=self.channels, img_size=img_size, k=k, padding=padding, conv=conv, gcb_act=gcb_act, activation=activation)
        #     self.channels = [self.channels[0], self.channels[1]*2, self.channels[2]*2, self.channels[3]*2]
        else:
            print(
                'No implementation found for the skip_aggregation ' + self.skip_aggregation + '. Continuing with the default additive aggregation.')
            self.decoder = LSMDecoder(channels=self.channels, img_size=img_size, k=k, padding=padding, conv=conv,
                                    gcb_act=gcb_act, activation=activation)

        print('Model %s created, param count: %d' %
              ('GCASCADE decoder: ', sum([m.numel() for m in self.decoder.parameters()])))

        # Prediction heads initialization
        self.blocks = nn.ModuleList([
            DSWIA(dim=256,
                num_heads=8,
                mlp_ratio=4,
                qkv_bias=True,
                qk_scale=None,
                drop=0.,
                attn_drop=0.,
                drop_path=nn.Identity(),
                sr_ratio=1.,
                window_size=7,
                last=(i == 6 - 1),
                layer_scale=1e-5,
                ct_size=2,
                do_propagation=True,
                )
            for i in range(4)])

        self.blocks2 = nn.ModuleList([
            DSWIA(dim=512,
                num_heads=8,
                mlp_ratio=4,
                qkv_bias=True,
                qk_scale=None,
                drop=0.,
                attn_drop=0.,
                drop_path=nn.Identity(),
                sr_ratio=1.,
                window_size=4,
                last=(i == 6 - 1),
                layer_scale=1e-5,
                ct_size=2,
                do_propagation=True,
                )
            for i in range(4)])

        self.Fusion = Fusion(self.channels[3], 56)

        self.window_size = 7

        self.to_patch_embedding_c0 = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (p1 p2 c) h w ', p1=2, p2=2)
        )
        self.to_patch_embedding_c1 = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (p1 p2 c) h w ', p1=2, p2=2)
        )
        self.re_patch_embedding_c0 = nn.Sequential(
            Rearrange('b (p1 p2 c) h w -> b c (h p1) (w p2)', p1=2, p2=2, c=64)
        )
        self.re_patch_embedding_c1 = nn.Sequential(
            Rearrange('b (p1 p2 c) h w -> b c (h p1) (w p2)', p1=2, p2=2, c=128)
        )
        self.window_size4 = 2
        self.window_size3 = 4
        self.window_size2 = 4
        self.window_size1 = 7
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        # if grayscale input, convert to 3 channels
        if x.size()[1] == 1:
            x = self.conv_1cto3c(x)

        # transformer backbone as encoder
        x1, x2, x3, x4 = self.backbone(x)

        y1 = x1
        y2 = x2
        y3 = x3
        y1 = self.to_patch_embedding_c0(y1)
        y2 = self.to_patch_embedding_c1(y2)
        # 对张量进行边界填充
        y2 = F.pad(y2, (1, 1, 1, 1))  #
        x4 = F.pad(x4, (1, 0, 1, 0))  #
        y3 = F.pad(y3, (1, 1, 1, 1))  #
        # chunks3 = torch.chunk(y3, 5, dim=1)
        # updated_y3 = torch.zeros_like(y3)
        B1, C1, H1, W1 = y1.shape  # B 4*64=256 28 28
        B3, C3, H3, W3 = y3.shape  # B 320 16 16
        updated_x3 = torch.zeros_like(y3)

        y1 = window_partition(y1, self.window_size1)  #   B 256 28 28-->B*16 256 7 7

        for idx, (blk) in enumerate(self.blocks):  # DSWIA
            chunks3 = torch.chunk(y3, 5, dim=1)  # B 64 16 16
            selected_indices3 = [(idx + j) % 5 for j in range(4)]
            selected_features3 = torch.cat([chunks3[idx] for idx in selected_indices3], dim=1)
            selected_features3 = window_partition(selected_features3, self.window_size3)
            y1, updated_features3 = blk(y1, selected_features3)  #
            updated_features3 = window_reverse(updated_features3, self.window_size3, 16, 16, B3)  #
            for i, update_idx in enumerate(selected_indices3):  #
                start = update_idx * 64
                end = start + 64
                updated_x3[:, start:end, :, :] = updated_features3[:, i * 64:(i + 1) * 64, :, :]
        y3 = updated_x3  # B 320 16 16

        y1 = window_reverse(y1, self.window_size1, H1, W1, B1)  # B1 4*64=256 28 28

        B2, C2, H2, W2 = y2.shape  # B2 4*128 16 16
        B4, C4, H4, W4 = x4.shape  # B4 512 8 8
        y2 = window_partition(y2, self.window_size2)
        x4 = window_partition(x4, self.window_size4)
        for bn, (blk) in enumerate(self.blocks2):
            y2, x4 = blk(y2, x4)
        y2 = window_reverse(y2, self.window_size2, H2, W2, B2)
        x4 = window_reverse(x4, self.window_size4, H4, W4, B4)
        #
        x4 = x4[:, :, 1:8, 1:8]  # (B, 512, 7, 7)
        y3 = y3[:, :, 1:-1, 1:-1]  # y3: (B, 320, 18,18) → (B, 320, 16,16)
        y2 = y2[:, :, 1:-1, 1:-1]  # (B, 128, 16,16) → (B, 128, 14,14)
        y1 = self.re_patch_embedding_c0(y1)  # y1: (B, 256,14,14) → (B, 64,56,56)
        y2 = self.re_patch_embedding_c1(y2)  # y2: (B, 128,14,14) → (B, 32,28,28)

        # decoder
        x1_o, x2_o, x3_o, x4_o = self.decoder(x4, [x3, x2, x1], [y3, y2, y1])

        x4_o, y1 = self.Fusion(x4_o, y1)  #

        p1 = self.out_head1(x4_o)
        p2 = self.out_head2(x3_o)
        p3 = self.out_head3(x2_o)
        # p4 = self.out_head4(x1_o)
        p4 = self.out_head4(y1)

        p1 = F.interpolate(p1, scale_factor=4, mode='bilinear')
        p4 = F.interpolate(p4, scale_factor=4, mode='bilinear')

        p2 = F.interpolate(p2, scale_factor=8, mode='bilinear')
        p3 = F.interpolate(p3, scale_factor=16, mode='bilinear')


        return p1, p2, p3, p4


if __name__ == '__main__':
    model = PVT_PMSFINet().cuda()
    input_tensor = torch.randn(1, 3, 352, 352).cuda()

    p1, p2, p3, p4 = model(input_tensor)
    print(p1.size(), p2.size(), p3.size(), p4.size())
