import math

import torch
from torch import Tensor, nn


def _mask_fill_value(dtype: torch.dtype) -> float:
    return -1e4 if dtype == torch.float16 else torch.finfo(dtype).min


def apply_continuous_rope(q, k, positions, base=10000.0, position_scale=1.0):
    if q.size(-1) % 2 != 0:
        raise ValueError("head_dim must be even for RoPE.")
    d = q.size(-1)
    pos = positions.to(q.dtype) / float(position_scale)
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2, device=q.device, dtype=q.dtype) / d))
    angles = pos[:, None, :, None] * inv_freq[None, None, None, :]
    cos, sin = angles.cos(), angles.sin()

    def rotate(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out

    return rotate(q), rotate(k)


class MzRoPESelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.1, position_scale=1.0):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even.")
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.position_scale = position_scale

    def forward(self, x, mz_positions, mask):
        batch_size, num_peaks, hidden_dim = x.shape
        qkv = self.qkv(x).view(batch_size, num_peaks, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_continuous_rope(q, k, mz_positions, position_scale=self.position_scale)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask[:, None, None, :], _mask_fill_value(scores.dtype))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.where(mask[:, None, None, :], attn, torch.zeros_like(attn))
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).contiguous().view(batch_size, num_peaks, hidden_dim)
        return self.out(out)


class MzRoPETransformerBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.1, position_scale=1.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = MzRoPESelfAttention(hidden_dim, num_heads, dropout, position_scale)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim), nn.Dropout(dropout),
        )

    def forward(self, x, mz_positions, mask):
        x = x + self.attn(self.norm1(x), mz_positions, mask)
        x = x + self.ffn(self.norm2(x))
        return x


class MaskedAttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, x, mask):
        scores = self.score(x).squeeze(-1)
        scores = scores.masked_fill(~mask, _mask_fill_value(scores.dtype))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.where(mask, attn, torch.zeros_like(attn))
        pooled = torch.sum(x * attn.unsqueeze(-1), dim=1)
        return pooled, attn


class SpectrumEncoder(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, num_heads=4, num_layers=2, dropout=0.1, position_scale=1.0):
        super().__init__()
        self.peak_embed = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.blocks = nn.ModuleList(
            [MzRoPETransformerBlock(hidden_dim, num_heads, dropout, position_scale) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.attn_pool = MaskedAttentionPooling(hidden_dim)

    def forward(self, peak_features, mz_positions, peak_mask):
        x = self.peak_embed(peak_features)
        for block in self.blocks:
            x = block(x, mz_positions, peak_mask)
        x = self.norm(x)
        return self.attn_pool(x, peak_mask)


class DrugEncoder(nn.Module):
    def __init__(self, unimol_input_dim: int, config):
        super().__init__()
        self.spectrum_encoder = SpectrumEncoder(
            input_dim=2, hidden_dim=config.ms_hidden_dim, num_heads=config.ms_num_heads,
            num_layers=config.ms_num_layers, dropout=config.dropout, position_scale=config.position_scale,
        )
        self.spectrum_pool = MaskedAttentionPooling(config.ms_hidden_dim)
        self.unimol_encoder = nn.Sequential(
            nn.Linear(unimol_input_dim, config.unimol_hidden_dim),
            nn.LayerNorm(config.unimol_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.unimol_hidden_dim, config.unimol_out_dim),
            nn.LayerNorm(config.unimol_out_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )
        self.fusion = nn.Sequential(
            nn.Linear(config.ms_hidden_dim + config.unimol_out_dim, config.fusion_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_hidden, config.drug_fusion_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

    def forward(
        self, peak_features: Tensor, mz_positions: Tensor, peak_mask: Tensor,
        spectrum_mask: Tensor, unimol_cls: Tensor,
    ) -> dict[str, Tensor]:
        batch_size, num_spectra, num_peaks, _ = peak_features.shape
        spectrum_embeddings, peak_attn = self.spectrum_encoder(
            peak_features.flatten(0, 1), mz_positions.flatten(0, 1), peak_mask.flatten(0, 1)
        )
        ms_embedding, spectrum_attn = self.spectrum_pool(
            spectrum_embeddings.reshape(batch_size, num_spectra, -1), spectrum_mask
        )
        structure_embedding = self.unimol_encoder(unimol_cls)
        return {
            "drug_emb": self.fusion(torch.cat([ms_embedding, structure_embedding], dim=-1)),
            "ms_drug_emb": ms_embedding,
            "unimol_drug_emb": structure_embedding,
            "peak_attn": peak_attn.reshape(batch_size, num_spectra, num_peaks),
            "spectrum_attn": spectrum_attn,
        }
