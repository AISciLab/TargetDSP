from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from .cell_encoder import CellEncoder
from .drug_encoder import DrugEncoder


@dataclass(frozen=True)
class TargetDSPConfig:
    num_spectra: int = 8
    num_peaks: int = 64
    num_genes: int = 93

    ms_hidden_dim: int = 128
    ms_num_heads: int = 4
    ms_num_layers: int = 2
    position_scale: float = 1.0
    unimol_hidden_dim: int = 256
    unimol_out_dim: int = 256
    fusion_hidden: int = 256
    drug_fusion_dim: int = 256

    gene_dim: int = 256
    expr_hidden_dim: int = 512
    dep_hidden_dim: int = 128
    gene_expr_hidden_dim: int = 128
    gate_bias_init: float = 1.0
    gene_layers: int = 3
    gene_heads: int = 4
    gene_ffn_mult: int = 4

    fusion_attn_heads: int = 4
    fusion_cross_attn_layers: int = 1
    fusion_ffn_mult: int = 4
    dropout: float = 0.1

    def __post_init__(self):
        if min(self.num_spectra, self.num_peaks, self.num_genes) < 1:
            raise ValueError("Spectrum, peak and gene counts must be positive")
        if min(self.ms_num_layers, self.gene_layers, self.fusion_cross_attn_layers) < 1:
            raise ValueError("Each encoder and the cross-attention block need at least one layer")


class DrugGeneCrossAttentionBlock(nn.Module):
    def __init__(self, config: TargetDSPConfig):
        super().__init__()
        dim = config.gene_dim
        self.cross_attn = nn.MultiheadAttention(
            dim, config.fusion_attn_heads, dropout=config.dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(dim)
        hidden = dim * config.fusion_ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(hidden, dim), nn.Dropout(config.dropout),
        )
        self.ffn_norm = nn.LayerNorm(dim)

    def forward(self, drug_token, gene_tokens, padding_mask, need_weights):
        update, weights = self.cross_attn(
            drug_token, gene_tokens, gene_tokens, key_padding_mask=padding_mask,
            need_weights=need_weights, average_attn_weights=True,
        )
        token = self.cross_norm(drug_token + update)
        return self.ffn_norm(token + self.ffn(token)), weights


class DrugResponseHead(nn.Module):
    def __init__(self, config: TargetDSPConfig):
        super().__init__()
        dim = config.gene_dim
        self.drug_to_token = nn.Sequential(
            nn.Linear(config.drug_fusion_dim, dim), nn.LayerNorm(dim),
            nn.GELU(), nn.Dropout(config.dropout),
        )
        self.layers = nn.ModuleList(
            DrugGeneCrossAttentionBlock(config) for _ in range(config.fusion_cross_attn_layers)
        )
        self.head = nn.Sequential(
            nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(config.dropout),
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, drug_token: Tensor, gene_tokens: Tensor, gene_mask: Tensor | None, return_aux: bool):
        padding_mask = None if gene_mask is None else ~gene_mask
        for i, layer in enumerate(self.layers):
            need_weights = return_aux and i == len(self.layers) - 1
            drug_token, cross_attention = layer(drug_token, gene_tokens, padding_mask, need_weights)
        fused_token = drug_token.squeeze(1)
        return self.head(fused_token).squeeze(-1), fused_token, cross_attention


class TargetDSP(nn.Module):
    def __init__(
        self, *, unimol_input_dim: int, expr_dim: int, num_gene_embeddings: int,
        config: TargetDSPConfig = TargetDSPConfig(),
    ) -> None:
        super().__init__()
        self.config = config
        self.input_dims = dict(
            unimol_input_dim=unimol_input_dim, expr_dim=expr_dim, num_gene_embeddings=num_gene_embeddings
        )
        self.drug_encoder = DrugEncoder(unimol_input_dim, config)
        self.cell_encoder = CellEncoder(expr_dim, num_gene_embeddings, config)
        self.readout = DrugResponseHead(config)

    def forward(
        self,
        peak_features: Tensor,
        mz_positions: Tensor,
        peak_mask: Tensor,
        spectrum_mask: Tensor,
        unimol_cls: Tensor,
        expr_vector: Tensor,
        dep_values: Tensor,
        gene_ids: Tensor,
        gene_expr_values: Tensor,
        gene_mask: Tensor | None = None,
        return_aux: bool = False,
    ) -> dict:
        drug_features = self.drug_encoder(peak_features, mz_positions, peak_mask, spectrum_mask, unimol_cls)
        drug_token = self.readout.drug_to_token(drug_features["drug_emb"]).unsqueeze(1)
        if gene_mask is not None:
            gene_mask = gene_mask.to(device=gene_ids.device).bool()
        cell_output = self.cell_encoder(
            expr_vector, dep_values, gene_ids, gene_expr_values, gene_mask, return_aux=return_aux
        )
        gene_tokens, cell_aux = cell_output if return_aux else (cell_output, {})
        prediction, fused_token, cross_attention = self.readout(drug_token, gene_tokens, gene_mask, return_aux)
        if not return_aux:
            return {"pred": prediction}

        return {
            "pred": prediction,
            **drug_features,
            **cell_aux,
            "fusion_readout": "drug_cross_attn",
            "cell_query_tokens": gene_tokens,
            "cross_attn_weights": cross_attention,
            "drug_fused_token": fused_token,
            "fused_token": fused_token,
            "query_fused_token": None,
            "gene_pool_weights": None,
        }
