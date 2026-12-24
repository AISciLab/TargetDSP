from __future__ import annotations

import torch
from torch import Tensor, nn


class GatedGeneSelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1, ffn_mult: int = 4) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim), nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(dim)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch_size, num_tokens, _ = x.shape
        return x.reshape(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        h: Tensor,
        gate: Tensor,
        gene_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if h.ndim != 3:
            raise ValueError(f"h must be [B,Q,D], got {tuple(h.shape)}")
        if gate.shape != (h.shape[0], h.shape[-1]):
            raise ValueError(f"gate must be [B,D] with shape {(h.shape[0], h.shape[-1])}, got {tuple(gate.shape)}")

        feature_gate = gate.unsqueeze(1)
        q = self.q_proj(h) * feature_gate
        k = self.k_proj(h) * feature_gate
        v = self.v_proj(h)

        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        attention_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if gene_mask is not None:
            attention_scores = attention_scores.masked_fill(~gene_mask[:, None, None, :], -1e9)

        attention_weights = self.attn_dropout(torch.softmax(attention_scores, dim=-1))
        attention_output = torch.matmul(attention_weights, v).transpose(1, 2).reshape_as(h)
        h = self.attn_norm(h + self.out_proj(attention_output))
        h = self.ffn_norm(h + self.ffn(h))
        if gene_mask is not None:
            h = h.masked_fill(~gene_mask.unsqueeze(-1), 0.0)
        return h, attention_weights


def _build_scalar_encoder(hidden: int, dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))


class CellEncoder(nn.Module):
    def __init__(self, expr_dim: int, num_gene_embeddings: int, config):
        super().__init__()
        dim = config.gene_dim
        self.gene_id_embedding = nn.Embedding(num_gene_embeddings, dim)
        self.dep_value_mlp = _build_scalar_encoder(config.dep_hidden_dim, dim, config.dropout)
        self.expr_value_mlp = _build_scalar_encoder(config.gene_expr_hidden_dim, dim, config.dropout)
        self.input_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(config.dropout)
        self.global_expr_mlp = nn.Sequential(
            nn.Linear(expr_dim, config.expr_hidden_dim), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(config.expr_hidden_dim, dim), nn.LayerNorm(dim),
        )
        self.gate_proj = nn.Linear(dim, dim)
        nn.init.constant_(self.gate_proj.bias, config.gate_bias_init)
        self.layers = nn.ModuleList(
            GatedGeneSelfAttentionBlock(dim, config.gene_heads, config.dropout, config.gene_ffn_mult)
            for _ in range(config.gene_layers)
        )

    def forward(
        self, expr_vector: Tensor, dep_values: Tensor, gene_ids: Tensor,
        gene_expr_values: Tensor, gene_mask: Tensor | None = None, return_aux: bool = False,
    ):
        if gene_ids.shape != dep_values.shape or gene_expr_values.shape != dep_values.shape:
            raise ValueError("Gene IDs, dependency and expression must have the same [batch, genes] shape")
        dependency = torch.nan_to_num(dep_values.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)
        gene_expression = torch.nan_to_num(gene_expr_values.float(), nan=0.0, posinf=0.0, neginf=0.0)
        embedding_ids = gene_ids.long().clamp(0, self.gene_id_embedding.num_embeddings - 1)
        tokens = (
            self.gene_id_embedding(embedding_ids)
            + self.dep_value_mlp(dependency.unsqueeze(-1))
            + self.expr_value_mlp(gene_expression.unsqueeze(-1))
        )
        h = self.dropout(self.input_norm(tokens))
        if gene_mask is not None:
            if gene_mask.shape != dependency.shape:
                raise ValueError("gene_mask must match dep_values")
            h = h.masked_fill(~gene_mask.unsqueeze(-1), 0.0)

        gate = torch.sigmoid(self.gate_proj(self.global_expr_mlp(expr_vector.float())))
        for layer in self.layers:
            h, attention = layer(h, gate, gene_mask)
        if return_aux:
            return h, {"gene_gate": gate, "gene_attn": attention}
        return h


def pool_cell_tokens(tokens: Tensor, mask: Tensor) -> Tensor:
    if not mask.any(dim=1).all():
        raise ValueError("Cell has no valid dependency tokens")
    weights = mask.to(tokens.dtype).unsqueeze(-1)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1)
