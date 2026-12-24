from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset


def normalize_id(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if np.isfinite(number) and number.is_integer():
        return str(int(number))
    return text


def first_existing(columns, candidates):
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(f"None of columns {candidates} found.")


def load_drug_spectra(path):
    with Path(path).open("rb") as handle:
        raw = pickle.load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected drug-to-spectra mapping: {path}")
    spectra = {normalize_id(k): v for k, v in raw.items() if isinstance(v, list) and v}
    if not spectra:
        raise ValueError(f"No usable spectra found: {path}")
    return spectra


def load_unimol_features(path):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Expected drug-to-Uni-Mol feature mapping: {path}")
    features = {normalize_id(k): v for k, v in raw.items()}
    if len(features) != len(raw):
        warnings.warn("Duplicate drug IDs after normalization, keeping last entry", RuntimeWarning)
    return features


def extract_unimol_cls(feature, drug_id: str) -> Tensor:
    if isinstance(feature, dict):
        keys = ("cls_emb", "cls_repr", "cls_reprs", "unimol_cls", "drug_emb",
                "embedding", "feature", "features", "repr")
        feature = feature[first_existing(feature, keys)]
    vector = torch.as_tensor(feature, dtype=torch.float32)
    if vector.ndim == 2 and vector.shape[0] == 1:
        vector = vector[0]
    if vector.ndim != 1:
        raise ValueError(f"Expected [D] or [1, D] Uni-Mol vector for drug {drug_id}")
    return vector


def load_expression_matrix(path, *, strict=False):
    df = pd.read_csv(path, encoding="utf-8-sig")
    metadata = {
        "DATASET", "dataset", "CELL_LINE_NAME", "cell_line_name",
        "master_ccl_id", "SANGER_MODEL_ID", "ModelID", "model_id",
    }
    cell_col = first_existing(df.columns, ["master_ccl_id", "SANGER_MODEL_ID", df.columns[0]])
    cells = df[cell_col].map(normalize_id).tolist()
    genes = df.drop(columns=list(metadata | {cell_col}), errors="ignore").apply(pd.to_numeric, errors="coerce")
    if strict:
        if len(set(cells)) != len(cells) or genes.columns.has_duplicates:
            raise ValueError(f"Duplicate expression IDs or gene columns: {path}")
        if genes.isna().any().any():
            raise ValueError(f"Missing expression values: {path}")
    else:
        genes = genes.fillna(0.0)
    expr = torch.from_numpy(genes.to_numpy(dtype=np.float32))
    if not torch.isfinite(expr).all():
        raise ValueError(f"Non-finite expression matrix: {path}")
    return {c: i for i, c in enumerate(cells)}, expr, list(genes.columns)


def load_gene_tokens(path, num_genes):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    required = {"master_ccl_ids", "gene_ids", "expr_values", "dep_values", "gene_vocab", "id_to_gene"}
    missing = required.difference(raw)
    if missing:
        raise ValueError(f"Missing token fields: {sorted(missing)}")
    cells = [normalize_id(v) for v in raw["master_ccl_ids"]]
    dep = raw["dep_values"].float()
    if dep.ndim != 2 or dep.shape[0] != len(cells) or not 0 < num_genes <= dep.shape[1]:
        raise ValueError(f"Cannot select {num_genes} tokens for {len(cells)} cells from {tuple(dep.shape)}")
    for key in ("expr_values", "gene_ids"):
        if raw[key].shape != dep.shape:
            raise ValueError(f"{key} and dep_values must have the same shape")
    dep = dep[:, :num_genes]
    mask = torch.isfinite(dep)
    if not mask.all():
        warnings.warn(f"Masking {int((~mask).sum())} invalid dependency values", RuntimeWarning)
    return {
        "master_ccl_ids": cells, "cell_to_idx": {c: i for i, c in enumerate(cells)},
        "gene_ids": raw["gene_ids"][:, :num_genes].long(),
        "expr_values": raw["expr_values"][:, :num_genes],
        "dep_values": dep.masked_fill(~mask, 0.0), "dep_mask": mask,
        "gene_vocab": raw["gene_vocab"], "id_to_gene": raw["id_to_gene"],
    }


def resolve_input_path(cli, train_args, key):
    value = cli or train_args.get(key)
    if not value or not Path(value).is_file():
        raise FileNotFoundError(f"{key} file not found: {value!r}")
    return Path(value)


def select_cell_features(cell_ids, expr_index, expr, tokens):
    rows = [tokens["cell_to_idx"][cell] for cell in cell_ids]
    return {
        "expr_vector": expr[[expr_index[cell] for cell in cell_ids]],
        "gene_ids": tokens["gene_ids"][rows],
        "dep_values": tokens["dep_values"][rows],
        "gene_expr_values": tokens["expr_values"][rows],
        "gene_mask": tokens["dep_mask"][rows],
    }


def load_aligned_cell_features(args, train_args, num_genes, *, strict=False):
    expr_path = resolve_input_path(args.expr_path, train_args, "expr_path")
    token_path = resolve_input_path(args.token_pt, train_args, "token_pt")
    ref_expr = resolve_input_path(args.reference_expr_path, train_args, "expr_path")
    ref_token = resolve_input_path(args.reference_token_pt, train_args, "token_pt")
    index, expr, genes = load_expression_matrix(expr_path, strict=strict)
    ref_genes = genes
    if not expr_path.samefile(ref_expr):
        _, _, ref_genes = load_expression_matrix(ref_expr, strict=strict)
    if len(set(genes)) != len(genes) or set(genes) != set(ref_genes):
        raise ValueError("Expression columns differ from training reference")
    if genes != ref_genes:
        col_index = {gene: i for i, gene in enumerate(genes)}
        expr = expr[:, [col_index[gene] for gene in ref_genes]]

    tokens = load_gene_tokens(token_path, num_genes)
    reference = tokens if token_path.samefile(ref_token) else load_gene_tokens(ref_token, num_genes)
    if len(tokens["cell_to_idx"]) != len(tokens["master_ccl_ids"]):
        raise ValueError("Duplicate token cell IDs")
    if tokens["gene_vocab"] != reference["gene_vocab"]:
        raise ValueError("Gene ID vocabulary differs from training reference")
    expected = reference["gene_ids"][0].sort().values
    for data in (tokens, reference):
        if expected.unique().numel() != num_genes or not (data["gene_ids"].sort(dim=1).values == expected).all():
            raise ValueError("Token gene sets differ from training reference or contain duplicates")
    return index, expr, tokens, genes != ref_genes


def _pack_peaks(spectra, drug_ids, count, num_peaks):
    features = np.zeros((count, num_peaks, 2), dtype=np.float32)
    positions = np.zeros((count, num_peaks), dtype=np.float32)
    mask = np.zeros((count, num_peaks), dtype=bool)
    row = 0
    for drug in drug_ids:
        for spectrum in spectra[drug]:
            mz = np.asarray(spectrum.get("mzs", []), dtype=np.float32)
            intensity = np.asarray(spectrum.get("intensities", []), dtype=np.float32)
            if mz.shape != intensity.shape or mz.ndim != 1:
                raise ValueError(f"Invalid m/z or intensity array for drug {drug}")
            if len(mz) > num_peaks:
                top = np.argpartition(-intensity, num_peaks - 1)[:num_peaks]
                order = top[np.argsort(mz[top])]
                mz, intensity = mz[order], intensity[order]
            n = len(mz)
            positions[row, :n] = mz
            features[row, :n, 0] = intensity
            features[row, :n, 1] = np.sqrt(np.clip(intensity, 0, None))
            mask[row, :n] = True
            row += 1
    return features, positions, mask


class DrugFeatureStore:
    def __init__(self, spectra, unimol, drug_ids, num_peaks, device):
        if not drug_ids:
            raise ValueError("No overlapping drug IDs")
        self.drug_index = {drug: i for i, drug in enumerate(drug_ids)}
        self.spectrum_counts = [len(spectra[d]) for d in drug_ids]
        if min(self.spectrum_counts) < 1:
            raise ValueError("Each drug must have at least one spectrum")
        counts = torch.tensor(self.spectrum_counts, device=device)
        self.spectrum_offsets = counts.cumsum(dim=0) - counts
        self.spectrum_counts_tensor = counts
        packed = _pack_peaks(spectra, drug_ids, sum(self.spectrum_counts), num_peaks)
        self.peak_features, self.mz_positions, self.peak_mask = (torch.from_numpy(x).to(device) for x in packed)
        self.unimol_cls = torch.stack([extract_unimol_cls(unimol[d], d) for d in drug_ids]).to(device)

    def select_spectra(self, drug_idx, spectrum_indices):
        valid = spectrum_indices < self.spectrum_counts_tensor[drug_idx, None]
        rows = self.spectrum_offsets[drug_idx, None] + spectrum_indices.masked_fill(~valid, 0)
        peak_mask = self.peak_mask[rows] & valid.unsqueeze(-1)
        return {
            "peak_features": self.peak_features[rows],
            "mz_positions": self.mz_positions[rows],
            "peak_mask": peak_mask,
            "spectrum_mask": peak_mask.any(dim=-1),
            "unimol_cls": self.unimol_cls[drug_idx],
        }

    def select_first_spectra(self, num_spectra):
        device = self.unimol_cls.device
        return self.select_spectra(
            torch.arange(len(self.drug_index), device=device), torch.arange(num_spectra, device=device)[None, :]
        )


class DrugCellFeatureStore:
    def __init__(self, drugs: DrugFeatureStore, cell_ids, expr_index, expr, tokens):
        if not cell_ids:
            raise ValueError("No overlapping cells between expression matrix and token file")
        self.drugs = drugs
        self.device = drugs.unimol_cls.device
        self.cell_index = {cell: i for i, cell in enumerate(cell_ids)}
        cells = select_cell_features(cell_ids, expr_index, expr, tokens)
        self.input_dims = {
            "unimol_input_dim": drugs.unimol_cls.shape[1],
            "expr_dim": expr.shape[1],
            "num_gene_embeddings": max(len(tokens["gene_vocab"]), int(cells["gene_ids"].max()) + 1),
        }
        self.cells = {name: tensor.to(self.device) for name, tensor in cells.items()}

    def gather(self, batch):
        drug_idx = batch["drug_idx"].to(self.device)
        cell_idx = batch["cell_idx"].to(self.device)
        spectra = batch["spectrum_indices"].to(self.device)
        return {
            **self.drugs.select_spectra(drug_idx, spectra),
            **{name: tensor[cell_idx] for name, tensor in self.cells.items()},
        }


def get_pair_ids(frame):
    drug_col = first_existing(frame.columns, ["master_cpd_id", "Drug", "drug_id"])
    cell_col = first_existing(frame.columns, ["cell_line_id", "patient", "master_ccl_id"])
    return frame[drug_col].map(normalize_id), frame[cell_col].map(normalize_id)


def get_response_column(frame):
    return first_existing(frame.columns, ["auc", "response", "label"])


class DrugResponseDataset(Dataset):
    def __init__(self, frame, feature_store, num_spectra: int, mode: str = "random"):
        if mode not in {"random", "fixed_first"} or num_spectra < 1:
            raise ValueError("Expected a positive spectrum count and random or fixed_first sampling")
        drugs, cells = get_pair_ids(frame)
        self.drug_ids, self.cell_ids = drugs.tolist(), cells.tolist()
        self.drug_idx = [feature_store.drugs.drug_index[d] for d in self.drug_ids]
        self.cell_idx = [feature_store.cell_index[c] for c in self.cell_ids]
        self.responses = torch.tensor(frame[get_response_column(frame)].to_numpy(dtype=float), dtype=torch.float32)
        self.spectrum_counts = feature_store.drugs.spectrum_counts
        self.num_spectra = num_spectra
        self.mode = mode

    def __len__(self):
        return len(self.drug_ids)

    def __getitem__(self, idx):
        drug = self.drug_idx[idx]
        n = self.spectrum_counts[drug]
        indices = np.arange(self.num_spectra, dtype=np.int64)
        if self.mode == "random":
            take = min(n, self.num_spectra)
            indices[:take] = np.random.choice(n, size=take, replace=False)
        return {
            "drug_idx": drug,
            "cell_idx": self.cell_idx[idx],
            "spectrum_indices": torch.from_numpy(indices),
            "response": self.responses[idx],
            "master_cpd_id": self.drug_ids[idx],
            "cell_line_id": self.cell_ids[idx],
        }
