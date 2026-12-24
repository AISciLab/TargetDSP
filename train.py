from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.drug_response_dataset import (
    DrugFeatureStore, DrugCellFeatureStore, DrugResponseDataset, load_drug_spectra, load_expression_matrix,
    load_unimol_features, load_gene_tokens, get_pair_ids, get_response_column,
)
from models import TargetDSP, TargetDSPConfig
from scripts.common import compute_metrics, resolve_device, save_best_checkpoint, save_json, set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train TargetDSP with expression-gated genes and drug-to-gene attention.",
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    paths = parser.add_argument_group("Data and output")
    paths.add_argument("--triples_csv", default="data/new_CTRP_label_ms_depen.csv", help="Drug/cell labels")
    paths.add_argument("--drug_to_spectra_pkl", default="outputs/processed/drug_to_spectra.pkl", help="Raw MS/MS")
    paths.add_argument("--drug_feature_pt", default="data/unimol_cls/drug_features.pt", help="Uni-Mol CLS")
    paths.add_argument("--expr_path", required=True, help="Global expression CSV")
    paths.add_argument("--token_pt", required=True, help="Gene tokens in dependency order")
    paths.add_argument("--output_dir", default="outputs/our_model", help="Parent of timestamped runs")

    training = parser.add_argument_group("Training")
    training.add_argument("--batch_size", type=int, default=64, help="Samples per batch")
    training.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate")
    training.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay")
    training.add_argument("--grad_clip", type=float, default=5.0, help="Maximum gradient norm")
    training.add_argument("--epochs", type=int, default=300, help="Maximum epochs")
    training.add_argument("--patience", type=int, default=50, help="Epochs without validation RMSE improvement")
    training.add_argument("--num_runs", type=int, default=20, help="Independent random splits")
    training.add_argument("--seed", type=int, help="First seed, incremented per run. Omit for random seeds")
    training.add_argument("--device", default="cuda", help="cpu, cuda or cuda:N")
    training.add_argument("--num_workers", type=int, default=0, help="DataLoader worker count")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.epochs, args.patience, args.num_runs, args.lr, args.grad_clip) <= 0:
        parser.error("Training counts, lr and grad_clip must be positive")
    if args.num_workers < 0 or args.weight_decay < 0:
        parser.error("num_workers and weight_decay must be nonnegative")
    if args.seed is not None and not 0 <= args.seed <= 2**32 - args.num_runs:
        parser.error("Each run seed must fit in an unsigned 32-bit integer")
    return args


def load_training_data(args, config, device):
    spectra = load_drug_spectra(args.drug_to_spectra_pkl)
    unimol = load_unimol_features(args.drug_feature_pt)
    expr_index, expr, _ = load_expression_matrix(args.expr_path)
    tokens = load_gene_tokens(args.token_pt, config.num_genes)
    cells = [c for c in tokens["master_ccl_ids"] if c in expr_index]
    drugs = sorted(spectra.keys() & unimol.keys())

    frame = pd.read_csv(args.triples_csv)
    drug_ids, cell_ids = get_pair_ids(frame)
    eligible = drug_ids.isin(drugs) & cell_ids.isin(cells) & frame[get_response_column(frame)].notna()
    if not eligible.any():
        raise ValueError("No usable samples after checking drug and cell features")
    used_drugs = sorted(drug_ids[eligible].unique())
    drug_store = DrugFeatureStore(spectra, unimol, used_drugs, config.num_peaks, device)
    feature_store = DrugCellFeatureStore(drug_store, cells, expr_index, expr, tokens)
    print(f"Using {eligible.sum()}/{len(frame)} samples, {len(used_drugs)} drugs, {len(cells)} cells")
    frame = frame.loc[eligible].reset_index(drop=True)
    return frame, DrugResponseDataset(frame, feature_store, config.num_spectra), feature_store


def build_split_loaders(frame, dataset, args, run_dir):
    n = len(frame)
    num_train, num_valid = int(n * 0.8), int(n * 0.1)
    if not num_valid:
        raise ValueError("At least 10 usable samples are required for the 80/10/10 split")
    order = np.random.default_rng(args.seed).permutation(n)
    split = np.full(n, "test", dtype=object)
    split[order[:num_train]] = "train"
    split[order[num_train:num_train + num_valid]] = "valid"
    table = frame.assign(split=split)
    for filename in ("eligible_triples.csv", "split_used.csv"):
        table.to_csv(run_dir / filename, index=False)

    loaders = []
    for name in ("train", "valid", "test"):
        rows = np.flatnonzero(split == name)
        table.iloc[rows].to_csv(run_dir / f"{name}.csv", index=False)
        loaders.append(DataLoader(
            Subset(dataset, rows.tolist()), batch_size=args.batch_size,
            shuffle=name == "train", num_workers=args.num_workers,
            drop_last=name == "train" and len(rows) > args.batch_size,
        ))
    return loaders


def train_one_epoch(model, loader, feature_store, optimizer, loss_fn, grad_clip, description):
    model.train()
    total = 0.0
    steps = 0
    with tqdm(loader, desc=description, leave=False) as progress:
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            pred = model(**feature_store.gather(batch))["pred"]
            loss = loss_fn(pred, batch["response"].to(feature_store.device))
            if not torch.isfinite(loss):
                tqdm.write("Skipping batch with non-finite loss")
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            steps += 1
            total += loss.item()
            progress.set_postfix(loss=total / steps)
    if not steps:
        raise RuntimeError("No training batch produced a finite loss")
    return total / steps


@torch.no_grad()
def evaluate(model, loader, feature_store, loss_fn):
    model.eval()
    labels, predictions, pairs, losses = [], [], [], []
    for batch in loader:
        pred = model(**feature_store.gather(batch))["pred"]
        y = batch["response"]
        losses.append(loss_fn(pred, y.to(feature_store.device)).item())
        labels.extend(y.tolist())
        predictions.extend(pred.cpu().tolist())
        pairs.extend(zip(batch["cell_line_id"], batch["master_cpd_id"]))
    scores = compute_metrics(labels, predictions)
    scores["loss"] = float(np.mean(losses))
    rows = pd.DataFrame(pairs, columns=["cell_line_id", "master_cpd_id"])
    return scores, rows.assign(y_true=labels, y_pred=predictions)


def train_one_run(args, config, data, run_dir, run_idx):
    frame, dataset, feature_store = data
    set_seed(args.seed)
    run_dir.mkdir()
    save_json(run_dir / "config.json", {**vars(args), "run_idx": run_idx, "model_config": vars(config)})
    train_loader, valid_loader, test_loader = build_split_loaders(frame, dataset, args, run_dir)
    model = TargetDSP(config=config, **feature_store.input_dims).to(feature_store.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    best_epoch, best_rmse = 0, float("inf")
    best_path = run_dir / "best_model.pt"
    log = []
    for epoch in range(1, args.epochs + 1):
        description = f"run {run_idx} epoch {epoch}"
        loss = train_one_epoch(model, train_loader, feature_store, optimizer, loss_fn, args.grad_clip, description)
        scores, _ = evaluate(model, valid_loader, feature_store, loss_fn)
        log.append({
            "epoch": epoch, "lr": args.lr, "train_loss": loss,
            **{f"valid_{key}": value for key, value in scores.items()},
        })
        pd.DataFrame(log).to_csv(run_dir / "training_log.csv", index=False)
        print(f"{description}  train_loss={loss:.6f}  valid_rmse={scores['rmse']:.6f}")
        if scores["rmse"] < best_rmse:
            best_rmse = scores["rmse"]
            best_epoch = epoch
            save_best_checkpoint(best_path, model, args, run_idx, epoch, loss, scores)
        elif epoch - best_epoch >= args.patience:
            break

    state = torch.load(best_path, map_location="cpu", weights_only=True)["model_state"]
    model.load_state_dict(state, strict=True)
    scores, predictions = evaluate(model, test_loader, feature_store, loss_fn)
    scores.update(run_idx=run_idx, seed=args.seed, best_valid_rmse=best_rmse)
    save_json(run_dir / "metrics.json", scores)
    predictions.to_csv(run_dir / "predictions_test.csv", index=False)
    return scores


def summarize_runs(rows, output_dir):
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "runs_summary.csv", index=False)
    summary = {}
    for name in ("mse", "rmse", "mae", "medae", "maxae", "r2", "pearson", "spearman", "loss"):
        values = table[name].dropna()
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary[name] = {"mean": mean, "std": std, "mean_std": f"{mean:.6f}+/-{std:.6f}"}
    save_json(output_dir / "metrics_summary.json", summary)


def run(args, config=TargetDSPConfig()):
    device = resolve_device(args.device)
    data = load_training_data(args, config, device)
    root = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    root.mkdir(parents=True)
    rng = random.SystemRandom()
    seeds = [args.seed + i if args.seed is not None else rng.randrange(1, 2**31 - 1)
             for i in range(args.num_runs)]
    settings = dict(vars(args), device=str(device), split_strategy="random", eval_ms_sample_mode="random")
    save_json(root / "config.json", {**settings, "model_config": vars(config), "run_seeds": seeds})
    save_json(root / "run_seeds.json", [{"run_idx": i, "seed": seed} for i, seed in enumerate(seeds, 1)])
    rows = []
    for i, seed in enumerate(seeds, 1):
        run_dir = root / f"run_{i:02d}_seed_{seed}"
        run_args = argparse.Namespace(**{**settings, "seed": seed})
        rows.append(train_one_run(run_args, config, data, run_dir, i))
        summarize_runs(rows, root)
    print(f"Results saved to {root}")
    return root


if __name__ == "__main__":
    run(parse_args())
