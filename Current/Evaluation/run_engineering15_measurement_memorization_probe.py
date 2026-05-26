"""Probe whether Engineering-15 Gao-noisy CCD measurements are learnable.

This script deliberately removes the radiative-transfer PDE, boundary condition,
and blackbody source reconstruction. It trains only regressors from the measured
5D detector coordinates to the noisy intensity values, then reports whether the
regressor learns the injected random noise rather than only the smooth clean
signal.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from Current.Models.ModelClassTorch2 import Pinns, init_xavier
from Current.Utils.inverse_measurement_io import load_inverse_measurement_bundle


DEFAULT_OUTPUT_DIR = Path("Reports/Chapter5_Inverse/engineering15_measurement_memorization_probe")


def _network_properties(hidden_layers: int, neurons: int, activation: str) -> dict[str, object]:
    return {
        "hidden_layers": int(hidden_layers),
        "neurons": int(neurons),
        "residual_parameter": 0.1,
        "kernel_regularizer": 2,
        "regularization_parameter": 0.0,
        "batch_size": 1,
        "epochs": 1,
        "activation": str(activation),
    }


@dataclass(frozen=True)
class ProbeSpec:
    label: str
    kind: str
    hidden_layers: int = 4
    neurons: int = 64
    train_size: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--detector-preset", default="GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY")
    parser.add_argument("--reference-name", default="REF_FORWARD_PINN_DATASET")
    parser.add_argument("--noise-level", type=float, default=80.0)
    parser.add_argument("--noise-model", default="gao_multiplicative")
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--adam-steps", type=int, default=2500)
    parser.add_argument("--adam-lr", type=float, default=1.0e-3)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lbfgs-max-iter", type=int, default=600)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or float(np.std(a)) <= 0.0 or float(np.std(b)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _metrics(
    *,
    label: str,
    kind: str,
    pred: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    train_seconds: float,
    param_count: int,
    train_size: int,
    final_train_mse: float,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    noise_delta = noisy - clean
    pred_clean_delta = pred - clean
    pred_noisy_delta = pred - noisy
    noise_energy = float(np.dot(noise_delta, noise_delta))
    noise_norm = float(np.linalg.norm(noise_delta))
    fit_norm = float(np.linalg.norm(pred_clean_delta))
    row = {
        "label": label,
        "kind": kind,
        "train_size": int(train_size),
        "parameter_count": int(param_count),
        "training_seconds": float(train_seconds),
        "final_train_mse": float(final_train_mse),
        "noise_floor_mse": float(np.mean(np.square(noise_delta))),
        "noise_floor_rmse": float(np.sqrt(np.mean(np.square(noise_delta)))),
        "mse_pred_noisy": float(np.mean(np.square(pred_noisy_delta))),
        "rmse_pred_noisy": float(np.sqrt(np.mean(np.square(pred_noisy_delta)))),
        "mse_pred_clean": float(np.mean(np.square(pred_clean_delta))),
        "rmse_pred_clean": float(np.sqrt(np.mean(np.square(pred_clean_delta)))),
        "alpha_noise_projection": (
            float(np.dot(pred_clean_delta, noise_delta) / noise_energy)
            if noise_energy > 1.0e-30
            else float("nan")
        ),
        "fitnoise_norm_over_noise_norm": fit_norm / noise_norm if noise_norm > 1.0e-30 else float("nan"),
        "corr_fitnoise_noise": _safe_corr(pred_clean_delta, noise_delta),
    }
    if extra:
        row.update(extra)
    return row


def _build_model(spec: ProbeSpec, device: torch.device, seed: int) -> nn.Module:
    if spec.kind == "mlp":
        model = Pinns(
            input_dimension=5,
            output_dimension=1,
            network_properties=_network_properties(spec.hidden_layers, spec.neurons, "swish"),
        )
        init_xavier(model)
        return model.to(device)
    raise ValueError(f"Unsupported probe kind: {spec.kind}")


def _infer_all(model: nn.Module, coords: torch.Tensor, batch_size: int) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(coords.shape[0]), int(batch_size)):
            end = min(start + int(batch_size), int(coords.shape[0]))
            outputs.append(model(coords[start:end]).detach().cpu().numpy().reshape(-1))
    return np.concatenate(outputs).astype(np.float64)


def _train_regressor(
    *,
    spec: ProbeSpec,
    coords_all: torch.Tensor,
    targets_all: torch.Tensor,
    clean: np.ndarray,
    noisy: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, object], dict[str, object]]:
    stable_offset = sum((idx + 1) * ord(ch) for idx, ch in enumerate(spec.label))
    seed = int(args.seed) + stable_offset % 100_000
    _set_seed(seed)
    model = _build_model(spec, device, seed)
    param_count = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    n_total = int(coords_all.shape[0])
    rng = np.random.default_rng(seed)
    if spec.train_size is None or int(spec.train_size) >= n_total:
        train_indices_np = np.arange(n_total, dtype=np.int64)
    else:
        train_indices_np = np.sort(rng.choice(n_total, size=int(spec.train_size), replace=False).astype(np.int64))
    train_indices = torch.tensor(train_indices_np, dtype=torch.long, device=device)
    coords_train = coords_all[train_indices]
    targets_train = targets_all[train_indices]

    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.adam_lr))
    batch_size = int(args.batch_size)
    start_time = time.time()
    losses: list[dict[str, object]] = []
    for step in range(1, int(args.adam_steps) + 1):
        if batch_size <= 0 or batch_size >= int(coords_train.shape[0]):
            batch_indices = torch.arange(int(coords_train.shape[0]), dtype=torch.long, device=device)
        else:
            choice = rng.choice(int(coords_train.shape[0]), size=batch_size, replace=False)
            batch_indices = torch.tensor(choice, dtype=torch.long, device=device)
        pred = model(coords_train[batch_indices]).reshape(-1)
        loss = torch.mean(torch.square(pred - targets_train[batch_indices]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step == int(args.adam_steps) or step % 250 == 0:
            losses.append({"stage": "adam", "step": step, "loss": float(loss.detach().cpu().item())})

    if int(args.lbfgs_max_iter) > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=0.5,
            max_iter=int(args.lbfgs_max_iter),
            history_size=100,
            tolerance_grad=1.0e-9,
            tolerance_change=1.0e-11,
            line_search_fn="strong_wolfe",
        )
        counter = {"step": 0}

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            pred_full = model(coords_train).reshape(-1)
            loss_full = torch.mean(torch.square(pred_full - targets_train))
            loss_full.backward()
            counter["step"] += 1
            if counter["step"] == 1 or counter["step"] % 100 == 0:
                losses.append(
                    {
                        "stage": "lbfgs",
                        "step": int(counter["step"]),
                        "loss": float(loss_full.detach().cpu().item()),
                    }
                )
            return loss_full

        lbfgs.step(closure)

    train_seconds = time.time() - start_time
    pred_all = _infer_all(model, coords_all, batch_size=4096)
    with torch.no_grad():
        final_train_mse = float(
            torch.mean(torch.square(model(coords_train).reshape(-1) - targets_train))
            .detach()
            .cpu()
            .item()
        )
    row = _metrics(
        label=spec.label,
        kind=spec.kind,
        pred=pred_all,
        clean=clean,
        noisy=noisy,
        train_seconds=train_seconds,
        param_count=param_count,
        train_size=int(train_indices_np.size),
        final_train_mse=final_train_mse,
        extra={
            "hidden_layers": int(spec.hidden_layers),
            "neurons": int(spec.neurons),
        },
    )
    state = {
        "label": spec.label,
        "loss_history": losses,
    }
    return row, state


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "label",
        "kind",
        "train_size",
        "parameter_count",
        "hidden_layers",
        "neurons",
        "training_seconds",
        "final_train_mse",
        "noise_floor_mse",
        "noise_floor_rmse",
        "mse_pred_noisy",
        "rmse_pred_noisy",
        "mse_pred_clean",
        "rmse_pred_clean",
        "alpha_noise_projection",
        "fitnoise_norm_over_noise_norm",
        "corr_fitnoise_noise",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: object, digits: int = 6) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "nan"
    return f"{number:.{digits}g}"


def _write_markdown(rows: list[dict[str, object]], path: Path, csv_path: Path) -> None:
    lines = [
        "# Engineering 15CCD Measurement Memorization Probe",
        "",
        "- Physics, boundary and source-field losses are absent in this probe.",
        "- Direct lookup is an unconstrained per-ray model; MLP rows test continuous coordinate regressors.",
        f"- CSV: `{csv_path}`",
        "",
        "| label | kind | params | train size | alpha | RMSE noisy | noise floor | RMSE clean | corr |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["label"]),
                    str(row["kind"]),
                    str(row["parameter_count"]),
                    str(row["train_size"]),
                    _fmt(row.get("alpha_noise_projection")),
                    _fmt(row.get("rmse_pred_noisy")),
                    _fmt(row.get("noise_floor_rmse")),
                    _fmt(row.get("rmse_pred_clean")),
                    _fmt(row.get("corr_fitnoise_noise")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = _resolve_device(str(args.device))
    _set_seed(int(args.seed))
    bundle = load_inverse_measurement_bundle(
        case_name=str(args.case),
        preset_name=str(args.detector_preset),
        reference_name=str(args.reference_name),
        noise_level=float(args.noise_level),
        noise_seed=int(args.noise_seed),
        noise_model=str(args.noise_model),
    )
    coords_np = np.asarray(bundle.query_coords, dtype=np.float32)
    clean = np.asarray(bundle.measurements_clean, dtype=np.float64).reshape(-1)
    noisy = np.asarray(bundle.measurements_used, dtype=np.float64).reshape(-1)
    coords_all = torch.tensor(coords_np, dtype=torch.float32, device=device)
    targets_all = torch.tensor(noisy.astype(np.float32), dtype=torch.float32, device=device)

    specs = [
        ProbeSpec("direct_per_ray_lookup", "lookup"),
        ProbeSpec("mlp_4x64_all", "mlp", hidden_layers=4, neurons=64),
        ProbeSpec("mlp_8x128_all", "mlp", hidden_layers=8, neurons=128),
        ProbeSpec("mlp_4x64_subset1024", "mlp", hidden_layers=4, neurons=64, train_size=1024),
    ]

    rows: list[dict[str, object]] = []
    histories: list[dict[str, object]] = []
    rows.append(
        _metrics(
            label="direct_per_ray_lookup",
            kind="lookup",
            pred=noisy.copy(),
            clean=clean,
            noisy=noisy,
            train_seconds=0.0,
            param_count=int(noisy.size),
            train_size=int(noisy.size),
            final_train_mse=0.0,
            extra={
                "hidden_layers": 0,
                "neurons": 0,
            },
        )
    )
    for spec in specs[1:]:
        row, state = _train_regressor(
            spec=spec,
            coords_all=coords_all,
            targets_all=targets_all,
            clean=clean,
            noisy=noisy,
            args=args,
            device=device,
        )
        rows.append(row)
        histories.append(state)
        print(
            f"[probe] {row['label']} alpha={_fmt(row['alpha_noise_projection'])} "
            f"rmse_noisy={_fmt(row['rmse_pred_noisy'])} floor={_fmt(row['noise_floor_rmse'])}",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "measurement_memorization_probe_rows.csv"
    md_path = args.output_dir / "measurement_memorization_probe_summary.md"
    json_path = args.output_dir / "measurement_memorization_probe_summary.json"
    _write_csv(rows, csv_path)
    _write_markdown(rows, md_path, csv_path)
    json_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "measurement_count": int(noisy.size),
                "device": str(device),
                "rows": rows,
                "histories": histories,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"[rows] {len(rows)}")
    print(f"[csv] {csv_path}")
    print(f"[markdown] {md_path}")
    print(f"[json] {json_path}")


if __name__ == "__main__":
    main()
