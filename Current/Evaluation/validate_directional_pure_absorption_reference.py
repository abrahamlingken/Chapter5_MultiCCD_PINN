"""Directional pure-absorption reference validation for Chapter 5 Stage 1B.2.

This module establishes a lightweight forward validation target aligned with the
Chapter 5 observable: directional radiance/intensity ``I(x, y, z, theta, phi)``.

Validation problem:
- unit cube ``[0, 1]^3``
- constant absorption ``kappa_lambda``
- zero scattering
- single-peak parabolic temperature field
  ``T(x,y,z) = T_center - 600 * ((x-0.5)^2 + (y-0.5)^2 + (z-0.5)^2)``
- cold / vacuum incoming boundary

For a query point ``r`` and direction ``s``, let ``ell(r, s)`` denote the
backward path length from ``r`` to the upstream boundary along ``-s``. The
directional reference is then the characteristic line integral

    I_lambda(r, s) = integral_0^ell kappa_lambda I_b,lambda(T(r-tau s))
                      exp(-kappa_lambda tau) dtau

Stage 1B.2 turns this from code-level logic into an auditable evidence chain by
saving query points, reference intensities, and optional model-comparison
artifacts under ``Artifacts/Chapter5_Forward/validation_smoke/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
        RadTrans3D_ThermalSingleBandPhysics,
    )
    from Current.Models.ModelClassTorch2 import Pinns  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        evaluate_directional_reference_analytic,
        evaluate_directional_reference_ray_integral,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
        RadTrans3D_ThermalSingleBandPhysics,
    )
    from Current.Models.ModelClassTorch2 import Pinns  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        evaluate_directional_reference_analytic,
        evaluate_directional_reference_ray_integral,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


def directions_from_angles(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Convert ``theta``/``phi`` arrays into Cartesian direction vectors."""
    theta = np.asarray(theta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    sin_theta = np.sin(theta)
    return np.column_stack(
        [
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            np.cos(theta),
        ]
    )


def unit_cube_backward_path_length(
    points_xyz: np.ndarray, directions_xyz: np.ndarray
) -> np.ndarray:
    """Return backward path lengths to the upstream unit-cube boundary."""
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    directions_xyz = np.asarray(directions_xyz, dtype=np.float64)
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape [N, 3].")
    if directions_xyz.shape != points_xyz.shape:
        raise ValueError("directions_xyz must have the same shape as points_xyz.")

    eps = 1.0e-14
    positive = directions_xyz > eps
    negative = directions_xyz < -eps

    candidates = np.full_like(directions_xyz, np.inf, dtype=np.float64)
    candidates[positive] = points_xyz[positive] / directions_xyz[positive]
    candidates[negative] = (points_xyz[negative] - 1.0) / directions_xyz[negative]

    path_length = np.min(candidates, axis=1)
    path_length = np.where(np.isfinite(path_length), path_length, 0.0)
    return np.maximum(path_length, 0.0)


def compute_directional_reference_intensity(
    query_coords: np.ndarray,
    *,
    kappa_lambda: float,
    temperature_k: float,
    wavelength_nm: float,
    radiance_mode: str = "scientific",
    reference_method: str = "analytic",
    num_steps: int = 256,
) -> np.ndarray:
    """Evaluate the spatial-temperature pure-absorption reference intensity."""
    query_coords = np.asarray(query_coords, dtype=np.float64)
    if query_coords.ndim != 2 or query_coords.shape[1] != 5:
        raise ValueError("query_coords must have shape [N, 5].")

    directions = directions_from_angles(query_coords[:, 3], query_coords[:, 4])
    physics = RadTrans3D_ThermalSingleBandPhysics(
        kappa_lambda_default=kappa_lambda,
        sigma_s_lambda_default=0.0,
        g_default=0.0,
        wavelength_nm=wavelength_nm,
        temperature_default_k=temperature_k,
        radiance_mode=radiance_mode,
        normalized_reference_temperature_k=temperature_k,
        n_theta=4,
        n_phi=8,
        dev=torch.device("cpu"),
    )
    if reference_method == "analytic":
        values, _ = evaluate_directional_reference_analytic(
            query_coords[:, :3],
            directions,
            physics=physics,
            kappa=float(kappa_lambda),
            boundary_inflow_value=0.0,
        )
        return values
    if reference_method == "ray_integral":
        values, _ = evaluate_directional_reference_ray_integral(
            query_coords[:, :3],
            directions,
            physics=physics,
            kappa=float(kappa_lambda),
            boundary_inflow_value=0.0,
            num_steps=int(num_steps),
        )
        return values
    raise ValueError("reference_method must be 'analytic' or 'ray_integral'.")


def generate_query_points(
    n_points: int,
    *,
    seed: int = 7,
    margin: float = 0.15,
) -> np.ndarray:
    """Generate deterministic interior query points and directions."""
    if n_points <= 0:
        raise ValueError("n_points must be positive.")
    if margin <= 0.0 or margin >= 0.5:
        raise ValueError("margin must lie in (0, 0.5).")

    rng = np.random.default_rng(seed)
    xyz = rng.uniform(margin, 1.0 - margin, size=(n_points, 3))
    theta = rng.uniform(0.1 * np.pi, 0.9 * np.pi, size=(n_points, 1))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_points, 1))
    return np.hstack([xyz, theta, phi]).astype(np.float32)


def _network_properties(
    hidden_layers: int,
    neurons: int,
    activation: str,
    batch_size: int,
    output_transform: str = "identity",
    output_softplus_beta: float = 4.0,
    output_offset: float = 0.0,
) -> dict[str, object]:
    """Return the legacy-compatible network configuration structure."""
    return {
        "hidden_layers": hidden_layers,
        "neurons": neurons,
        "residual_parameter": 0.1,
        "kernel_regularizer": 2,
        "regularization_parameter": 0.0,
        "batch_size": batch_size,
        "epochs": 1,
        "activation": activation,
        "output_transform": output_transform,
        "output_softplus_beta": float(output_softplus_beta),
        "output_offset": float(output_offset),
    }


def _load_json(path: Path) -> dict[str, object]:
    """Load a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _build_model_from_state_dict(
    model_path: Path,
    device: torch.device,
    loaded_state_dict: dict[str, torch.Tensor] | None = None,
):
    """Rebuild the active Chapter 5 model and load a state_dict artifact."""
    run_dir = model_path.parent
    quality_summary_path = run_dir / "quality_summary.json"
    if not quality_summary_path.exists():
        raise FileNotFoundError(
            f"quality_summary.json is required to rebuild a state_dict model: {quality_summary_path}"
        )
    quality_summary = _load_json(quality_summary_path)
    resolved_runtime = quality_summary.get("resolved_runtime", {})
    hidden_layers = int(resolved_runtime.get("hidden_layers", quality_summary["hidden_layers"]))
    neurons = int(resolved_runtime.get("neurons", quality_summary["neurons"]))
    activation = str(resolved_runtime.get("activation", quality_summary["activation"]))
    batch_size = int(resolved_runtime.get("n_coll", 1)) + int(
        resolved_runtime.get("n_boundary", 0)
    )
    model = Pinns(
        5,
        1,
        _network_properties(
            hidden_layers=hidden_layers,
            neurons=neurons,
            activation=activation,
            batch_size=max(1, batch_size),
            output_transform=str(resolved_runtime.get("output_transform", "identity")),
            output_softplus_beta=float(
                resolved_runtime.get("output_softplus_beta", 4.0)
            ),
            output_offset=float(resolved_runtime.get("output_offset", 0.0)),
        ),
    )
    state_dict = (
        loaded_state_dict
        if loaded_state_dict is not None
        else torch.load(model_path, map_location=device, weights_only=False)
    )
    if not isinstance(state_dict, dict):
        raise TypeError(f"State-dict artifact did not load as a dict: {model_path}")
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def _load_model(model_path: Path, device: torch.device):
    """Load either a full-module checkpoint or a state_dict artifact."""
    loaded = torch.load(model_path, map_location=device, weights_only=False)
    if hasattr(loaded, "eval"):
        model = loaded.to(device)
        model.eval()
        return model, "full_module"
    if isinstance(loaded, dict):
        model = _build_model_from_state_dict(
            model_path, device=device, loaded_state_dict=loaded
        )
        return model, "state_dict"
    raise TypeError(f"Unsupported model artifact type for {model_path}")


def _resolve_model_artifact(model_path_arg: str | Path) -> Path:
    """Resolve a checkpoint path from a direct file or a run directory."""
    model_path = Path(model_path_arg)
    if model_path.is_file():
        return model_path
    if not model_path.is_dir():
        return model_path

    manifest_path = model_path / "artifact_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        latest_name = manifest.get("model_latest")
        if latest_name:
            candidate = model_path / latest_name
            if candidate.exists():
                return candidate

    for filename in ("model_final.pt", "model_state_dict.pt", "model_init.pt"):
        candidate = model_path / filename
        if candidate.exists():
            return candidate
    return model_path


def _model_artifact_role(model_path: Path) -> str:
    """Classify the model artifact role for reporting."""
    if model_path.name == "model_init.pt":
        return "model_init"
    if model_path.name == "model_final.pt":
        return "model_final"
    if model_path.name == "model_state_dict.pt":
        return "state_dict_only"
    return "custom_model_artifact"


def _comparison_metrics(model_I: np.ndarray, reference_I: np.ndarray) -> dict[str, float | None]:
    """Compute lightweight comparison metrics for I_pred vs I_ref."""
    model_I = np.asarray(model_I, dtype=np.float64).reshape(-1)
    reference_I = np.asarray(reference_I, dtype=np.float64).reshape(-1)
    diff = model_I - reference_I
    ref_norm = float(np.linalg.norm(reference_I))
    relative_l2 = None
    if ref_norm > 1.0e-12:
        relative_l2 = float(np.linalg.norm(diff) / ref_norm)
    negative_count = int(np.count_nonzero(model_I < 0.0))
    return {
        "max_abs_diff": float(np.max(np.abs(diff))),
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "relative_l2": relative_l2,
        "model_min": float(np.min(model_I)),
        "model_max": float(np.max(model_I)),
        "reference_min": float(np.min(reference_I)),
        "reference_max": float(np.max(reference_I)),
        "negative_prediction_count": negative_count,
        "negative_prediction_fraction": float(negative_count / max(1, model_I.size)),
    }


def _project_relative(path: Path) -> str:
    """Return a project-relative path when possible."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _load_npy(path: str | Path) -> np.ndarray:
    """Load a numpy array from an ``.npy`` or ``.npz`` file."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as payload:
            if len(payload.files) != 1:
                raise ValueError(f"Expected exactly one array inside {path}")
            return np.asarray(payload[payload.files[0]])
    return np.asarray(np.load(path))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for Stage 1B.2 directional validation."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate a Stage 1B.2 directional pure-absorption reference target "
            "for I(x, y, z, theta, phi), and optionally compare against a safe "
            "model artifact."
        )
    )
    parser.add_argument("--case-name", default="TH_A_PureAbsorption", help="Case name.")
    parser.add_argument("--num-points", type=int, default=16, help="Number of queries.")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed.")
    parser.add_argument(
        "--margin",
        type=float,
        default=0.15,
        help="Interior margin from the unit-cube boundary.",
    )
    parser.add_argument("--kappa", type=float, default=5.0, help="Constant kappa_lambda.")
    parser.add_argument("--sigma-s", type=float, default=0.0, help="Constant sigma_s.")
    parser.add_argument(
        "--temperature-k",
        type=float,
        default=1800.0,
        help="Center temperature in kelvin for the single-peak parabolic field.",
    )
    parser.add_argument(
        "--wavelength-nm",
        type=float,
        default=560.0,
        help="Single-band wavelength in nanometers.",
    )
    parser.add_argument(
        "--radiance-mode",
        choices=("scientific", "normalized"),
        default="scientific",
        help="Reference radiance mode. Normalized mode is debug/engineering only.",
    )
    parser.add_argument(
        "--reference-method",
        choices=("analytic", "ray_integral"),
        default="analytic",
        help="Reference integration method for the spatial-temperature field.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=256,
        help="Midpoint steps used when --reference-method ray_integral is selected.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional model checkpoint or Stage 1B/1B.1 run directory.",
    )
    parser.add_argument(
        "--reuse-query-points",
        default=None,
        help="Optional existing query_points.npy/npz to reuse and copy into the output directory.",
    )
    parser.add_argument(
        "--reuse-reference",
        default=None,
        help="Optional existing reference_I.npy/npz to reuse and copy into the output directory.",
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help=(
            "Output directory. Defaults to "
            "Artifacts/Chapter5_Forward/validation_smoke."
        ),
    )
    return parser


def run_validation(args: argparse.Namespace) -> dict[str, object]:
    """Run the reference validation and save auditable artifacts."""
    outdir = (
        Path(args.outdir)
        if args.outdir is not None
        else get_artifacts_dir() / "Chapter5_Forward" / "validation_smoke"
    )
    outdir = ensure_dir(outdir)

    reuse_query_points = getattr(args, "reuse_query_points", None)
    reuse_reference = getattr(args, "reuse_reference", None)
    query_reused = reuse_query_points is not None
    reference_reused = reuse_reference is not None

    if query_reused:
        query_points = np.asarray(_load_npy(reuse_query_points), dtype=np.float32)
        if query_points.ndim != 2 or query_points.shape[1] != 5:
            raise ValueError("Reused query points must have shape [N, 5].")
    else:
        query_points = generate_query_points(
            int(args.num_points),
            seed=int(args.seed),
            margin=float(args.margin),
        )

    if reference_reused:
        reference_I = np.asarray(_load_npy(reuse_reference), dtype=np.float64).reshape(-1)
        if reference_I.shape[0] != query_points.shape[0]:
            raise ValueError(
                "Reused reference intensities must match the number of query points."
            )
    else:
        reference_I = compute_directional_reference_intensity(
            query_points,
            kappa_lambda=float(args.kappa),
            temperature_k=float(args.temperature_k),
            wavelength_nm=float(args.wavelength_nm),
            radiance_mode=str(args.radiance_mode),
            reference_method=str(args.reference_method),
            num_steps=int(args.num_steps),
        )

    np.save(outdir / "query_points.npy", query_points)
    np.save(outdir / "reference_I.npy", reference_I)
    generated_files = ["query_points.npy", "reference_I.npy"]

    summary: dict[str, object] = {
        "case_name": str(args.case_name),
        "validation_problem": "single_peak_parabolic_pure_absorption_unit_cube",
        "wavelength_nm": float(args.wavelength_nm),
        "kappa": float(args.kappa),
        "sigma_s": float(args.sigma_s),
        "temperature": float(args.temperature_k),
        "reference_method": str(args.reference_method),
        "num_steps": int(args.num_steps),
        "radiance_mode": str(args.radiance_mode),
        "number_of_query_points": int(query_points.shape[0]),
        "whether_model_comparison_was_run": False,
        "whether_query_points_reused": bool(query_reused),
        "whether_reference_reused": bool(reference_reused),
        "query_points_path": _project_relative(outdir / "query_points.npy"),
        "reference_I_path": _project_relative(outdir / "reference_I.npy"),
        "generated_files": list(generated_files),
        "reference_min": float(np.min(reference_I)),
        "reference_max": float(np.max(reference_I)),
        "reference_mean": float(np.mean(reference_I)),
        "notes": [
            "This is a directional-intensity validation target for I(x,y,z,theta,phi), not an incident-radiation G target.",
            "Cold/vacuum inflow and pure absorption are Stage 1B.2 first-pass validation assumptions.",
            "The active Chapter 5 default temperature field is a single-peak parabolic profile centered at (0.5,0.5,0.5).",
        ],
    }
    if query_reused:
        summary["query_points_reused_from"] = _project_relative(Path(reuse_query_points))
    if reference_reused:
        summary["reference_reused_from"] = _project_relative(Path(reuse_reference))

    if args.model_path is None:
        status = {
            "comparison_attempted": False,
            "comparison_completed": False,
            "blocker_present": False,
            "blocker_reason": None,
            "notes": [
                "Reference-only evidence closure was requested or no model artifact was supplied.",
                "Stage 1B.2 allows reference-only closure when no safe model artifact is provided.",
            ],
        }
        save_json(status, outdir / "model_comparison_status.json")
        summary["model_comparison_status_path"] = _project_relative(
            outdir / "model_comparison_status.json"
        )
        summary["generated_files"].append("model_comparison_status.json")
        save_json(summary, outdir / "validation_summary.json")
        return summary

    model_path = _resolve_model_artifact(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

        model, model_artifact_type = _load_model(model_path, device)
        model_I = infer_intensity_points(model, query_points, device=device)
        np.save(outdir / "model_I.npy", model_I)
        generated_files.append("model_I.npy")

        comparison = {
            "case_name": str(args.case_name),
            "model_artifact_path": _project_relative(model_path),
            "model_artifact_type": model_artifact_type,
            "model_checkpoint_path": _project_relative(model_path),
            "model_artifact_role": _model_artifact_role(model_path),
            "radiance_mode": str(args.radiance_mode),
            "number_of_query_points": int(query_points.shape[0]),
            "whether_query_points_reused": bool(query_reused),
            "whether_reference_reused": bool(reference_reused),
            **_comparison_metrics(model_I, reference_I),
            "notes": [
                "This is a minimal I_pred-vs-I_ref wiring/smoke comparison, not a thesis-grade accuracy claim.",
                "A trained model artifact can close the project-level evidence chain without implying thesis-grade directional accuracy.",
            ],
        }
        save_json(comparison, outdir / "comparison_summary.json")
        status = {
            "comparison_attempted": True,
            "comparison_completed": True,
            "blocker_present": False,
            "blocker_reason": None,
            "model_artifact_path": _project_relative(model_path),
            "model_artifact_type": model_artifact_type,
            "model_artifact_role": comparison["model_artifact_role"],
            "comparison_summary_path": _project_relative(outdir / "comparison_summary.json"),
            "notes": [
                "Stage 1B.2 comparison used a safe locally available artifact.",
                "See comparison_summary.json for metrics and interpretation limits.",
            ],
        }
        save_json(status, outdir / "model_comparison_status.json")

        summary["whether_model_comparison_was_run"] = True
        summary["model_artifact_path"] = _project_relative(model_path)
        summary["model_artifact_type"] = model_artifact_type
        summary["model_checkpoint_path"] = _project_relative(model_path)
        summary["model_artifact_role"] = comparison["model_artifact_role"]
        summary["model_I_path"] = _project_relative(outdir / "model_I.npy")
        summary["comparison_summary_path"] = _project_relative(
            outdir / "comparison_summary.json"
        )
        summary["model_comparison_status_path"] = _project_relative(
            outdir / "model_comparison_status.json"
        )
        summary["generated_files"] = generated_files + [
            "comparison_summary.json",
            "model_comparison_status.json",
        ]
        save_json(summary, outdir / "validation_summary.json")
        return summary
    except Exception as exc:
        status = {
            "comparison_attempted": True,
            "comparison_completed": False,
            "blocker_present": True,
            "blocker_reason": str(exc),
            "model_artifact_path": _project_relative(model_path),
            "notes": [
                "Model comparison was requested but could not be completed safely.",
            ],
        }
        save_json(status, outdir / "model_comparison_status.json")
        summary["model_comparison_status_path"] = _project_relative(
            outdir / "model_comparison_status.json"
        )
        summary["generated_files"] = generated_files + ["model_comparison_status.json"]
        save_json(summary, outdir / "validation_summary.json")
        raise


def main() -> int:
    """CLI entry point."""
    args = build_parser().parse_args()
    summary = run_validation(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
