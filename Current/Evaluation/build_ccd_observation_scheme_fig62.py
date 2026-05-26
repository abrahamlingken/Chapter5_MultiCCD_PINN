"""Draw a Gao Fig. 6-2 style CCD observation scheme for this project."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Configs.detector_presets import get_detector_preset


DEFAULT_PRESET = "GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY"


def _setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "SimSun", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def _cube_faces() -> list[list[tuple[float, float, float]]]:
    return [
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
        [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
        [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)],
        [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
    ]


def _draw_cube(ax) -> None:
    faces = _cube_faces()
    collection = Poly3DCollection(
        faces,
        facecolors=(0.92, 0.95, 0.98, 0.18),
        edgecolors="none",
        linewidths=0.0,
    )
    ax.add_collection3d(collection)

    def plot_line(
        start: tuple[float, float, float],
        end: tuple[float, float, float],
        *,
        visible: bool,
        color: str = "#30343b",
        lw: float = 1.55,
    ) -> None:
        linestyle = "-" if visible else (0, (4, 3))
        alpha = 0.98 if visible else 0.42
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            [start[2], end[2]],
            color=color,
            lw=lw,
            alpha=alpha,
            linestyle=linestyle,
        )

    corners = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
    edge_pairs = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    for start_index, end_index in edge_pairs:
        start = corners[start_index]
        end = corners[end_index]
        visible = (
            start[0] == end[0] == 1
            or start[1] == end[1] == 0
            or start[2] == end[2] == 1
        )
        plot_line(start, end, visible=visible)

    grid_values = (0.2, 0.5, 0.8)
    for value in grid_values:
        plot_line((0, value, 0), (1, value, 0), visible=False, color="#b8c0ca", lw=0.65)
        plot_line((value, 0, 0), (value, 1, 0), visible=False, color="#b8c0ca", lw=0.65)
        plot_line((0, value, 1), (1, value, 1), visible=True, color="#b8c0ca", lw=0.65)
        plot_line((value, 0, 1), (value, 1, 1), visible=True, color="#b8c0ca", lw=0.65)
        plot_line((0, 0, value), (0, 1, value), visible=False, color="#b8c0ca", lw=0.65)
        plot_line((1, 0, value), (1, 1, value), visible=True, color="#b8c0ca", lw=0.65)
        plot_line((0, 0, value), (1, 0, value), visible=True, color="#b8c0ca", lw=0.65)
        plot_line((0, 1, value), (1, 1, value), visible=False, color="#b8c0ca", lw=0.65)
        plot_line((0, value, 0), (0, value, 1), visible=False, color="#b8c0ca", lw=0.65)
        plot_line((1, value, 0), (1, value, 1), visible=True, color="#b8c0ca", lw=0.65)
        plot_line((value, 0, 0), (value, 0, 1), visible=True, color="#b8c0ca", lw=0.65)
        plot_line((value, 1, 0), (value, 1, 1), visible=False, color="#b8c0ca", lw=0.65)


def _style_3d_axes(ax) -> None:
    ax.set_xlim(-0.34, 1.50)
    ax.set_ylim(-0.32, 1.32)
    ax.set_zlim(-0.28, 1.35)
    ax.set_box_aspect((1, 1, 0.95))
    ax.view_init(elev=22, azim=-56)
    ax.set_axis_off()

    axes = [
        ((0.0, 1.22), (0.0, 0.0), (0.0, 0.0), "x", (1.30, -0.03, -0.03), True),
        ((0.0, 0.0), (0.0, 1.22), (0.0, 0.0), "y", (-0.03, 1.30, -0.03), False),
        ((0.0, 0.0), (0.0, 0.0), (0.0, 1.22), "z", (-0.03, -0.03, 1.30), True),
    ]
    for xs, ys, zs, label, text_pos, visible in axes:
        linestyle = "-" if visible else (0, (4, 3))
        alpha = 1.0 if visible else 0.45
        ax.quiver(
            xs[0],
            ys[0],
            zs[0],
            xs[1],
            ys[1],
            zs[1],
            color="#1f2933",
            linewidth=1.8,
            arrow_length_ratio=0.075,
            linestyle=linestyle,
            alpha=alpha,
        )
        ax.text(*text_pos, label, fontsize=13, weight="bold", color="#1f2933")

    ax.text(0.5, -0.23, -0.16, "1 m", ha="center", va="center", fontsize=10)
    ax.text(-0.20, 0.5, 1.08, "1 m", ha="center", va="center", fontsize=10)
    ax.text(-0.17, -0.17, 0.5, "1 m", ha="center", va="center", fontsize=10)
    for label, value in [("j=2", 0.2), ("j=5", 0.5), ("j=8", 0.8)]:
        ax.text(
            value,
            -0.12,
            -0.08,
            label,
            ha="center",
            fontsize=10.5,
            fontweight="bold",
            color="#1f2933",
        )
    for label, value in [("k=2", 0.2), ("k=5", 0.5), ("k=8", 0.8)]:
        ax.text(
            1.07,
            1.04,
            value,
            label,
            ha="left",
            fontsize=10.5,
            fontweight="bold",
            color="#1f2933",
        )


def _camera_color(normal: np.ndarray) -> str:
    axis = int(np.argmax(np.abs(normal)))
    if axis == 2:
        return "#C05746"
    if axis == 0:
        return "#2A6FBB"
    return "#2A9D8F"


def _orthonormal_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    direction = direction / np.linalg.norm(direction)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(direction, reference))) > 0.92:
        reference = np.array([0.0, 1.0, 0.0])
    u_vec = np.cross(direction, reference)
    u_vec = u_vec / np.linalg.norm(u_vec)
    v_vec = np.cross(direction, u_vec)
    v_vec = v_vec / np.linalg.norm(v_vec)
    return u_vec, v_vec


def _draw_camera_model(
    ax,
    camera_pos: np.ndarray,
    target: np.ndarray,
    color: str,
    *,
    show_view_hint: bool = True,
) -> None:
    direction = target - camera_pos
    direction = direction / np.linalg.norm(direction)
    u_vec, v_vec = _orthonormal_basis(direction)

    body_center = camera_pos
    body_half = 0.038
    body_corners = [
        body_center + sx * body_half * u_vec + sy * body_half * v_vec
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    body_edges = body_corners + [body_corners[0]]
    ax.plot(
        [point[0] for point in body_edges],
        [point[1] for point in body_edges],
        [point[2] for point in body_edges],
        color="#1f2933",
        linewidth=1.0,
    )

    if not show_view_hint:
        return

    # Use short inward arrows so every CCD orientation is explicit without full view cones.
    arrow_length = 0.15
    ax.quiver(
        camera_pos[0],
        camera_pos[1],
        camera_pos[2],
        direction[0] * arrow_length,
        direction[1] * arrow_length,
        direction[2] * arrow_length,
        color=color,
        linewidth=1.0,
        alpha=0.78,
        arrow_length_ratio=0.28,
    )


def _draw_detector(
    ax,
    point: np.ndarray,
    normal: np.ndarray,
    ccd_id: int,
    *,
    show_view_hint: bool = True,
) -> dict[str, object]:
    camera_pos = point
    color = _camera_color(normal)
    inward_normal = -normal / np.linalg.norm(normal)
    target = point + inward_normal * 0.22
    _draw_camera_model(ax, camera_pos, target, color, show_view_hint=show_view_hint)
    label_pos = point + normal / np.linalg.norm(normal) * 0.012
    ax.text(
        label_pos[0],
        label_pos[1],
        label_pos[2],
        f"{ccd_id}",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#C81D25",
        weight="bold",
    )
    return {
        "ccd_id": ccd_id,
        "x": float(point[0]),
        "y": float(point[1]),
        "z": float(point[2]),
        "normal_x": float(normal[0]),
        "normal_y": float(normal[1]),
        "normal_z": float(normal[2]),
        "camera_x": float(camera_pos[0]),
        "camera_y": float(camera_pos[1]),
        "camera_z": float(camera_pos[2]),
    }


def _draw_camera_inset(fig) -> None:
    ax = fig.add_axes([0.67, 0.66, 0.24, 0.24], projection="3d")
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 0.55))
    ax.view_init(elev=22, azim=-42)
    face = [[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]]
    ax.add_collection3d(
        Poly3DCollection(
            face,
            facecolors=(0.94, 0.96, 0.98, 0.85),
            edgecolors="#30343b",
            linewidths=1.0,
        )
    )
    point = np.array([0.5, 0.5, 0.0])
    normal = np.array([0.0, 0.0, -1.0])
    _draw_camera_model(ax, point, point - normal * 0.32, "#C05746", show_view_hint=True)
    ax.text(0.5, 0.5, -0.09, "CCD", ha="center", va="center", fontsize=8, weight="bold")
    ax.text(0.5, 0.5, 0.34, "normal inward", ha="center", va="center", fontsize=7.2)
    ax.set_xlim(0.15, 0.85)
    ax.set_ylim(0.15, 0.85)
    ax.set_zlim(-0.12, 0.40)


def _write_source_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_figure(
    preset_name: str,
    outdir: Path,
    basename: str,
    *,
    variant: str = "recommended",
) -> dict[str, object]:
    preset = get_detector_preset(preset_name)
    points = [np.asarray(point, dtype=float) for point in preset.detector_points]
    normals = [np.asarray(normal, dtype=float) for normal in preset.outward_normals]
    if len(points) != 18:
        raise ValueError(f"Expected an 18CCD preset, got {len(points)} detectors from {preset_name}.")

    _setup_matplotlib()
    fig = plt.figure(figsize=(8.4, 6.9))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.10)
    _draw_cube(ax)
    _style_3d_axes(ax)

    show_view_hint = variant != "inset"
    source_rows = []
    for index, (point, normal) in enumerate(zip(points, normals), start=1):
        source_rows.append(_draw_detector(ax, point, normal, index, show_view_hint=show_view_hint))

    if variant == "inset":
        _draw_camera_inset(fig)

    outdir.mkdir(parents=True, exist_ok=True)
    png_path = outdir / f"{basename}.png"
    pdf_path = outdir / f"{basename}.pdf"
    svg_path = outdir / f"{basename}.svg"
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)

    source_csv = outdir / f"{basename}_source.csv"
    _write_source_csv(source_rows, source_csv)
    manifest = {
        "preset_name": preset_name,
        "n_detectors": len(points),
        "variant": variant,
        "caption_zh": "本项目18CCDs观测方案及坐标系统示意图",
        "caption_en": "Observation scheme and coordinate system for the 18-CCD layout in this project",
        "outputs": [str(png_path), str(pdf_path), str(svg_path)],
        "source_csv": str(source_csv),
    }
    manifest_path = outdir / f"{basename}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default=DEFAULT_PRESET)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=PROJECT_ROOT / "docs" / "figures" / "ccd_observation_scheme",
    )
    parser.add_argument("--basename", default="project_fig6_2_18ccd_observation_scheme")
    parser.add_argument(
        "--variant",
        choices=("recommended", "inset"),
        default="recommended",
        help="recommended keeps short viewing hints on every CCD; inset omits them in the main view and adds one explanatory inset.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    manifest = build_figure(
        str(args.preset),
        Path(args.outdir),
        str(args.basename),
        variant=str(args.variant),
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
