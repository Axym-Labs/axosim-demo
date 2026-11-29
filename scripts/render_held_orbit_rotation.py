"""Render the rotating 3D view of the held-photograph oscillation for the AxoSim article.

Each panel is one photograph held still on the retina (``motion_readouts held``):
the mean soma voltage of T4a, T4c and Tm3 from 0.42 to 1.42 s after the
photograph appears, the window of the held-oscillation figure. Seen from above,
the trajectory is a closed ring in the T4a-T4c plane (the 28 Hz rhythm); seen
from the side, the 20 Hz rhythm of Tm3 spreads that ring into a band. The camera
turns once around the Tm3 axis while tilting from the top view to the side view
and back, and a moving head with a short trail follows the trajectory in slowed
time.

The photographs are chosen by rule, not by eye: the ones at the given
percentiles of the T4a oscillation amplitude (standard deviation of its mean
voltage over the window) among the 60 held photographs. All panels share one
scale. Voltages are shifted by one common offset (the mean over all photographs),
never per photograph.

Outputs: MP4 (H.264), WebM (VP9), poster PNG, three stills, render-metadata.json.

Example:
    .venv/bin/python scripts/render_held_orbit_rotation.py \\
        --held data/motion_readouts_small/held.npz \\
        --manifest data/natural_geometry_small/manifest.json \\
        --output data/motion_readouts_small/held-orbit-rotation
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from PIL import Image

from axosim_demo.goodfire_tikz import INK, MUTED
from render_umap_rotation import camera, ease, instanced_fonts, rgb

AXYM, AXYM_MID, AXYM_LIGHT = "3F007D", "6950A3", "9E9AC8"
W, H, DPI = 1600, 800, 100
TOP, BOTTOM = H - 95, 80  # plot area of every panel (pixels)
LEGEND_Y = 38.0
ARROW_MV = 2.0


def load(held, manifest, types, window_ms, percentiles):
    data = np.load(held)
    names = [str(t) for t in data["types"]]
    onset = int(data["onset_ms"])
    course = data["course"] * 10.0  # (V_mV + 67.7) / 10 -> mV relative to -67.7 mV
    window = course[:, onset + window_ms[0] : onset + window_ms[1]]
    window = window[:, :, [names.index(t) for t in types]]
    amplitude = window[:, :, 0].std(1)
    order = np.argsort(-amplitude)
    picks = [int(order[round((100 - q) / 100 * (len(order) - 1))]) for q in percentiles]
    offset = window.reshape(-1, len(types)).mean(0)
    rows = json.loads(Path(manifest).read_text())["rows"]
    photographs = []
    for p in picks:
        row = rows[int(data["image"][p])]
        name = row["display_name"]
        photographs.append(
            {
                "held_index": p,
                "manifest_index": int(data["image"][p]),
                "name": name[:1].upper() + name[1:].lower(),
                "source": row["source"],
                "t4a_amplitude_mv": float(amplitude[p]),
                "amplitude_rank": int(np.where(order == p)[0][0]) + 1,
            }
        )
    return [window[p] - offset for p in picks], photographs, len(order)


def camera_path(t, seconds, azimuth0, elevation_top, elevation_side):
    """One turn around the vertical (Tm3) axis, tilting top -> side -> top."""
    phase = t / seconds
    mid = (elevation_top + elevation_side) / 2
    swing = (elevation_top - elevation_side) / 2
    return azimuth0 + 360.0 * phase, mid + swing * np.cos(2 * np.pi * phase)


def render(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    orbits, photographs, held_count = load(
        args.held, args.manifest, args.types, args.window_ms, args.percentiles
    )
    frames = round(args.seconds * args.fps)
    times = np.arange(frames) / args.fps
    path = [
        camera_path(t, args.seconds, args.azimuth0, args.elevation_top, args.elevation_side)
        for t in times
    ]
    rotations = [camera(a, e) for a, e in path]
    samples = len(orbits[0])

    # One scale for all panels: the largest projected extent over the whole path.
    n = len(orbits)
    width = W / n
    extent_u = max(np.abs(o @ r[0]).max() for o in orbits for r in rotations[::5])
    extent_v = max(np.abs(o @ r[1]).max() for o in orbits for r in rotations[::5])
    scale = min(0.86 * width / (2 * extent_u), 0.92 * (TOP - BOTTOM) / (2 * extent_v))
    centres = [(width * (k + 0.5), (TOP + BOTTOM) / 2 + 8) for k in range(n)]
    depth_range = max(np.sqrt((o**2).sum(1)).max() for o in orbits)

    tmp = Path(tempfile.mkdtemp(prefix="held-orbit-"))
    fonts = instanced_fonts(tmp)
    prop = {k: FontProperties(fname=str(v)) for k, v in fonts.items()}
    light, dark, mid = rgb(AXYM_LIGHT), rgb(AXYM), rgb(AXYM_MID)

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    for k, photo in enumerate(photographs):
        ax.text(
            centres[k][0],
            H - 46,
            photo["name"],
            ha="center",
            va="center",
            fontproperties=prop["medium"],
            fontsize=21,
            color=f"#{INK}",
        )
        if k:
            ax.plot([width * k] * 2, [70, H - 70], color="#E4E2DA", lw=1.0, zorder=0)
    legend_kw = {"va": "center", "fontproperties": prop["regular"], "fontsize": 14, "color": f"#{MUTED}"}
    x = W / 2 - 360
    ax.plot([x, x + 34], [LEGEND_Y] * 2, color=f"#{AXYM}", lw=3.0, solid_capstyle="round")
    ax.text(x + 46, LEGEND_Y, f"Last {args.trail_ms} ms", ha="left", **legend_kw)
    x += 190
    ax.plot([x, x + 34], [LEGEND_Y] * 2, color=f"#{AXYM_LIGHT}", lw=1.6)
    window_s = f"{args.window_ms[0] / 1000:.2f}\N{EN DASH}{args.window_ms[1] / 1000:.2f} s"
    ax.text(x + 46, LEGEND_Y, f"Held photograph, {window_s}", ha="left", **legend_kw)
    x += 330
    ax.annotate(
        "", xy=(x + 34, LEGEND_Y), xytext=(x, LEGEND_Y),
        arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.22", "color": f"#{MUTED}", "lw": 1.3},
    )
    ax.text(x + 46, LEGEND_Y, f"{ARROW_MV:g} mV of mean voltage", ha="left", **legend_kw)

    orbit_lines, trails, halos, heads, triads, triad_labels = [], [], [], [], [], []
    for k in range(n):
        orbit_lines.append(ax.add_collection(LineCollection([], zorder=2, capstyle="round")))
        trails.append(ax.add_collection(LineCollection([], zorder=3, capstyle="round")))
        halos.append(ax.scatter([], [], s=[], lw=0, zorder=4))
        heads.append(ax.scatter([], [], s=[], lw=0, zorder=5))
        arrows, labels = [], []
        for name in args.types:
            arrows.append(
                ax.annotate(
                    "", xy=(0, 0), xytext=(0, 0), zorder=1,
                    arrowprops={"arrowstyle": "-|>,head_length=0.45,head_width=0.2",
                                "color": f"#{MUTED}", "lw": 1.2, "shrinkA": 0, "shrinkB": 0},
                )
            )
            labels.append(
                ax.text(0, 0, name, ha="center", va="center", zorder=1,
                        fontproperties=prop["medium"], fontsize=13, color=f"#{MUTED}")
            )
        triads.append(arrows)
        triad_labels.append(labels)

    frame_dir = tmp / "frames"
    frame_dir.mkdir()
    poster = int(round(frames * args.poster_phase)) % frames
    stills = [int(round(frames * q)) % frames for q in (0.03, 0.25, 0.5)]
    todo = sorted({poster, *stills}) if args.preview else range(frames)
    trail = args.trail_ms
    for f in todo:
        t = times[f]
        rot = rotations[f]
        head = min(int(t / args.seconds * samples), samples - 1)
        wrap = ease(min(t, args.seconds - t) / 0.3)  # fade the head across the loop seam
        for k, orbit in enumerate(orbits):
            cx, cy = centres[k]
            p = orbit @ rot.T
            xy = np.stack([cx + scale * p[:, 0], cy + scale * p[:, 1]], 1)
            near = np.clip(0.5 + 0.5 * p[:, 2] / depth_range, 0, 1)
            seg = np.stack([xy[:-1], xy[1:]], 1)
            seg_near = (near[:-1] + near[1:]) / 2
            order = np.argsort(seg_near)
            # near segments in the mid brand colour, far ones fogged to the light shade
            colour = light + (mid - light) * seg_near[:, None] ** 1.5
            alpha = 0.4 + 0.45 * seg_near
            orbit_lines[k].set_segments(seg[order])
            orbit_lines[k].set_color(np.concatenate([colour, alpha[:, None]], 1)[order])
            orbit_lines[k].set_linewidth((0.7 + 0.7 * seg_near)[order])
            first = max(head - trail, 0)
            if head - first >= 2:
                tseg = seg[first:head]
                ramp = np.linspace(0.0, 1.0, len(tseg)) ** 1.5
                trails[k].set_segments(tseg)
                trails[k].set_color(np.concatenate([np.tile(dark, (len(tseg), 1)), (ramp * wrap)[:, None]], 1))
                trails[k].set_linewidth(1.2 + 2.4 * ramp)
            else:
                trails[k].set_segments([])
            halos[k].set_offsets(xy[head : head + 1])
            halos[k].set_sizes([(22 * 72 / DPI) ** 2])
            halos[k].set_facecolors([(*mid, 0.22 * wrap)])
            heads[k].set_offsets(xy[head : head + 1])
            heads[k].set_sizes([(9 * 72 / DPI) ** 2])
            heads[k].set_facecolors([(*dark, wrap)])
            origin = np.array([width * k + 112, BOTTOM + 48])
            for axis, (arrow, label) in enumerate(zip(triads[k], triad_labels[k])):
                tip = origin + scale * ARROW_MV * rot[:2, axis]
                arrow.xy, arrow.xyann = tuple(tip), tuple(origin)
                length = np.linalg.norm(tip - origin)
                visible = length > 6
                arrow.set_visible(visible)
                direction = (tip - origin) / max(length, 1e-9)
                label.set_position(tuple(tip + direction * 16 if visible else origin + (0, 18)))
                label.set_alpha(1.0 if visible else 0.0)
        fig.savefig(frame_dir / f"{f:04d}.png", dpi=DPI, facecolor="white")
        if f % 100 == 0 and not args.preview:
            print(f"frame {f}/{frames}", flush=True)
    plt.close(fig)

    shutil.copy(frame_dir / f"{poster:04d}.png", out / "held-orbit-rotation-poster.png")
    for label, f in zip(("top", "oblique", "side"), stills):
        shutil.copy(frame_dir / f"{f:04d}.png", out / f"held-orbit-rotation-still-{label}.png")
    meta = {
        "frames": frames,
        "fps": args.fps,
        "seconds": args.seconds,
        "types": args.types,
        "window_ms_after_onset": args.window_ms,
        "held_photographs": held_count,
        "photograph_rule": f"percentiles {args.percentiles} of the T4a type-mean voltage SD over the window",
        "photographs": photographs,
        "scale_px_per_mv": float(scale),
        "poster_frame": poster,
        "still_frames": dict(zip(("top", "oblique", "side"), stills)),
        "camera": {"azimuth0": args.azimuth0, "elevation_top": args.elevation_top,
                   "elevation_side": args.elevation_side},
    }
    if not args.preview:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        pattern = str(frame_dir / "%04d.png")
        base = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pattern]
        subprocess.run(
            [*base, "-c:v", "libx264", "-preset", "veryslow", "-crf", str(args.crf_h264),
             "-tune", "animation", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
             str(out / "held-orbit-rotation.mp4")],
            check=True,
        )
        for pass_ in (1, 2):
            subprocess.run(
                [*base, "-c:v", "libvpx-vp9", "-b:v", args.vp9_bitrate, "-row-mt", "1",
                 "-deadline", "good", "-cpu-used", "1", "-pass", str(pass_),
                 "-passlogfile", str(tmp / "vp9"), "-pix_fmt", "yuv420p", "-an",
                 *(["-f", "null", "/dev/null"] if pass_ == 1 else [str(out / "held-orbit-rotation.webm")])],
                check=True,
            )
        meta["files_bytes"] = {p.name: p.stat().st_size for p in sorted(out.glob("held-orbit-rotation*"))}
    shutil.rmtree(tmp)
    meta["command"] = "scripts/render_held_orbit_rotation.py " + " ".join(
        f"--{k.replace('_', '-')} {' '.join(map(str, v)) if isinstance(v, list) else v}"
        for k, v in vars(args).items()
        if k not in ("output", "held", "manifest", "preview")
    )
    (out / "render-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return meta


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--held", default=str(root / "data" / "motion_readouts_small" / "held.npz"))
    parser.add_argument("--manifest", default=str(root / "data" / "natural_geometry_small" / "manifest.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--types", nargs=3, default=["T4a", "T4c", "Tm3"])
    parser.add_argument("--window-ms", nargs=2, type=int, default=[420, 1420])
    parser.add_argument("--percentiles", nargs="+", type=float, default=[90, 70, 50])
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--trail-ms", type=int, default=35)  # about one 28 Hz cycle
    parser.add_argument("--azimuth0", type=float, default=30.0)
    parser.add_argument("--elevation-top", type=float, default=88.0)
    parser.add_argument("--elevation-side", type=float, default=10.0)
    parser.add_argument("--poster-phase", type=float, default=0.125)
    parser.add_argument("--crf-h264", type=int, default=28)
    parser.add_argument("--vp9-bitrate", default="1550k")
    parser.add_argument("--preview", action="store_true", help="poster and stills only")
    render(parser.parse_args())


if __name__ == "__main__":
    main()
