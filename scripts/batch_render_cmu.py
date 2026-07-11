#!/usr/bin/env python3
"""
Batch render CMU AMASS motions on MyoFullBody musculoskeletal model.

Usage:
    MUJOCO_GL=egl uv run python scripts/batch_render_cmu.py \
        --motions "CMU/CMU/02/02_01_poses" "CMU/CMU/07/07_01_poses" \
        --output outputs \
        --fps 30
"""

import argparse
import os
import subprocess
import shutil
import tempfile
import time
import numpy as np
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import mujoco
from mujoco import MjModel, MjData


def find_pelvis(model):
    for name in ["pelvis", "Pelvis"]:
        pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if pid >= 0:
            return pid
    return -1


def compute_camera(target, distance=3.5, elevation_deg=-10, azimuth_deg=90):
    elev = np.deg2rad(elevation_deg)
    azim = np.deg2rad(azimuth_deg)
    return target + np.array([
        distance * np.cos(elev) * np.sin(azim),
        distance * np.cos(elev) * np.cos(azim),
        distance * np.sin(elev),
    ])


def render_muscle_video(motion_name, output_dir, fps=30, width=960, height=540,
                        camera_distance=3.0, camera_elevation=-10, camera_azimuth=90,
                        trail_length=0):
    """
    Render a single CMU motion on the MyoFullBody muscle model.
    Returns path to output mp4.
    """
    from loco_mujoco.smpl.retargeting import load_retargeted_amass_trajectory
    from musclemimic.environments.humanoids.myofullbody import MyoFullBody

    safe_name = motion_name.replace("/", "_")
    view_tag = f"az{camera_azimuth:.0f}_el{camera_elevation:.0f}"
    output_mp4 = str(Path(output_dir) / f"cmu_muscle_{safe_name}_{view_tag}.mp4")

    print(f"  [{motion_name}] Loading trajectory...")
    traj = load_retargeted_amass_trajectory(
        env_name="MyoFullBody",
        dataset_name=motion_name,
        retargeting_method="gmr",
    )
    qpos = np.array(traj.data.qpos)
    traj_fps = traj.info.frequency

    # Resample if needed
    if abs(traj_fps - fps) > 2.0:
        from scipy.interpolate import interp1d
        old_t = np.arange(len(qpos)) / traj_fps
        new_n = max(1, int(len(qpos) * fps / traj_fps))
        new_t = np.linspace(0, old_t[-1], new_n)
        qpos = interp1d(old_t, qpos, axis=0, kind="cubic")(new_t)
        print(f"  [{motion_name}] Resampled {len(traj.data.qpos)}→{new_n} frames @ {fps}Hz")
    else:
        new_n = len(qpos)

    T = new_n
    print(f"  [{motion_name}] {T} frames, {T/fps:.1f}s, rendering...")

    # Create model
    env = MyoFullBody(disable_fingers=True)
    model = env._model
    data = env._data
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height

    if qpos.shape[1] != model.nq:
        if qpos.shape[1] < model.nq:
            pad = np.zeros((T, model.nq))
            pad[:, :qpos.shape[1]] = qpos[:T]
            qpos = pad
        else:
            qpos = qpos[:T, :model.nq]

    pelvis_id = find_pelvis(model)
    renderer = mujoco.Renderer(model, height, width)

    # Setup camera
    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=-1)
    cam = renderer.scene.camera[0]

    if pelvis_id >= 0:
        target = data.xpos[pelvis_id].copy()
    else:
        target = np.array([0.0, 0.0, 1.0])

    init_cam = compute_camera(target, camera_distance, camera_elevation, camera_azimuth)
    cam_offset = init_cam - target

    # Render frames
    tmpdir = tempfile.mkdtemp(prefix="batch_muscle_")
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        font_sm = font

    motion_label = motion_name.split("/")[-1].replace("_poses", "").replace("_", " ")

    # Precompute start positions for trail
    trail_positions = [] if trail_length > 0 else None

    for t in range(T):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)

        # Camera tracking
        if pelvis_id >= 0:
            current_target = data.xpos[pelvis_id].copy()
            new_cam = current_target + cam_offset
            cam.pos[:] = new_cam
            forward = current_target - new_cam
            forward = forward / (np.linalg.norm(forward) + 1e-10)
            cam.forward[:] = forward

        renderer.update_scene(data, camera=-1)

        # Add motion trail
        if trail_length > 0 and pelvis_id >= 0:
            trail_positions.append(data.xpos[pelvis_id].copy())
            if len(trail_positions) > trail_length:
                trail_positions.pop(0)

            for i, pos in enumerate(trail_positions[:-1]):
                alpha = 0.1 + 0.5 * (i / max(1, len(trail_positions)))
                mujoco.mjv_initGeom(
                    renderer.scene.geoms[renderer.scene.ngeom],
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=np.array([0.02, 0, 0]),
                    pos=pos + np.array([0, 0, 0.01]),
                    mat=np.eye(3).flatten(),
                    rgba=np.array([0.3, 0.8, 1.0, alpha]),
                )
                renderer.scene.ngeom += 1

        pixels = renderer.render()
        img = Image.fromarray(pixels)
        draw = ImageDraw.Draw(img)

        # Overlay info
        elapsed = t / fps
        draw.text((15, 15), f"CMU Motion: {motion_label}", fill=(255, 255, 255), font=font)
        draw.text((15, 42), f"Frame {t+1}/{T} | {elapsed:.1f}s / {T/fps:.1f}s",
                  fill=(200, 200, 200), font=font_sm)
        draw.text((15, 60), "MyoFullBody Musculoskeletal Model | 354 muscles",
                  fill=(255, 180, 50), font=font_sm)

        # Progress bar at bottom
        bar_w = int(width * 0.8)
        bar_h = 4
        bar_x = (width - bar_w) // 2
        bar_y = height - 20
        progress = (t + 1) / T
        draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], outline=(100, 100, 100))
        draw.rectangle([bar_x, bar_y, bar_x + int(bar_w * progress), bar_y + bar_h],
                       fill=(0, 180, 255))

        frame_path = os.path.join(tmpdir, f"frame_{t:06d}.png")
        img.save(frame_path)

        if (t + 1) % 50 == 0:
            print(f"    Frame {t+1:4d}/{T}")

    # Encode video
    result = subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(tmpdir, "frame_%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "23",
        output_mp4,
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"    ffmpeg error: {result.stderr[-200:]}")
        result.check_returncode()

    size_mb = os.path.getsize(output_mp4) / (1024 * 1024)
    duration = T / fps
    print(f"    ✓ {output_mp4} ({size_mb:.1f}MB, {duration:.1f}s)")

    shutil.rmtree(tmpdir, ignore_errors=True)
    return output_mp4


def discover_cmu_motions():
    """Discover all available CMU motions from the AMASS directory."""
    from loco_mujoco.smpl.retargeting import get_amass_dataset_path
    import glob

    amass_root = get_amass_dataset_path()
    pattern = os.path.join(amass_root, "CMU/CMU/*/*_poses.npz")
    files = sorted(glob.glob(pattern))

    motions = []
    for f in files:
        rel = os.path.relpath(f, amass_root).replace(".npz", "")
        motions.append(rel)

    return motions


def main():
    parser = argparse.ArgumentParser(description="Batch render CMU motions on MyoFullBody")
    parser.add_argument("--motions", "-m", nargs="+",
                        help="List of AMASS-relative motion paths")
    parser.add_argument("--output", "-o", default="outputs")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--camera-distance", type=float, default=3.0)
    parser.add_argument("--camera-elevation", type=float, default=-10.0)
    parser.add_argument("--camera-azimuth", type=float, nargs="+", default=[90.0])
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--trail", type=int, default=30,
                        help="Motion trail length (0=off)")
    parser.add_argument("--list", action="store_true",
                        help="List all available CMU motions and exit")
    parser.add_argument("--sample", type=int, default=0,
                        help="Randomly sample N motions from CMU")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling")
    parser.add_argument("--subjects", nargs="+",
                        help="Filter by CMU subject IDs (e.g., 02 05 07)")
    args = parser.parse_args()

    # Discover motions
    all_motions = discover_cmu_motions()
    print(f"Found {len(all_motions)} CMU motions total")

    if args.list:
        for m in all_motions:
            print(f"  {m}")
        return 0

    # Select motions
    if args.motions:
        selected = args.motions
    elif args.subjects:
        selected = [m for m in all_motions if any(
            f"CMU/CMU/{s}/" in m or f"CMU/CMU/{s.lstrip('0')}/" in m
            for s in args.subjects
        )]
    elif args.sample > 0:
        np.random.seed(args.seed)
        idx = np.random.choice(len(all_motions), min(args.sample, len(all_motions)), replace=False)
        selected = [all_motions[i] for i in idx]
    else:
        # Default: pick representative motions across different subjects
        default_motions = [
            "CMU/CMU/02/02_01_poses",   # walk
            "CMU/CMU/05/05_01_poses",   # female, dynamic
            "CMU/CMU/06/06_04_poses",   # varied
            "CMU/CMU/07/07_01_poses",   # short action
            "CMU/CMU/08/08_06_poses",   #
            "CMU/CMU/09/09_01_poses",   #
            "CMU/CMU/13/13_01_poses",   # rich dataset
            "CMU/CMU/15/15_01_poses",   #
            "CMU/CMU/16/16_01_poses",   #
            "CMU/CMU/17/17_01_poses",   #
        ]
        # Only pick motions that exist
        available = set(all_motions)
        selected = [m for m in default_motions if m in available]
        if not selected:
            selected = all_motions[:10]

    print(f"Selected {len(selected)} motions to render")
    for m in selected:
        print(f"  • {m}")

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Render each motion
    total_start = time.time()
    results = []
    azimuths = args.camera_azimuth if isinstance(args.camera_azimuth, list) else [args.camera_azimuth]

    for i, motion in enumerate(selected):
        print(f"\n[{i+1}/{len(selected)}] {motion}")
        for az in azimuths:
            try:
                out = render_muscle_video(
                    motion_name=motion,
                    output_dir=output_dir,
                    fps=args.fps,
                    width=args.width,
                    height=args.height,
                    camera_distance=args.camera_distance,
                    camera_elevation=args.camera_elevation,
                    camera_azimuth=float(az),
                    trail_length=args.trail,
                )
                results.append((motion, float(az), out))
            except Exception as e:
                print(f"    ✗ FAILED: {e}")

    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Rendered {len(results)} videos in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Output: {output_dir.absolute()}/")
    print(f"\nFiles:")
    for motion, az, path in results:
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  {Path(path).name} ({size_mb:.1f}MB)")
    return 0


if __name__ == "__main__":
    main()
