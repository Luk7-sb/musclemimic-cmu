#!/usr/bin/env python3
"""
CMU AMASS → MyoFullBody comparison: SMPL-H skeleton vs muscle model.

Renders:
  - Left:  CMU SMPL-H skeleton (white bones, colored joints)
  - Right: MyoFullBody musculoskeletal model (with muscles, following retargeted trajectory)

Usage:
    MUJOCO_GL=egl uv run python scripts/render_cmu_comparison.py \
        --motion CMU/CMU/02/02_01_poses \
        --output test_cmu_1 \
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
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import mujoco
from mujoco import MjModel, MjData
from scipy.spatial.transform import Rotation as sRot

# ── SMPL-H body joint hierarchy (parent indices) ──
# 22 body joints in SMPL-H order
SMPLH_BODY_PARENTS = {
    0: -1,   # Pelvis (root)
    1: 0,    # L_Hip
    2: 0,    # R_Hip
    3: 0,    # Torso (= Spine1 in smplx)
    4: 1,    # L_Knee
    5: 2,    # R_Knee
    6: 3,    # Spine (= Spine2)
    7: 4,    # L_Ankle
    8: 5,    # R_Ankle
    9: 6,    # Chest (= Spine3)
    10: 7,   # L_Toe (= L_Foot)
    11: 8,   # R_Toe (= R_Foot)
    12: 9,   # Neck
    13: 9,   # L_Thorax (= L_Collar)
    14: 9,   # R_Thorax (= R_Collar)
    15: 12,  # Head
    16: 13,  # L_Shoulder
    17: 14,  # R_Shoulder
    18: 16,  # L_Elbow
    19: 17,  # R_Elbow
    20: 18,  # L_Wrist
    21: 19,  # R_Wrist
}

SMPLH_JOINT_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Torso", "L_Knee", "R_Knee",
    "Spine", "L_Ankle", "R_Ankle", "Chest", "L_Toe", "R_Toe",
    "Neck", "L_Thorax", "R_Thorax", "Head", "L_Shoulder", "R_Shoulder",
    "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
]

# Bone colors for different body parts
BONE_COLORS = {
    "spine":  np.array([1.0, 0.9, 0.6, 0.9]),   # Cream
    "hip":    np.array([0.4, 0.7, 1.0, 0.9]),   # Blue
    "leg":    np.array([0.3, 0.5, 1.0, 0.9]),   # Darker blue
    "arm":    np.array([1.0, 0.6, 0.3, 0.9]),   # Orange
    "shoulder": np.array([0.0, 0.8, 0.6, 0.9]), # Teal
    "head":   np.array([1.0, 0.4, 0.4, 0.9]),   # Red
}

def get_bone_category(parent_name, child_name):
    name = child_name.lower()
    if "spine" in name or "torso" in name or "chest" in name or "pelvis" in name or "neck" in name:
        return "spine"
    if "hip" in name:
        return "hip"
    if "knee" in name or "ankle" in name or "toe" in name or "foot" in name:
        return "leg"
    if "shoulder" in name or "collar" in name or "thorax" in name:
        return "shoulder"
    if "elbow" in name or "wrist" in name:
        return "arm"
    if "head" in name:
        return "head"
    return "spine"


def load_cmu_amass_data(rel_path: str) -> dict:
    """Load CMU AMASS data directly from .npz file."""
    from loco_mujoco.smpl.retargeting import get_amass_dataset_path

    amass_root = get_amass_dataset_path()
    file_path = os.path.join(amass_root, f"{rel_path}.npz")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"AMASS file not found: {file_path}")

    data = np.load(file_path, allow_pickle=True)
    poses = data["poses"]        # (T, 156)
    trans = data["trans"]        # (T, 3)
    betas = data["betas"]        # (16,)
    gender = str(data["gender"])
    fps = float(data["mocap_framerate"])

    # Pad poses to 156 if needed
    if poses.shape[1] < 156:
        poses = np.concatenate([poses, np.zeros((poses.shape[0], 156 - poses.shape[1]))], axis=1)

    print(f"  Loaded AMASS: {poses.shape[0]} frames @ {fps} Hz, gender={gender}, betas[:3]={betas[:3]}")
    return {
        "poses": poses,
        "trans": trans,
        "betas": betas,
        "gender": gender,
        "fps": fps,
    }


def compute_smplh_joint_positions(amass_data: dict, target_fps: float = 30.0) -> np.ndarray:
    """Compute SMPL-H body joint positions from AMASS parameters."""
    import torch
    from loco_mujoco.smpl import SMPLH_Parser
    from loco_mujoco.smpl.retargeting import get_smpl_model_path

    path_to_smpl = get_smpl_model_path()
    parser = SMPLH_Parser(model_path=path_to_smpl, gender="neutral")

    poses = amass_data["poses"]
    trans = amass_data["trans"]
    betas = amass_data["betas"]
    src_fps = amass_data["fps"]

    # Resample if needed
    if abs(src_fps - target_fps) > 1.0:
        n_frames = len(poses)
        old_t = np.arange(n_frames) / src_fps
        new_n = max(1, int(n_frames * target_fps / src_fps))
        new_t = np.linspace(0, old_t[-1], new_n)
        from scipy.interpolate import interp1d
        poses = interp1d(old_t, poses, axis=0, kind="linear")(new_t)
        trans = interp1d(old_t, trans, axis=0, kind="linear")(new_t)
        fps = target_fps
        print(f"  Resampled: {n_frames} → {new_n} frames @ {fps:.1f} Hz")
    else:
        fps = src_fps

    n_frames = len(poses)
    betas_t = torch.from_numpy(betas).float().unsqueeze(0).repeat(n_frames, 1)

    # Normalize z-offset: place lowest joint at z=0 in first frame
    trans_offset = trans.copy()
    trans_offset[:, 2] -= trans_offset[0, 2]

    with torch.no_grad():
        pose_aa = torch.from_numpy(poses).float().reshape(n_frames, -1, 3)
        trans_t = torch.from_numpy(trans_offset).float()

        # Pad to 156
        if pose_aa.shape[1] < 52:
            pad = torch.zeros(n_frames, 52 - pose_aa.shape[1], 3)
            pose_aa = torch.cat([pose_aa, pad], dim=1)

        # Get joint transformations
        transform_matrices = parser.get_joint_transformations(
            pose_aa, betas_t, trans_t
        )
        joint_positions = transform_matrices[..., :3, 3].numpy()  # (T, 52, 3)

    # Only return body joints (first 22)
    body_joints = joint_positions[:, :22, :]
    return body_joints, fps


def find_pelvis_body(model: MjModel) -> int:
    """Find pelvis body ID in the model."""
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pid < 0:
        # Try alternative names
        for name in ["Pelvis", "root", "torso"]:
            pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if pid >= 0:
                break
    return pid


def compute_camera(target, distance=3.5, elevation_deg=-10, azimuth_deg=90):
    elev = np.deg2rad(elevation_deg)
    azim = np.deg2rad(azimuth_deg)
    return target + np.array([
        distance * np.cos(elev) * np.sin(azim),
        distance * np.cos(elev) * np.cos(azim),
        distance * np.sin(elev),
    ])


def draw_skeleton_overlay(renderer, joints, parent_map, joint_names):
    """Add skeleton bones and joints as MuJoCo rendering geoms."""
    n_geom_start = renderer.scene.ngeom

    # Draw bones
    for child, parent in parent_map.items():
        if parent < 0:
            continue
        c_pos = joints[child]
        p_pos = joints[parent]
        mid = (c_pos + p_pos) / 2
        vec = c_pos - p_pos
        length = np.linalg.norm(vec)
        if length < 1e-6:
            continue
        direction = vec / length
        z_axis = np.array([0.0, 0.0, 1.0])
        rot_axis = np.cross(z_axis, direction).astype(np.float64)
        rot_angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        if np.linalg.norm(rot_axis) > 1e-6:
            rot_axis /= np.linalg.norm(rot_axis)
            rot_mat = sRot.from_rotvec(rot_angle * rot_axis).as_matrix()
        else:
            rot_mat = np.eye(3)

        cat = get_bone_category(SMPLH_JOINT_NAMES[parent], SMPLH_JOINT_NAMES[child])
        color = BONE_COLORS.get(cat, np.array([0.8, 0.8, 0.8, 0.9]))

        mujoco.mjv_initGeom(
            renderer.scene.geoms[renderer.scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.array([0.018, length / 2, 0]),
            pos=mid,
            mat=rot_mat.flatten(),
            rgba=color,
        )
        renderer.scene.ngeom += 1

    # Draw joint spheres
    for j in range(len(joints)):
        mujoco.mjv_initGeom(
            renderer.scene.geoms[renderer.scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.03, 0, 0]),
            pos=joints[j],
            mat=np.eye(3).flatten(),
            rgba=np.array([0.9, 0.9, 0.9, 1.0]),
        )
        renderer.scene.ngeom += 1

    return n_geom_start


def add_text_overlay(img, text_lines, position=(20, 20), font_size=20):
    """Add text overlay to a PIL image."""
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size - 4)
    except OSError:
        font = ImageFont.load_default()
        font_sm = font

    y = position[1]
    for i, (text, color) in enumerate(text_lines):
        draw.text((position[0], y + i * (font_size + 6)), text, fill=color, font=font_sm if i > 0 else font)
    return img


def render_smpl_skeleton_frames(smpl_joints, T, width, height, fps, camera_distance, camera_elevation, camera_azimuth, title=""):
    """Render standalone SMPL skeleton frames."""
    # Create minimal model for scene setup
    xml = """<mujoco><worldbody><body name="dummy"><geom type="plane" size="5 5 0.01"/></body></worldbody></mujoco>"""
    model = MjModel.from_xml_string(xml)
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = MjData(model)
    renderer = mujoco.Renderer(model, height, width)

    # Camera setup
    renderer.update_scene(data, camera=-1)
    cam = renderer.scene.camera[0]

    pelvis_pos = smpl_joints[0, 0].copy()
    initial_cam_pos = compute_camera(pelvis_pos, camera_distance, camera_elevation, camera_azimuth)
    cam_offset = initial_cam_pos - pelvis_pos

    tmpdir = tempfile.mkdtemp(prefix="smpl_frames_")

    for t in range(T):
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=-1)

        # Track pelvis
        pelvis = smpl_joints[t, 0].copy()
        new_cam = pelvis + cam_offset
        cam.pos[:] = new_cam
        forward = pelvis - new_cam
        forward = forward / (np.linalg.norm(forward) + 1e-10)
        cam.forward[:] = forward

        # Add floor plane
        mujoco.mjv_initGeom(
            renderer.scene.geoms[renderer.scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=np.array([10, 10, 0.001]),
            pos=np.array([pelvis[0], pelvis[1], -0.02]),
            mat=np.eye(3).flatten(),
            rgba=np.array([0.2, 0.2, 0.25, 0.3]),
        )
        renderer.scene.ngeom += 1

        # Add ground plane (larger, darker)
        mujoco.mjv_initGeom(
            renderer.scene.geoms[renderer.scene.ngeom],
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=np.array([50, 50, 0.001]),
            pos=np.array([0, 0, 0]),
            mat=np.eye(3).flatten(),
            rgba=np.array([0.15, 0.15, 0.18, 0.5]),
        )
        renderer.scene.ngeom += 1

        # Add coordinate axes
        # X axis (red) - left
        axis_len = 0.5
        axis_offset = np.array([pelvis[0] - 0.8, pelvis[1] - 0.8, 0.02])
        for axis_vec, color in [(np.array([1.0, 0.0, 0.0]), [1, 0, 0, 0.6]),
                                 (np.array([0.0, 1.0, 0.0]), [0, 1, 0, 0.6]),
                                 (np.array([0.0, 0.0, 1.0]), [0, 0, 1, 0.6])]:
            mid = axis_offset + axis_vec * axis_len / 2
            z_axis = np.array([0.0, 0.0, 1.0])
            direction = axis_vec
            rot_axis = np.cross(z_axis, direction).astype(np.float64)
            rot_angle = np.arccos(np.clip(np.dot(z_axis, direction), -1, 1))
            if np.linalg.norm(rot_axis) > 1e-6:
                rot_axis /= np.linalg.norm(rot_axis)
                rot_mat = sRot.from_rotvec(rot_angle * rot_axis).as_matrix()
            else:
                rot_mat = np.eye(3)
            mujoco.mjv_initGeom(
                renderer.scene.geoms[renderer.scene.ngeom],
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=np.array([0.01, axis_len / 2, 0]),
                pos=mid,
                mat=rot_mat.flatten(),
                rgba=np.array(color),
            )
            renderer.scene.ngeom += 1

        # Draw skeleton
        draw_skeleton_overlay(renderer, smpl_joints[t], SMPLH_BODY_PARENTS, SMPLH_JOINT_NAMES)

        pixels = renderer.render()
        from PIL import Image
        img = Image.fromarray(pixels)

        # Title
        add_text_overlay(img, [
            (f"{title}", (255, 255, 255)),
            (f"Frame {t+1}/{T} | {fps:.0f} fps | CMU SMPL-H Skeleton", (200, 200, 200)),
        ])

        frame_path = os.path.join(tmpdir, f"frame_{t:06d}.png")
        img.save(frame_path)

        # Reset ngeom for next frame
        renderer.scene.ngeom = 0

        if (t + 1) % 30 == 0:
            print(f"    SMPL frame {t+1:4d}/{T}")

    return tmpdir


def render_muscle_frames(qpos, T, width, height, fps, camera_distance, camera_elevation, camera_azimuth, title=""):
    """Render MyoFullBody muscle model frames."""
    from musclemimic.environments.humanoids.myofullbody import MyoFullBody

    # Use the environment to get a correctly-configured model (fingers disabled)
    env = MyoFullBody(disable_fingers=True)
    model = env._model
    data = env._data
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height

    if qpos.shape[1] != model.nq:
        print(f"  WARNING: qpos nq={qpos.shape[1]}, model nq={model.nq}")
        if qpos.shape[1] < model.nq:
            pad = np.zeros((T, model.nq))
            pad[:, :qpos.shape[1]] = qpos[:T]
            qpos = pad
        else:
            qpos = qpos[:T, :model.nq]

    renderer = mujoco.Renderer(model, height, width)

    pelvis_id = find_pelvis_body(model)
    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)

    renderer.update_scene(data, camera=-1)
    cam = renderer.scene.camera[0]

    if pelvis_id >= 0:
        target = data.xpos[pelvis_id].copy()
    else:
        target = np.array([0, 0, 1.0])

    initial_cam_pos = compute_camera(target, camera_distance, camera_elevation, camera_azimuth)
    cam_offset = initial_cam_pos - target

    tmpdir = tempfile.mkdtemp(prefix="muscle_frames_")

    for t in range(T):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)

        if pelvis_id >= 0:
            current_target = data.xpos[pelvis_id].copy()
            new_cam = current_target + cam_offset
            cam.pos[:] = new_cam
            forward = current_target - new_cam
            forward = forward / (np.linalg.norm(forward) + 1e-10)
            cam.forward[:] = forward

        renderer.update_scene(data, camera=-1)
        pixels = renderer.render()

        from PIL import Image
        img = Image.fromarray(pixels)
        add_text_overlay(img, [
            (f"{title}", (255, 255, 255)),
            (f"Frame {t+1}/{T} | MyoFullBody Muscle Model | 354 muscles", (200, 200, 200)),
        ])

        frame_path = os.path.join(tmpdir, f"frame_{t:06d}.png")
        img.save(frame_path)

        if (t + 1) % 30 == 0:
            print(f"    Muscle frame {t+1:4d}/{T}")

    return tmpdir


def main():
    parser = argparse.ArgumentParser(description="CMU SMPL-H vs MyoFullBody comparison")
    parser.add_argument("--motion", "-m", default="CMU/CMU/02/02_01_poses",
                        help="AMASS-relative path to CMU motion")
    parser.add_argument("--output", "-o", default="test_cmu_1")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-distance", type=float, default=3.5)
    parser.add_argument("--camera-elevation", type=float, default=-10.0)
    parser.add_argument("--camera-azimuth", type=float, default=90.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--mujoco-viewer", action="store_true",
                        help="Launch MuJoCo viewer for real-time visualization")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    motion_name = args.motion.replace("/", "_")
    view_tag = f"az{args.camera_azimuth}_el{args.camera_elevation}"

    print("=" * 60)
    print("CMU → MyoFullBody Comparison Renderer")
    print("=" * 60)
    print(f"Motion: {args.motion}")
    print(f"Output: {output_dir}/")
    print(f"FPS: {args.fps}")
    print()

    # ── Step 1: Load CMU AMASS data ──
    print("[1/5] Loading CMU AMASS data...")
    amass_data = load_cmu_amass_data(args.motion)

    # ── Step 2: Compute SMPL-H joint positions ──
    print("[2/5] Computing SMPL-H joint positions...")
    smpl_joints, smpl_fps = compute_smplh_joint_positions(amass_data, target_fps=args.fps)
    T = len(smpl_joints)
    if args.max_frames > 0:
        T = min(T, args.max_frames)
        smpl_joints = smpl_joints[:T]
    print(f"  Got {T} frames @ {smpl_fps:.1f} Hz, joints shape: {smpl_joints.shape}")

    # ── Step 3: Load retargeted MyoFullBody trajectory ──
    print("[3/5] Loading retargeted MyoFullBody trajectory...")
    from loco_mujoco.smpl.retargeting import load_retargeted_amass_trajectory
    traj = load_retargeted_amass_trajectory(
        env_name="MyoFullBody",
        dataset_name=args.motion,
        retargeting_method="gmr",
    )
    qpos = np.array(traj.data.qpos)
    qvel = np.array(traj.data.qvel)
    traj_fps = traj.info.frequency

    # Resample muscle trajectory to match smpl fps
    if abs(traj_fps - smpl_fps) > 1.0:
        from scipy.interpolate import interp1d
        old_t = np.arange(len(qpos)) / traj_fps
        new_n = max(1, int(len(qpos) * smpl_fps / traj_fps))
        new_t = np.linspace(0, old_t[-1], new_n)
        qpos = interp1d(old_t, qpos, axis=0, kind="linear")(new_t)
        print(f"  Resampled trajectory: {len(traj.data.qpos)} → {new_n} frames")
    else:
        new_n = len(qpos)
        smpl_fps = traj_fps  # Use traj fps
        print(f"  Using trajectory native fps: {traj_fps:.1f} Hz")

    T = min(T, new_n)
    smpl_joints = smpl_joints[:T]
    qpos = qpos[:T]

    # Align pelvis positions (height alignment)
    # Muscle model pelvis height at frame 0
    from musclemimic.environments.humanoids.myofullbody import MyoFullBody
    ref_env = MyoFullBody(disable_fingers=True)
    ref_model = ref_env._model
    ref_data = ref_env._data
    ref_data.qpos[:] = qpos[0]
    mujoco.mj_forward(ref_model, ref_data)
    pelvis_id = find_pelvis_body(ref_model)
    muscle_pelvis_0 = ref_data.xpos[pelvis_id].copy()
    smpl_pelvis_0 = smpl_joints[0, 0].copy()

    # Align xy position (same global position)
    xy_offset = muscle_pelvis_0[:2] - smpl_pelvis_0[:2]
    z_offset = muscle_pelvis_0[2] - smpl_pelvis_0[2]
    for t in range(T):
        smpl_joints[t, :, :2] += xy_offset
        smpl_joints[t, :, 2] += z_offset

    print(f"  Pelvis alignment: xy={xy_offset}, z={z_offset}")
    print(f"  Rendering {T} frames total")

    # ── Step 4: Render both sides ──
    print(f"[4/5] Rendering comparison frames ({T} frames)...")

    # Render SMPL skeleton (left side)
    print("  Rendering CMU SMPL-H skeleton...")
    smpl_tmpdir = render_smpl_skeleton_frames(
        smpl_joints, T,
        args.width, args.height, smpl_fps,
        args.camera_distance, args.camera_elevation, args.camera_azimuth,
        title="CMU SMPL-H Original Skeleton"
    )

    # Render MyoFullBody muscle model (right side)
    print("  Rendering MyoFullBody muscle model...")
    muscle_tmpdir = render_muscle_frames(
        qpos, T,
        args.width, args.height, smpl_fps,
        args.camera_distance, args.camera_elevation, args.camera_azimuth,
        title="MuscleMimic MyoFullBody Retargeted"
    )

    # ── Step 5: Combine and encode ──
    print("[5/5] Creating side-by-side comparison video...")

    stitched_dir = tempfile.mkdtemp(prefix="stitched_")
    from PIL import Image

    for t in range(T):
        smpl_img = Image.open(os.path.join(smpl_tmpdir, f"frame_{t:06d}.png"))
        muscle_img = Image.open(os.path.join(muscle_tmpdir, f"frame_{t:06d}.png"))

        # Create side-by-side
        combined = Image.new("RGB", (args.width * 2, args.height))
        combined.paste(smpl_img, (0, 0))
        combined.paste(muscle_img, (args.width, 0))

        # Add dividing line
        from PIL import ImageDraw
        draw = ImageDraw.Draw(combined)
        draw.line([(args.width, 0), (args.width, args.height)], fill=(255, 255, 255), width=2)

        # Add labels on top
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except OSError:
            font = ImageFont.load_default()
        draw.text((args.width // 2 - 60, 5), "← CMU SMPL-H Skeleton", fill=(0, 255, 255), font=font)
        draw.text((args.width + args.width // 2 - 80, 5), "MyoFullBody Muscles →", fill=(255, 200, 50), font=font)

        frame_path = os.path.join(stitched_dir, f"frame_{t:06d}.png")
        combined.save(frame_path)

        if (t + 1) % 30 == 0:
            print(f"    Stitched frame {t+1:4d}/{T}")

    # Encode video
    output_mp4 = str(output_dir / f"comparison_{motion_name}_{view_tag}.mp4")
    result = subprocess.run([
        "ffmpeg", "-y", "-framerate", str(smpl_fps),
        "-i", os.path.join(stitched_dir, "frame_%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", "23",
        output_mp4,
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg error: {result.stderr[-300:]}")
    else:
        size_mb = os.path.getsize(output_mp4) / (1024 * 1024)
        print(f"\n✓ Comparison video: {output_mp4} ({size_mb:.1f} MB)")

    # Also save individual videos
    smpl_mp4 = str(output_dir / f"smpl_skeleton_{motion_name}.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(smpl_fps),
        "-i", os.path.join(smpl_tmpdir, "frame_%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", "23",
        smpl_mp4,
    ], capture_output=True)
    size_mb = os.path.getsize(smpl_mp4) / (1024 * 1024)
    print(f"✓ SMPL skeleton video: {smpl_mp4} ({size_mb:.1f} MB)")

    muscle_mp4 = str(output_dir / f"muscle_model_{motion_name}.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(smpl_fps),
        "-i", os.path.join(muscle_tmpdir, "frame_%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", "23",
        muscle_mp4,
    ], capture_output=True)
    size_mb = os.path.getsize(muscle_mp4) / (1024 * 1024)
    print(f"✓ Muscle model video: {muscle_mp4} ({size_mb:.1f} MB)")

    # Cleanup
    shutil.rmtree(smpl_tmpdir, ignore_errors=True)
    shutil.rmtree(muscle_tmpdir, ignore_errors=True)
    shutil.rmtree(stitched_dir, ignore_errors=True)

    # ── Optional: MuJoCo viewer ──
    if args.mujoco_viewer:
        print("\nLaunching MuJoCo viewer for muscle model playback...")
        viewer_env = MyoFullBody(disable_fingers=True)
        viewer_model = viewer_env._model
        viewer_data = viewer_env._data

        # Match qpos dimensions
        if qpos.shape[1] != viewer_model.nq:
            pad = np.zeros((T, viewer_model.nq))
            pad[:, :qpos.shape[1]] = qpos[:T]
            viewer_qpos = pad
        else:
            viewer_qpos = qpos[:T]

        # Pause at frame 0
        viewer_data.qpos[:] = viewer_qpos[0]
        mujoco.mj_forward(viewer_model, viewer_data)

        print("  Controls: SPACE=play/pause, →=step, ESC=quit")
        print("  Press ENTER to start viewer...")
        input()

        with mujoco.viewer.launch_passive(viewer_model, viewer_data) as viewer:
            viewer.cam.distance = args.camera_distance
            viewer.cam.elevation = args.camera_elevation
            viewer.cam.azimuth = args.camera_azimuth

            frame = 0
            playing = True
            import time
            last_step = time.time()

            while viewer.is_running():
                dt = 1.0 / args.fps
                now = time.time()

                if playing and now - last_step >= dt:
                    frame = (frame + 1) % T
                    viewer_data.qpos[:] = viewer_qpos[frame]
                    mujoco.mj_forward(viewer_model, viewer_data)

                    # Track pelvis
                    if pelvis_id >= 0:
                        viewer.cam.lookat[:] = viewer_data.xpos[pelvis_id].copy()

                    last_step = now

                viewer.sync()

    print("\nDone! All outputs saved to:", str(output_dir))
    return 0


if __name__ == "__main__":
    # Need PIL for image operations
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Pillow required: pip install Pillow")
        exit(1)

    main()
