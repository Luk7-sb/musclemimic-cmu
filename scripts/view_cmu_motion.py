#!/usr/bin/env python3
"""
MuJoCo viewer: CMU retargeted motion on MyoFullBody muscle model.

Interactive controls:
    SPACE   = play/pause
    →/←     = step forward/backward
    R       = reset to frame 0
    ESC     = quit
    Mouse   = rotate/zoom/pan camera
    TAB     = toggle site/muscle/joint visualization

Usage:
    uv run python scripts/view_cmu_motion.py --motion "CMU/CMU/02/02_01_poses"
"""

import argparse
import os
import time
import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")  # default; override with egl or glfw

import mujoco
from mujoco import MjModel, MjData
import glfw


def find_pelvis_body(model):
    for name in ["pelvis", "Pelvis", "torso"]:
        pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if pid >= 0:
            return pid
    return -1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", "-m", default="CMU/CMU/02/02_01_poses")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--camera-distance", type=float, default=3.0)
    parser.add_argument("--camera-elevation", type=float, default=-10.0)
    parser.add_argument("--camera-azimuth", type=float, default=90.0)
    args = parser.parse_args()

    print(f"Loading retargeted trajectory for: {args.motion}")
    from loco_mujoco.smpl.retargeting import load_retargeted_amass_trajectory

    traj = load_retargeted_amass_trajectory(
        env_name="MyoFullBody",
        dataset_name=args.motion,
        retargeting_method="gmr",
    )

    qpos = np.array(traj.data.qpos)
    T = len(qpos)
    print(f"Trajectory: {T} frames @ {traj.info.frequency:.1f} Hz")

    # Create model with fingers disabled to match trajectory
    from musclemimic.environments.humanoids.myofullbody import MyoFullBody
    env = MyoFullBody(disable_fingers=True)
    model = env._model
    data = env._data
    print(f"Model: nq={model.nq}, nv={model.nv}, nu={model.nu}")

    if qpos.shape[1] != model.nq:
        pad = np.zeros((T, model.nq))
        pad[:, :qpos.shape[1]] = qpos
        qpos = pad
        print(f"Padded qpos to {model.nq}")

    pelvis_id = find_pelvis_body(model)

    # ── Launch viewer ──
    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)

    # GLFW initialization
    if not glfw.init():
        raise RuntimeError("GLFW init failed")

    width, height = 1280, 720
    window = glfw.create_window(width, height, f"MuscleMimic - CMU Motion: {args.motion}", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW window creation failed")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    # MuJoCo context
    mj_context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    scene = mujoco.MjvScene(model, maxgeom=10000)
    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()

    mujoco.mjv_defaultCamera(cam)
    mujoco.mjv_defaultOption(opt)

    # Set initial camera
    cam.distance = args.camera_distance
    cam.elevation = args.camera_elevation
    cam.azimuth = args.camera_azimuth
    if pelvis_id >= 0:
        cam.lookat[:] = data.xpos[pelvis_id].copy()

    # State
    frame = 0
    playing = True
    last_step = time.time()

    # Mouse interaction
    last_x = 0
    last_y = 0
    button_left = False
    button_middle = False
    button_right = False

    def mouse_button(window, btn, action, mods):
        nonlocal button_left, button_middle, button_right, last_x, last_y
        button_left = (btn == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS)
        button_middle = (btn == glfw.MOUSE_BUTTON_MIDDLE and action == glfw.PRESS)
        button_right = (btn == glfw.MOUSE_BUTTON_RIGHT and action == glfw.PRESS)
        last_x, last_y = glfw.get_cursor_pos(window)

    def mouse_move(window, xpos, ypos):
        nonlocal last_x, last_y
        dx = xpos - last_x
        dy = ypos - last_y
        last_x, last_y = xpos, ypos

        if button_left:
            mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ROTATE_H,
                                  dx / width, dy / height, scene, cam)
        elif button_middle:
            mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                                  dx / width, dy / height, scene, cam)
        elif button_right:
            mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_TRANSLATE,
                                  dx / width, dy / height, scene, cam)

    def scroll(window, xoffset, yoffset):
        mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                              0, -yoffset * 0.05, scene, cam)

    def key_callback(window, key, scancode, action, mods):
        nonlocal frame, playing, last_step
        if action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                playing = not playing
                last_step = time.time()
                print(f"  {'▶ Playing' if playing else '⏸ Paused'}")
            elif key == glfw.KEY_RIGHT:
                frame = (frame + 1) % T
                data.qpos[:] = qpos[frame]
                mujoco.mj_forward(model, data)
                print(f"  Frame {frame}/{T}")
            elif key == glfw.KEY_LEFT:
                frame = (frame - 1) % T
                data.qpos[:] = qpos[frame]
                mujoco.mj_forward(model, data)
                print(f"  Frame {frame}/{T}")
            elif key == glfw.KEY_R:
                frame = 0
                data.qpos[:] = qpos[frame]
                mujoco.mj_forward(model, data)
                playing = True
                last_step = time.time()
                print("  ↺ Reset to frame 0")
            elif key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)

    glfw.set_mouse_button_callback(window, mouse_button)
    glfw.set_cursor_pos_callback(window, mouse_move)
    glfw.set_scroll_callback(window, scroll)
    glfw.set_key_callback(window, key_callback)

    print("\n  Controls: SPACE=play/pause, →=step, ←=step back, R=reset, ESC=quit")
    print("  Mouse: Left drag=rotate, Middle/Scroll=zoom, Right drag=pan")
    print(f"  Playing {args.motion} at {args.fps:.0f} fps\n")

    dt_target = 1.0 / args.fps

    while not glfw.window_should_close(window):
        viewport = mujoco.MjrRect(0, 0, width, height)
        now = time.time()

        if playing and (now - last_step >= dt_target):
            frame = (frame + 1) % T
            data.qpos[:] = qpos[frame]
            mujoco.mj_forward(model, data)

            # Auto-track pelvis
            if pelvis_id >= 0:
                cam.lookat[:] = data.xpos[pelvis_id].copy()

            last_step = now

        mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
        mujoco.mjr_render(viewport, scene, mj_context)

        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.terminate()
    print("Viewer closed.")


if __name__ == "__main__":
    main()
