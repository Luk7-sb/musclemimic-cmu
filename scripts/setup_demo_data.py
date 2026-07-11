#!/usr/bin/env python3
"""
Setup demo CMU data for MuscleMimic training.

Downloads pre-retargeted GMR caches for a few CMU demo motions,
so you can start training immediately without downloading the full AMASS dataset.

Usage:
    uv run python scripts/setup_demo_data.py
"""

import os
import sys

DEMO_MOTIONS = [
    "CMU/CMU/02/02_01_poses",
    "CMU/CMU/07/07_01_poses",
    "CMU/CMU/08/08_06_poses",
]


def setup():
    from loco_mujoco.smpl.retargeting import (
        load_retargeted_amass_trajectory,
        get_converted_amass_dataset_path,
        get_amass_dataset_path,
        get_smpl_model_path,
    )
    from musclemimic.utils.gmr_cache import try_download_gmr_cache

    print("=" * 60)
    print("MuscleMimic CMU Demo Data Setup")
    print("=" * 60)

    # Show paths
    print(f"\nAMASS data path:     {get_amass_dataset_path()}")
    print(f"SMPL model path:     {get_smpl_model_path()}")
    print(f"Retargeted cache:    {get_converted_amass_dataset_path()}")

    # Step 1: Verify SMPL-H models
    smpl_path = get_smpl_model_path()
    neutral_pkl = os.path.join(smpl_path, "SMPLH_NEUTRAL.pkl")
    if not os.path.exists(neutral_pkl):
        # Also check smplh subdir
        alt_path = os.path.join(os.path.dirname(smpl_path), "smplh", "SMPLH_NEUTRAL.pkl")
        if os.path.exists(alt_path):
            print("\n[✓] SMPL-H models found (smplh/)")
        else:
            print("\n[!] SMPL-H models not found!")
            print(f"    Expected: {neutral_pkl}")
            print("    Please download SMPL-H from https://mano.is.tue.mpg.de/")
            print("    Then run: musclemimic-set-smpl-model-path --path /path/to/smpl")
            print("    Then run: cd loco_mujoco/smpl && bash install_smplh.sh")
            sys.exit(1)
    else:
        print("\n[✓] SMPL-H models found")

    # Step 2: Check if CMU AMASS data is available
    amass_path = get_amass_dataset_path()
    cmu_path = os.path.join(amass_path, "CMU", "CMU")
    has_amass = os.path.exists(cmu_path) and len(os.listdir(cmu_path)) > 0

    if has_amass:
        n = sum(
            1 for root, _, files in os.walk(cmu_path)
            for f in files if f.endswith(".npz")
        )
        print(f"[✓] CMU AMASS data found ({n} motions)")
    else:
        print("[!] CMU AMASS data not found (retargeting will be skipped)")
        print("    Download from: https://amass.is.tue.mpg.de/")
        print("    Extract to the AMASS path shown above")
        print("    Then use: musclemimic-set-amass-path --path /path/to/amass")

    # Step 3: Pre-build retargeting cache for demo motions
    print(f"\n[3/3] Building retargeting cache for {len(DEMO_MOTIONS)} demo motions...")

    for i, motion in enumerate(DEMO_MOTIONS):
        print(f"\n  [{i+1}/{len(DEMO_MOTIONS)}] {motion}")
        try:
            # Try downloading pre-computed cache first
            cache_downloaded = try_download_gmr_cache(
                dataset_name=motion,
                env_name="MyoFullBody",
                cache_dir=get_converted_amass_dataset_path(),
                logger_override=None,
            )

            if cache_downloaded:
                print(f"    ✓ Downloaded pre-retargeted cache")
            elif has_amass:
                # Retarget from local AMASS
                print(f"    Retargeting from local AMASS data...")
                traj = load_retargeted_amass_trajectory(
                    env_name="MyoFullBody",
                    dataset_name=motion,
                    retargeting_method="gmr",
                )
                print(f"    ✓ Retargeted: {len(traj.data.qpos)} frames @ {traj.info.frequency:.1f}Hz")
            else:
                print(f"    ✗ No AMASS data and no pre-computed cache available")
                print(f"    Please download AMASS CMU data or the pre-retargeted caches")
                continue

        except Exception as e:
            print(f"    ✗ Failed: {e}")
            continue

    print(f"\n{'=' * 60}")
    print("Demo data setup complete!")
    print(f"\nNext: start training with:")
    print(f"  uv run fullbody/experiment.py --config-name=conf_fullbody_cmu_demo")
    print(f"\nOr evaluate pretrained checkpoint:")
    print(f"  uv run fullbody/eval.py --path hf://amathislab/mm-fullbody-base \\")
    print(f"    --motion_path {DEMO_MOTIONS[0]} --use_mujoco --mujoco_viewer")


if __name__ == "__main__":
    setup()
