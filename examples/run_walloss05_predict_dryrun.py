"""Run WALL-OSS-0.5 policy inference through the PhyAI engine plugin path.

This example mirrors the official Wall-X 1.1.0 ``scripts/fake_inference.py``
LIBERO-style smoke test, then compares the PhyAI Engine output against a saved
official baseline .npy file.

Run with the WALL-OSS-0.5 environment, for example::

    PYTHONPATH=/phyai_workspace/src/phyai/phyai/src:/phyai_workspace/src/wall-x_main_0p5_clone:$PYTHONPATH \\
    CUDA_VISIBLE_DEVICES=7 \\
    python examples/run_walloss05_predict_dryrun.py \\
      --checkpoint /data/share/x-square-robot/wall-oss-0.5 \\
      --train-config /phyai_workspace/notes/walloss05_official_baseline_20260615/walloss05_baseline_libero_x2.yml \\
      --baseline /phyai_workspace/notes/walloss05_official_baseline_20260615/official_action_seed0_run1.npy
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from phyai.engine import Engine, EngineArgs
from phyai.engine_config import DeviceConfig, EngineConfig, RuntimeConfig
from phyai.models.walloss05.main_walloss05 import WallOSS05Args
from phyai.models.walloss05.scheduler_ws1_walloss05 import WallOSS05PredictRequest


def _right_gripper_dim_from_train_config(train_config: dict) -> int:
    layout = train_config.get("agent_pos_config") or train_config.get("task", {}).get(
        "agent_pos_config", {}
    )
    if not isinstance(layout, dict):
        return 1

    gripper_dim = 1
    for key, dim in layout.items():
        bare = key.replace("follow_", "").replace("master_", "")
        if bare == "right_gripper":
            gripper_dim = int(dim)
            break

    norm_dim = int(train_config.get("_libero_proprio_norm_dim") or 0)
    real_dim = sum(int(v) for k, v in layout.items() if k != "action_padding")
    if norm_dim == real_dim + 1:
        gripper_dim += 1
    return max(1, gripper_dim)


def _build_fake_observation(seed: int, image_size: int, gripper_dim: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "eef_pos": rng.normal(size=(3,)).astype(np.float32),
        "eef_axisangle": rng.normal(size=(3,)).astype(np.float32),
        "gripper": rng.normal(size=(gripper_dim,)).astype(np.float32),
        "face_view": rng.integers(0, 256, (image_size, image_size, 3), dtype=np.uint8),
        "wrist_view": rng.integers(0, 256, (image_size, image_size, 3), dtype=np.uint8),
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--norm-key", type=str, default="x2_normal")
    parser.add_argument("--instruction", type=str, default="pick up the object")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if not args.checkpoint.is_dir():
        raise NotADirectoryError(f"--checkpoint must be a directory: {args.checkpoint}")
    if not args.train_config.is_file():
        raise FileNotFoundError(f"--train-config not found: {args.train_config}")
    if args.baseline is not None and not args.baseline.is_file():
        raise FileNotFoundError(f"--baseline not found: {args.baseline}")

    _set_seed(args.seed)

    engine = Engine(
        EngineArgs(
            plugin="walloss05",
            plugin_args=WallOSS05Args(
                checkpoint_dir=args.checkpoint,
                train_config_path=args.train_config,
                max_batch_size=1,
                norm_key=args.norm_key,
                architecture="qwen2_5",
                action_mode="flow",
                action_horizon=None,
                cam_names=("face_view", "right_wrist_view"),
            ),
            config=EngineConfig(
                device=DeviceConfig(target=args.device, params_dtype=torch.float32),
                runtime=RuntimeConfig(use_cuda_graph=False),
            ),
        )
    )

    try:
        # Use the official adapter train_config after setup because it contains
        # checkpoint-derived runtime fields such as _libero_proprio_norm_dim.
        adapter = engine.entry.runner.adapter  # type: ignore[attr-defined]
        train_config = getattr(adapter, "_train_config", {})
        action_horizon = int(getattr(adapter, "_action_horizon", -1))
        action_dim_internal = int(getattr(adapter, "_action_dim", -1))
        norm_key = getattr(adapter, "_norm_key", None)
        gripper_dim = _right_gripper_dim_from_train_config(train_config)

        request = WallOSS05PredictRequest(
            observation=_build_fake_observation(args.seed, args.image_size, gripper_dim),
            instruction=args.instruction,
            noise=None,
        )

        _set_seed(args.seed)
        action = engine.step(request)
        action = np.asarray(action)

        print(f"action shape          : {action.shape}")
        print(f"action dtype          : {action.dtype}")
        print(f"action min            : {float(action.min())}")
        print(f"action max            : {float(action.max())}")
        print(f"action mean           : {float(action.mean())}")
        print(f"action std            : {float(action.std())}")
        print(f"action_horizon        : {action_horizon}")
        print(f"action_dim_internal   : {action_dim_internal}")
        print(f"norm_key              : {norm_key}")

        if action.shape != (10, 7):
            raise AssertionError(f"decoded action shape {action.shape} != (10, 7)")
        if action.dtype != np.float32:
            raise AssertionError(f"decoded action dtype {action.dtype} != float32")
        if not np.isfinite(action).all():
            raise AssertionError("decoded action contains NaN or Inf")

        if args.baseline is not None:
            baseline = np.load(args.baseline)
            diff = np.abs(action - baseline)
            print(f"baseline shape        : {baseline.shape}")
            print(f"max_abs_diff          : {float(diff.max())}")
            print(f"mean_abs_diff         : {float(diff.mean())}")
            print(f"exact_equal           : {bool(np.array_equal(action, baseline))}")
            print(f"allclose_1e_6         : {bool(np.allclose(action, baseline, atol=1e-6, rtol=1e-6))}")
            if not np.array_equal(action, baseline):
                raise AssertionError("PhyAI walloss05 output does not exactly match official baseline.")

        print("WALLOSS05 ENGINE POLICY PREDICT DRY RUN PASSED")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
