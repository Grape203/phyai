"""Runtime configuration for the WALL-OSS-0.5 PhyAI plugin.

The model, processor, normalizer, and action decoding logic remain owned by
the official Wall-X 1.1.0 harrix adapter. This config only validates paths
and records dimensions needed by the scheduler/example layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


def _sum_dim(config: dict[str, int] | None, *, name: str) -> int:
    if not isinstance(config, dict) or not config:
        raise ValueError(f"{name} must be a non-empty dict, got {type(config).__name__}.")
    try:
        return sum(int(v) for v in config.values())
    except Exception as exc:
        raise ValueError(f"failed to sum {name}: {config}") from exc


def _read_yaml(path: Path) -> dict:
    try:
        import yaml
    except Exception as exc:
        raise RuntimeError("PyYAML is required to read WALL-OSS-0.5 train config.") from exc
    with path.open("r") as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def _task_block(raw: dict) -> dict:
    task = raw.get("task") or {}
    if isinstance(task, dict) and task:
        return task
    return raw


@dataclass(frozen=True)
class WallOSS05Config:
    checkpoint_dir: Path
    train_config_path: Path
    model_type: str
    vocab_size: int
    action_dim: int
    proprio_dim: int
    action_horizon: int
    norm_key: str = "x2_normal"
    architecture: str = "qwen2_5"
    action_mode: str = "flow"
    cam_names: tuple[str, ...] = ("face_view", "right_wrist_view")

    @classmethod
    def from_paths(
        cls,
        checkpoint_dir: str | Path,
        train_config_path: str | Path,
        *,
        norm_key: str = "x2_normal",
        architecture: str = "qwen2_5",
        action_mode: str = "flow",
        cam_names: tuple[str, ...] | list[str] = ("face_view", "right_wrist_view"),
        action_horizon: int | None = None,
    ) -> "WallOSS05Config":
        checkpoint_dir = Path(checkpoint_dir)
        train_config_path = Path(train_config_path)

        if not checkpoint_dir.is_dir():
            raise NotADirectoryError(f"checkpoint_dir is not a directory: {checkpoint_dir}")

        for required in (
            "config.json",
            "model.safetensors",
            "normalizer_action.pth",
            "normalizer_propri.pth",
            "tokenizer.json",
            "preprocessor_config.json",
        ):
            path = checkpoint_dir / required
            if not path.is_file():
                raise FileNotFoundError(f"missing WALL-OSS-0.5 checkpoint file: {path}")

        if not train_config_path.is_file():
            raise FileNotFoundError(f"train_config_path does not exist: {train_config_path}")

        model_cfg = json.loads((checkpoint_dir / "config.json").read_text())
        model_type = str(model_cfg.get("model_type", ""))
        if model_type != "qwen2_5_vl":
            raise ValueError(
                "expected WALL-OSS-0.5 model_type=qwen2_5_vl, "
                f"got {model_type}."
            )
        if "vocab_size" not in model_cfg:
            raise ValueError(f"missing required key vocab_size in {checkpoint_dir / 'config.json'}")

        train_cfg = _read_yaml(train_config_path)
        task = _task_block(train_cfg)
        data = train_cfg.get("data") or {}

        dof_config = task.get("dof_config") or train_cfg.get("dof_config") or data.get("dof_config")
        agent_pos_config = (
            task.get("agent_pos_config")
            or train_cfg.get("agent_pos_config")
            or data.get("agent_pos_config")
        )

        if action_horizon is None:
            action_horizon = (
                task.get("action_horizon_flow")
                or train_cfg.get("action_horizon_flow")
                or data.get("action_horizon_flow")
                or task.get("action_horizon")
                or train_cfg.get("action_horizon")
                or data.get("action_horizon")
                or 32
            )

        return cls(
            checkpoint_dir=checkpoint_dir,
            train_config_path=train_config_path,
            model_type=model_type,
            vocab_size=int(model_cfg["vocab_size"]),
            action_dim=_sum_dim(dof_config, name="dof_config"),
            proprio_dim=_sum_dim(agent_pos_config, name="agent_pos_config"),
            action_horizon=int(action_horizon),
            norm_key=str(norm_key),
            architecture=str(architecture),
            action_mode=str(action_mode),
            cam_names=tuple(str(x) for x in cam_names),
        )
