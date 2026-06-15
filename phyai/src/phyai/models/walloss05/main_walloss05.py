"""WALL-OSS-0.5 plugin entry for PhyAI.

Scope:
- single-card WS1 inference only;
- official Wall-X 1.1.0 harrix adapter is the source of truth;
- no serving, simulator, quantization, or kernel optimization in this first step.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from phyai.engine import Engine, Entry, EntryArgs
from phyai.models.walloss05.configuration_walloss05 import WallOSS05Config
from phyai.models.walloss05.model_runner_walloss05 import WallOSS05Runner
from phyai.models.walloss05.scheduler_ws1_walloss05 import (
    WallOSS05PredictRequest,
    WallOSS05WS1Scheduler,
)


@dataclass
class WallOSS05Args(EntryArgs):
    checkpoint_dir: str | Path
    train_config_path: str | Path
    max_batch_size: int = 1
    norm_key: str = "x2_normal"
    architecture: str = "qwen2_5"
    action_mode: str = "flow"
    action_horizon: int | None = None
    cam_names: tuple[str, ...] = ("face_view", "right_wrist_view")


@Engine.register
class WallOSS05Entry(Entry):
    name: ClassVar[str] = "walloss05"
    args_cls: ClassVar[type[EntryArgs]] = WallOSS05Args

    def __init__(self) -> None:
        self.config: WallOSS05Config | None = None
        self.runner: WallOSS05Runner | None = None
        self.scheduler: WallOSS05WS1Scheduler | None = None

    def setup(self, args: WallOSS05Args) -> None:  # type: ignore[override]
        self.config = WallOSS05Config.from_paths(
            args.checkpoint_dir,
            args.train_config_path,
            norm_key=args.norm_key,
            architecture=args.architecture,
            action_mode=args.action_mode,
            cam_names=args.cam_names,
            action_horizon=args.action_horizon,
        )
        self.runner = WallOSS05Runner(self.config)
        self.scheduler = WallOSS05WS1Scheduler(
            self.runner,
            self.config,
            max_batch_size=args.max_batch_size,
        )
        self.scheduler.setup()

    def step(self, request: WallOSS05PredictRequest):  # type: ignore[override]
        if self.scheduler is None:
            raise RuntimeError("WallOSS05Entry.step called before setup().")
        return self.scheduler.step(request)

    def close(self) -> None:
        if self.scheduler is not None:
            self.scheduler.close()
            self.scheduler = None
        self.runner = None
        self.config = None


__all__ = ["WallOSS05Args", "WallOSS05Entry", "WallOSS05PredictRequest"]
