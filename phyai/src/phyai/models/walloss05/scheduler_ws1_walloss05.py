"""Single-card scheduler for the WALL-OSS-0.5 PhyAI plugin."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from phyai.models.walloss05.configuration_walloss05 import WallOSS05Config
from phyai.models.walloss05.model_runner_walloss05 import WallOSS05Runner
from phyai.runtime.schedule import Scheduler


@dataclass
class WallOSS05PredictRequest:
    """One WALL-OSS-0.5 policy request.

    The official Wall-X harrix adapter consumes a payload dict with
    observation, instruction, and optional flow noise.
    """

    observation: dict[str, Any]
    instruction: str
    noise: np.ndarray | None = None


class WallOSS05WS1Scheduler(Scheduler):
    def __init__(
        self,
        runner: WallOSS05Runner,
        config: WallOSS05Config,
        *,
        max_batch_size: int = 1,
    ) -> None:
        self.runner = runner
        self.config = config
        self.max_batch_size = int(max_batch_size)
        if self.max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}.")

    def setup(self) -> None:
        self.runner.setup()

    def step(self, request: WallOSS05PredictRequest):
        if not isinstance(request, WallOSS05PredictRequest):
            raise TypeError(f"unsupported WALL-OSS-0.5 request type: {type(request).__name__}")

        payload = {
            "observation": request.observation,
            "instruction": request.instruction,
            "noise": request.noise,
        }
        actions = self.runner.predict_batch([payload])
        if len(actions) != 1:
            raise RuntimeError(f"expected one action output, got {len(actions)}.")
        return actions[0]

    def close(self) -> None:
        self.runner.close()


__all__ = ["WallOSS05PredictRequest", "WallOSS05WS1Scheduler"]
