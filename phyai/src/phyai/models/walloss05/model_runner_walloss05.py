"""Model runner wrapper for WALL-OSS-0.5.

The first PhyAI version deliberately reuses the official Wall-X 1.1.0 harrix
adapter. It does not reimplement Qwen2.5-VL, normalizers, processor setup,
or action decoding.
"""

from __future__ import annotations

from typing import Any

import torch

from phyai.models.walloss05.configuration_walloss05 import WallOSS05Config
from phyai.runtime.model_runner import ModelRunner


class WallOSS05Runner(ModelRunner):
    def __init__(self, config: WallOSS05Config) -> None:
        self.config = config
        self.adapter: Any | None = None

    def setup(self) -> None:
        if self.adapter is not None:
            return

        import wall_x._vendor.harrix.adapters  # noqa: F401
        from wall_x._vendor.harrix.adapters.registry import build_adapter
        from wall_x._vendor.harrix.eval_config import (
            EvalConfig,
            LiberoEnvParams,
            autofill_from_checkpoint,
        )

        cfg = EvalConfig()
        cfg.model.checkpoint_path = str(self.config.checkpoint_dir)
        cfg.model.train_config_path = str(self.config.train_config_path)
        cfg.model.norm_key = self.config.norm_key
        cfg.model.cam_names = list(self.config.cam_names)
        cfg.model.action_horizon = self.config.action_horizon
        cfg.model.architecture = self.config.architecture
        cfg.model.action_mode = self.config.action_mode
        cfg.env.libero = LiberoEnvParams(num_trials_per_task=1, task_indices=[0])
        cfg = autofill_from_checkpoint(cfg)

        self.adapter = build_adapter(cfg)

    def _require_adapter(self):
        if self.adapter is None:
            raise RuntimeError("WallOSS05Runner called before setup.")
        return self.adapter

    @torch.no_grad()
    def predict_batch(self, payloads: list[dict[str, Any]]):
        adapter = self._require_adapter()
        with torch.inference_mode():
            return adapter.predict_batch(payloads)

    @torch.no_grad()
    def forward(self, payloads: list[dict[str, Any]]):
        """Satisfy ModelRunner abstract API by delegating to official adapter path."""
        return self.predict_batch(payloads)

    def close(self) -> None:
        self.adapter = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
