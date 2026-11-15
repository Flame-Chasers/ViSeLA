# Multi-Grained Vision Language Pre-Training: Aligning Texts with Visual Concepts (https://arxiv.org/abs/2111.08276)
# Github: https://github.com/zengyan-97/X-VLM
# Copyright (c) 2022, ByteDance Inc.
# All rights reserved.

from typing import Union, Dict, Any
import logging
import os

from utils.hdfs_io import hexists, hmkdir
from utils.torch_io import save as hdfs_torch_save, load as load_checkpoint
logger = logging.getLogger(__name__)


class Checkpointer:
    def __init__(self,
                 serialization_dir: str = ".output") -> None:
        self._serialization_dir = serialization_dir
        if not hexists(self._serialization_dir):
            hmkdir(self._serialization_dir)

    def save_checkpoint(self,
                        epoch: Union[int, str],
                        model_state: Dict[str, Any],
                        training_states: Dict[str, Any],
                        step: int = -1) -> None:
        """
        Save ckpt to local or HDFS
        """
        if step > 0:
            model_path = os.path.join(
                self._serialization_dir, "model_state_step_{}.th".format(step))
            hdfs_torch_save(model_state, model_path)

        else:
            model_path = os.path.join(
                self._serialization_dir, "model_state_epoch_{}.th".format(epoch))

            training_path = os.path.join(self._serialization_dir,
                                         "training_state_latest.th")
            hdfs_torch_save(model_state, model_path)
            hdfs_torch_save({**training_states, "epoch": epoch,
                             "model_checkpoint": os.path.basename(model_path)}, training_path)

    def restore_checkpoint(self, model, optimizer, scheduler=None, step_per_epoch=None):
        training_path = os.path.join(self._serialization_dir, "training_state_latest.th")
        if not hexists(training_path):
            raise FileNotFoundError(f"Resume training state not found: {training_path}")
        state = load_checkpoint(training_path, map_location="cpu")
        if not isinstance(state, dict) or "epoch" not in state:
            raise ValueError(f"Resume training state requires epoch: {training_path}")
        epoch = state["epoch"]
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Resume epoch must be a nonnegative integer")
        optimizer_state = state.get("optimizer", state)
        if not isinstance(optimizer_state, dict) or not {"state", "param_groups"} <= optimizer_state.keys():
            raise ValueError("Resume training state requires optimizer state and param_groups")
        model_name = state.get("model_checkpoint", f"model_state_epoch_{epoch}.th")
        if not isinstance(model_name, str) or os.path.basename(model_name) != model_name:
            raise ValueError("Resume model_checkpoint must be a filename in the checkpoint directory")
        model_path = os.path.join(self._serialization_dir, model_name)
        if not hexists(model_path):
            raise FileNotFoundError(f"Resume model checkpoint not found: {model_path}")
        checkpoint = load_checkpoint(model_path, map_location="cpu")
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict) or not checkpoint["model"]:
            raise ValueError(f"Resume checkpoint requires nonempty model weights: {model_path}")
        target = model.module if hasattr(model, "module") else model
        target.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict({key: optimizer_state[key] for key in ("state", "param_groups")})
        if scheduler is not None:
            if "scheduler" in state:
                scheduler.load_state_dict(state["scheduler"])
            elif step_per_epoch is not None:
                for _ in range((epoch + 1) * step_per_epoch):
                    scheduler.step()
            else:
                raise ValueError("Legacy resume requires step_per_epoch to restore the scheduler")
        logger.info("Resumed model and training state from %s at epoch %s", model_path, epoch)
        return epoch + 1
