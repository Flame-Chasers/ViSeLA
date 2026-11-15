#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Multi-Grained Vision Language Pre-Training: Aligning Texts with Visual Concepts
# Based on X2-VLM utils/torch_io.py

import io
import torch

from .hdfs_io import hopen


def load_torch_checkpoint(filepath_or_buffer, **kwargs):
    """Load a PyTorch checkpoint across PyTorch 1.13-2.6+ (allowing pickled EasyDict configs)."""
    if "weights_only" not in kwargs:
        try:
            return torch.load(filepath_or_buffer, weights_only=False, **kwargs)
        except TypeError:
            return torch.load(filepath_or_buffer, **kwargs)
    return torch.load(filepath_or_buffer, **kwargs)


def load(filepath: str, **kwargs):
    """ load model """
    if not filepath.startswith("hdfs://"):
        return load_torch_checkpoint(filepath, **kwargs)
    with hopen(filepath, "rb") as reader:
        accessor = io.BytesIO(reader.read())
        state_dict = load_torch_checkpoint(accessor, **kwargs)
        del accessor
        return state_dict


def save(obj, filepath: str, **kwargs):
    """ save model """
    if filepath.startswith("hdfs://"):
        with hopen(filepath, "wb") as writer:
            torch.save(obj, writer, **kwargs)
    else:
        torch.save(obj, filepath, **kwargs)
