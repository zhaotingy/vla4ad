"""Compatibility imports for earlier notebooks and serialized CoVLA checkpoints."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from PIL import Image
import numpy as np
import math
import json
import os
import textwrap

from covla.config import (
    CoVLAConfig,
)
from covla.data import (
    NAV_COMMANDS,
    NAV_CMD_TO_IDX,
    EGO_STATE_SCALES,
    get_nav_cmd,
    normalize_ego_state,
    denormalize_ego_state,
    format_r2_emma,
    parse_r2_from_caption,
    CoVLADatasetPaper,
)
from covla.model import (
    CoVLAAgentPaper,
    TrajectoryMLP,
    TrajectoryDiffusionHead,
    _extract_ddpm,
    load_model,
)
from covla.training import (
    CoVLATrainerPaper,
)
from covla.evaluation import (
    compute_ade,
    compute_fde,
    score_driving_predictions,
)
from covla.visualization import (
    _plot_vae_frames,
    _add_caption_footer,
    visualize_vae_prediction,
    _plot_epoch_trajectory,
    device_to_camera,
    camera_to_image,
    plot_trajectory_on_image,
    visualize_sample,
    visualize_dataset_sample,
    save_loss_plot,
    plot_training_curves,
    _draw_trajectory,
    _to_numpy,
    _load_frame,
    _load_frames,
    _load_next_frame,
    _predict_sample,
    visualize,
    generate_eval_images,
    find_worst_predictions,
)


if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║           CoVLA-Agent - Exact Paper Implementation                    ║
╠═══════════════════════════════════════════════════════════════════════╣
║  Paper: https://arxiv.org/pdf/2408.10845                              ║
║                                                                       ║
║  Section 4: Experiments                                               ║
║  - Dataset: 70% train / 15% val / 15% test                            ║
║  - Frame sampling: 2Hz                                                ║
║  - Trajectory: 10 points (uniformly sampled from 60)                  ║
║  - Loss: 0.5 * caption_CE + 0.5 * trajectory_MSE                      ║
║  - Metrics: ADE, FDE                                                  ║
║                                                                       ║
║  Paper Results:                                                       ║
║  - Predicted captions: ADE=0.955, FDE=2.239                           ║
║  - GT captions: ADE=0.814, FDE=1.655                                  ║
╚═══════════════════════════════════════════════════════════════════════╝

USAGE IN COLAB:
===============

# 1. Load data (states, captions, image_files from previous cells)

# 2. Create datasets
config = CoVLAConfig(device="cuda")
train_dataset = CoVLADatasetPaper(states, captions_data, image_files, config, split="train")
val_dataset = CoVLADatasetPaper(states, captions_data, image_files, config, split="val")

# 3. Create model and trainer
model = CoVLAAgentPaper(config)
trainer = CoVLATrainerPaper(model, config)

# 4. Train
history = trainer.train(train_dataset, val_dataset, num_epochs=10)

# 5. Plot results
plot_training_curves(history)

# 6. Visualize predictions
visualize_prediction_paper(model, val_dataset[0])
""")
