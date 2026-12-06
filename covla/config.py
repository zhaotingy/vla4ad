from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class CoVLAConfig:
    """
    Configuration matching paper's experiment setup.

    Paper model (requires ~24GB+ VRAM):
    - Vision: CLIP ViT-L/14
    - Language: Llama-2 7B
    - Speed embedding MLP
    - Trajectory query tokens

    Set model_size="paper" for exact paper architecture (Mistral 7B).
    Set model_size="mixtral" for Mixtral 8x7B MoE (48GB GPU).
    Set model_size="light" for lightweight version (free Colab).
    """

    # Model selection: "light", "paper", or "mixtral"
    model_size: str = "paper"  # "light" (~8GB), "paper" (~14GB FP16), "mixtral" (~26GB FP16 active)

    # Model options
    # light:   CLIP ViT-B/32 + TinyLlama 1.1B   (~8GB VRAM, free Colab)
    # paper:   CLIP ViT-L/14 + Mistral 7B        (~14GB FP16, 24GB GPU)
    # mixtral: CLIP ViT-L/14 + Mixtral 8x7B MoE  (~26GB active FP16, 48GB GPU)
    vision_encoder_light: str = "openai/clip-vit-base-patch32"
    language_model_light: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    vision_encoder_paper: str = "openai/clip-vit-large-patch14"
    language_model_paper: str = "mistralai/Mistral-7B-Instruct-v0.2"
    vision_encoder_mixtral: str = "openai/clip-vit-large-patch14"
    language_model_mixtral: str = "mistralai/Mixtral-8x7B-Instruct-v0.1"

    # Trajectory (paper uses 10 points, sampled from 60)
    trajectory_points: int = 10  # Paper: "10 points uniformly sampled"
    trajectory_dim: int = 3  # x, y, z
    trajectory_horizon: float = 3.0  # seconds

    # Ego state embedding (paper includes ego vehicle speed)
    use_extended_ego_state: bool = False  # Use [vEgo, aEgo, steering] instead of just speed
    ego_state_dim: int = 3  # vEgo, aEgo, steeringAngleDeg

    # Navigation command input (high-level instruction like Google Maps)
    use_nav_cmd: bool = False  # Add nav command (LEFT/RIGHT/STRAIGHT) as input
    num_nav_cmds: int = 3  # Number of navigation commands

    # Temporal modeling (multi-frame input, always enabled)
    num_history_frames: int = 2  # Number of history frames (at 2Hz, 2 frames = 1 second of history)

    # Training
    batch_size: int = 8
    eval_batch_size: int = 16  # Eval has no gradients, can use larger batch
    learning_rate: float = 2e-5
    num_epochs: int = 10

    # Loss weights (paper: equally weighted)
    caption_weight: float = 0.5
    trajectory_weight: float = 0.5
    smoothing_weight: float = 0.1  # Smoothing loss to reduce trajectory wobble

    # Data split (80/20, no test)
    train_ratio: float = 0.80
    val_ratio: float = 0.20
    test_ratio: float = 0.0

    # Data subsampling (to cover more videos with less compute)
    # sample_stride=1: use all samples (default)
    # sample_stride=2: use every 2nd sample (2x video coverage, same compute)
    # sample_stride=3: use every 3rd sample (3x video coverage, same compute)
    sample_stride: int = 1

    # Performance optimization
    gradient_accumulation_steps: int = 1  # Accumulate gradients over N steps (simulate larger batch)
    quantize: str = "none"  # "none", "8bit", or "4bit" — reduces LLM memory, enables larger batch size

    # Extra R2 loss: CE on tokens before the first \n in caption (= R2 prefix)
    caption_r2_weight: float = 1.0
    # Val R2 metrics (generate_caption): 1-based epoch index; skip before this to save time.
    # R2 is always computed on the last epoch as well (so 1-epoch runs still get R2).
    eval_r2_from_epoch: int = 2

    # Trajectory-only distillation: add distill_traj_weight * MSE(student pred, frozen teacher pred).
    # Teacher forward uses GT captions for conditioning (same as student). Works across different LLM/tokenizers.
    distill_traj_weight: float = 0.0  # 0 = off; try ~0.2–1.0 with teacher=CoVLAAgentPaper(...)
    # Trajectory-query hidden distillation: MSE(projector(student LLM hiddens), teacher hiddens) at the 10 query
    # positions (before Trajectory MLP). Student gets a Linear(student_llm_dim -> distill_teacher_llm_dim).
    distill_traj_feat_weight: float = 0.0
    distill_teacher_llm_dim: Optional[int] = None  # e.g. 4096 for Mistral-7B; required if distill_traj_feat_weight > 0

    # Data augmentation (only applied during training)
    augment_trajectory: bool = True  # Add noise to GT trajectory
    augment_ego_state: bool = True   # Add noise to ego state
    augment_image: bool = True       # Color jitter on images
    trajectory_noise_std: float = 0.05  # meters
    ego_state_noise_std: float = 0.02   # relative (2%)

    # Frame sampling (paper: 2Hz)
    frame_sample_rate: int = 2  # Hz

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Image (CLIP native sizes: ViT-L/14=224, ViT-B/32=224)
    image_size: int = 224

    # LoRA
    use_lora: bool = True
    lora_rank: int = 16

    # Diffusion trajectory head (optional; replaces deterministic TrajectoryMLP)
    use_diffusion_trajectory: bool = False
    diffusion_num_timesteps: int = 50
    diffusion_hidden_dim: int = 256
    diffusion_cond_dim: int = 256  # projected from LLM dim for the noise MLP
    # Scale to normalize trajectory before diffusion. Either a single float (uniform) or
    # a tuple/list of 3 floats (forward, lateral, height) for per-dimension normalization.
    diffusion_traj_scale: tuple = (20.0, 2.0, 0.5)
    diffusion_loss_bins: int = 5  # log noise MSE averaged over t bins (train)
    train_viz_interval: int = 250  # visualize a training sample every N global steps
    diffusion_eval_num_samples: int = 8  # default K for eval image fan (set generate_eval_images diffusion_fan_k)
    diffusion_viz_num_samples: int = 1  # training viz (diffusion): N independent sample() curves + always Pred(x0_hat); N=0 → x0_hat only
    # Extra MSE(pred_trajectory, GT) inside trajectory_loss when using diffusion; pred is x0_hat from random t.
    # Default 0 = noise-only (hard to "overfit" paths like MLP). Try 0.5–2.0 when you want direct path fit / overfit debug.
    diffusion_aux_x0_weight: float = 0.0
    # traj_diffusion LR = learning_rate * this (1.0 = same as rest). With learning_rate ~2e-5, try 5–10 first.
    diffusion_lr_multiplier: float = 1.0
    # If True, print example 0 every 100 optimizer steps (uses model.global_step; interval hardcoded in head).
    diffusion_debug_forward: bool = False
    # Classifier-free guidance: randomly drop conditioning during training to enable diverse sampling.
    diffusion_cfg_dropout: float = 0.1  # probability of zeroing cond during training (0 = disabled)
    diffusion_cfg_scale: float = 1.0    # guidance scale for main prediction / evaluate() (1.0 = best ADE)
    diffusion_cfg_fan_scale: float = 0.7  # guidance scale for fan samples in generate_eval_images (<1.0 = more diversity)

    visual_backbone: str = "clip"  # "clip" or "shared_vae"
    vae_checkpoint: str = "stabilityai/sd-vae-ft-mse"
    output_dir: str = "."

    # World model: predict future visual tokens after trajectory queries (0.5s @ 2Hz).
    use_world_model: bool = False
    world_frame_offset: int = 1  # next frame at 2Hz
    world_loss_weight: float = 0.5
    vae_world_residual: bool = False  # Predict a change from the latest frame's posterior mean.

    world_target: Optional[str] = None  # Legacy default follows the visual backbone.

    @property
    def vision_encoder(self) -> str:
        return getattr(self, f"vision_encoder_{self.model_size}")

    @property
    def language_model(self) -> str:
        return getattr(self, f"language_model_{self.model_size}")

    @property
    def world_target_type(self) -> str:
        if self.world_target is not None:
            return self.world_target
        return "vae_latent" if self.visual_backbone == "shared_vae" else "clip_patches"
