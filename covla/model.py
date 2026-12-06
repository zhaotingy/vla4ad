import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .config import CoVLAConfig
from .losses import caption_losses, trajectory_smoothing_loss


class TrajectoryMLP(nn.Module):
    """
    MLP for trajectory prediction (per-query version).

    Paper Figure 5: Each trajectory query token → MLP → (x, y, z)
    """

    def __init__(self, input_dim: int, num_points: int = 10, coord_dim: int = 3):
        super().__init__()
        self.num_points = num_points
        self.coord_dim = coord_dim

        # Per-query MLP: each query token → (x, y, z)
        # Small hidden dim to avoid overfitting with limited data
        hidden_dim = 64

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            # nn.Dropout(0.2),
            nn.Linear(hidden_dim, coord_dim),  # Output 3 coords per query
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Trajectory query outputs (batch, num_points, hidden_dim)
        Returns:
            trajectory: (batch, num_points, coord_dim)
        """
        # Apply MLP to each query token
        return self.mlp(x)  # (batch, num_points, coord_dim)


def _extract_ddpm(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
    """Gather a[t] for each batch item and reshape to broadcast with x."""
    b = t.shape[0]
    out = a.gather(0, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


class TrajectoryDiffusionHead(nn.Module):
    """
    Minimal conditional DDPM on flattened trajectory (x₀-prediction).
    Conditioning: pooled trajectory-query LLM states (mean over queries).
    """

    def __init__(
        self,
        cond_dim: int,
        num_points: int,
        coord_dim: int,
        num_timesteps: int,
        hidden_dim: int,
        cond_proj_dim: int,
        traj_scale,  # float | tuple/list of coord_dim floats
        cfg_dropout_prob: float = 0.0,
    ):
        super().__init__()
        self.num_points = num_points
        self.coord_dim = coord_dim
        self.flat_dim = num_points * coord_dim
        self.num_timesteps = num_timesteps
        self.cfg_dropout_prob = cfg_dropout_prob
        if isinstance(traj_scale, (tuple, list)):
            assert len(traj_scale) == coord_dim, f"traj_scale must have {coord_dim} elements"
            scale_tensor = torch.tensor(traj_scale, dtype=torch.float32).view(1, 1, coord_dim)
        else:
            scale_tensor = torch.full((1, 1, coord_dim), float(traj_scale), dtype=torch.float32)
        self.register_buffer("traj_scale", scale_tensor)

        # Cosine schedule (Nichol & Dhariwal 2021) — guarantees ᾱ_T ≈ 0 for any T
        s = 0.008
        steps = torch.linspace(0, num_timesteps, num_timesteps + 1)
        f = torch.cos((steps / num_timesteps + s) / (1 + s) * (math.pi / 2)) ** 2
        alphas_cumprod_full = f / f[0]
        betas = 1 - (alphas_cumprod_full[1:] / alphas_cumprod_full[:-1])
        betas = betas.clamp(max=0.999)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_acp", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_acp", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance.clamp(min=1e-20))

        te = 64
        self.time_embed = nn.Embedding(num_timesteps, te)
        self.cond_proj = nn.Linear(cond_dim, cond_proj_dim)
        in_dim = self.flat_dim + cond_proj_dim + te
        self.eps_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.flat_dim),
        )

    def _predict_x0(self, x_flat: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x_flat: (B, flat_dim), t: (B,) long, cond: (B, cond_dim). Returns x0 prediction (normalized)."""
        te = self.time_embed(t)
        c = self.cond_proj(cond)
        h = torch.cat([x_flat, c, te], dim=-1)
        return self.eps_net(h)

    def training_loss_and_x0_hat(
        self,
        x0_phys: torch.Tensor,
        cond: torch.Tensor,
        debug_forward: bool = False,
        train_step: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x0_phys: (B, P, 3) in dataset units.
        Returns (loss, x0_hat, t, mse_per, x_t_phys) — x_t_phys is the noisy input at sampled t.
        """
        device = x0_phys.device
        B = x0_phys.shape[0]
        x0 = (x0_phys / self.traj_scale).reshape(B, -1).float()
        t = torch.randint(0, self.num_timesteps, (B,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)
        sqrt_acp = _extract_ddpm(self.sqrt_acp, t, x0.shape)
        sqrt_om = _extract_ddpm(self.sqrt_one_minus_acp, t, x0.shape)
        x_t = sqrt_acp * x0 + sqrt_om * noise
        cond_f = cond.float()
        if self.training and self.cfg_dropout_prob > 0:
            mask = (torch.rand(B, 1, device=device) >= self.cfg_dropout_prob).float()
            cond_f = cond_f * mask
        x0_hat_flat = self._predict_x0(x_t, t, cond_f)
        eps_pred = (x_t - sqrt_acp * x0_hat_flat) / (sqrt_om + 1e-8)

        i = 0
        x0_wp = x0[i].view(self.num_points, self.coord_dim).detach().cpu()
        xh_wp = x0_hat_flat[i].view(self.num_points, self.coord_dim).detach().cpu()
        def _fmt_wp(wp): return f"[{wp[0]:.3f},{wp[1]:.3f},{wp[2]:.3f}]"
        wps = [0, 4, 9] if self.num_points >= 10 else [0, self.num_points - 1]
        lines = [f"[diffusion] step={train_step} t={t[i].item()}"]
        for w in wps:
            lines.append(f"  wp{w}: gt={_fmt_wp(x0_wp[w])} pred={_fmt_wp(xh_wp[w])}")
        self.last_debug_info = "\n".join(lines)
        x0_hat = x0_hat_flat.view(B, self.num_points, self.coord_dim) * self.traj_scale
        x_t_phys = (x_t.view(B, self.num_points, self.coord_dim) * self.traj_scale).detach()
        loss = F.mse_loss(x0_hat, x0_phys)
        mse_per = ((x0_hat - x0_phys) ** 2).mean(dim=(1, 2)).detach()  # (B,) for bin logging
        return loss, x0_hat, t, mse_per, x_t_phys

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, cfg_scale: Optional[float] = None) -> torch.Tensor:
        """DDPM reverse with optional classifier-free guidance.
        cond: (B, cond_dim). cfg_scale: guidance weight (None = no CFG).
        Returns (B, P, 3) physical units."""
        self.eval()
        device = cond.device
        B = cond.shape[0]
        x = torch.randn(B, self.flat_dim, device=device, dtype=torch.float32)
        cond_f = cond.float()
        use_cfg = cfg_scale is not None and cfg_scale != 1.0 and self.cfg_dropout_prob > 0
        cond_uncond = torch.zeros_like(cond_f) if use_cfg else None
        for ti in reversed(range(self.num_timesteps)):
            t = torch.full((B,), ti, device=device, dtype=torch.long)
            x0_pred = self._predict_x0(x, t, cond_f)
            if use_cfg:
                x0_uncond = self._predict_x0(x, t, cond_uncond)
                x0_pred = x0_uncond + cfg_scale * (x0_pred - x0_uncond)
            sqrt_acp = _extract_ddpm(self.sqrt_acp, t, x.shape)
            sqrt_om_ab = _extract_ddpm(self.sqrt_one_minus_acp, t, x.shape)
            eps = (x - sqrt_acp * x0_pred) / (sqrt_om_ab + 1e-8)
            beta_t = _extract_ddpm(self.betas, t, x.shape)
            sr = _extract_ddpm(self.sqrt_recip_alphas, t, x.shape)
            mean = sr * (x - beta_t / sqrt_om_ab * eps)
            if ti > 0:
                noise = torch.randn_like(x)
                var = _extract_ddpm(self.posterior_variance, t, x.shape)
                x = mean + torch.sqrt(var) * noise
            else:
                x = mean
        x = x.view(B, self.num_points, self.coord_dim) * self.traj_scale
        return x


class CoVLAAgentPaper(nn.Module):
    """
    CoVLA-Agent following paper's architecture exactly.

    Architecture:
    - Vision Encoder: Processes input frames
    - Language Model: Generates traffic scene descriptions
    - Trajectory MLP: Outputs 10 (x, y, z) coordinates

    Training:
    - Task 1: Traffic Scene Description (Cross-Entropy loss)
    - Task 2: Trajectory Prediction (MSE loss)
    - Combined loss: 0.5 * CE + 0.5 * MSE
    """

    def __init__(self, config: CoVLAConfig):
        super().__init__()
        self.config = config
        self.global_step = 0  # training forwards with trajectories; used for diffusion_debug_forward

        # Vision Encoder
        print("Loading Vision Encoder...")
        self.shared_vae = config.visual_backbone == "shared_vae"
        self.vae_world_target = config.use_world_model and config.world_target_type == "vae_latent"
        if config.world_target_type not in ("vae_latent", "clip_patches"):
            raise ValueError(f"Unknown world target: {config.world_target_type}")
        if self.shared_vae and config.use_world_model and not self.vae_world_target:
            raise ValueError("CLIP patch targets require a CLIP visual backbone")
        if self.shared_vae or self.vae_world_target:
            from diffusers import AutoencoderKL
            if self.shared_vae:
                vae = AutoencoderKL.from_pretrained(config.vae_checkpoint)
            else:
                # Loading the extra frozen target must preserve CLIP's seeded adapter initialization.
                with torch.random.fork_rng(devices=[]):
                    vae = AutoencoderKL.from_pretrained(config.vae_checkpoint)
            vae.requires_grad_(False)
            channels = vae.config.block_out_channels
            stride = 2 ** (len(channels) - 1)
            if config.image_size % stride:
                raise ValueError(f"image_size must be divisible by VAE stride {stride}")
            self.grid_size = config.image_size // stride
        if self.shared_vae:
            self.vision_encoder = vae
            self.vision_dim = channels[-1]
        elif config.visual_backbone == "clip":
            from transformers import CLIPModel, CLIPProcessor
            self.vision_encoder = CLIPModel.from_pretrained(config.vision_encoder)
            self.vision_processor = CLIPProcessor.from_pretrained(config.vision_encoder)
            self.vision_dim = self.vision_encoder.config.vision_config.hidden_size
            if self.vae_world_target:
                self.target_vae = vae
        else:
            raise ValueError(f"Unknown visual_backbone: {config.visual_backbone}")
        self.vision_encoder.requires_grad_(False)

        # Language Model
        print("Loading Language Model...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(config.language_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs = {"torch_dtype": torch.float16 if config.device == "cuda" else torch.float32}
        if config.quantize == "8bit":
            load_kwargs["load_in_8bit"] = True
            print("  Loading LLM in 8-bit (QLoRA) — ~50% less VRAM")
        elif config.quantize == "4bit":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            print("  Loading LLM in 4-bit (QLoRA NF4) — ~75% less VRAM")
        # MoE models (Mixtral) need device_map to handle expert routing across memory
        if config.model_size == "mixtral":
            load_kwargs["device_map"] = "auto"
            print("  Loading MoE model with device_map='auto'")
        self.language_model = AutoModelForCausalLM.from_pretrained(
            config.language_model,
            **load_kwargs,
        )

        # Prepare quantized model for training (freeze base, enable gradient on adapters)
        if config.quantize != "none":
            from peft import prepare_model_for_kbit_training
            self.language_model = prepare_model_for_kbit_training(self.language_model)

        # Apply LoRA for efficient fine-tuning
        if config.use_lora:
            self._apply_lora()

        # Dimensions
        # Use hidden_size from vision model (patch tokens), not projection_dim (CLS only)
        self.llm_dim = self.language_model.config.hidden_size  # 2048 (TinyLlama) or 4096 (Llama-2)

        # Vision projection to LLM space (projects each patch token)
        self.vision_projection = nn.Linear(self.vision_dim, self.llm_dim)

        if self.shared_vae:
            self.spatial_position = nn.Parameter(torch.randn(1, self.grid_size ** 2, self.llm_dim) * 0.02)
        if (self.shared_vae or self.vae_world_target) and config.device == "cuda":
            self.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        # Trajectory query tokens (paper: learnable queries for trajectory prediction)
        self.num_trajectory_queries = config.trajectory_points  # 10 queries for 10 waypoints
        self.trajectory_queries = nn.Parameter(
            torch.randn(1, self.num_trajectory_queries, self.llm_dim) * 0.02
        )

        # Ego state embedding (paper: embeds ego vehicle speed)
        # Input dim: 1 for speed only, or ego_state_dim for extended state
        input_dim = config.ego_state_dim if config.use_extended_ego_state else 1
        self.speed_embedding = nn.Linear(input_dim, self.llm_dim)
        self.use_extended_ego_state = config.use_extended_ego_state

        # Navigation command embedding (optional)
        self.use_nav_cmd = config.use_nav_cmd
        if config.use_nav_cmd:
            self.nav_cmd_embedding = nn.Embedding(config.num_nav_cmds, self.llm_dim)

        # Temporal modeling (multi-frame input via concatenation)
        self.num_frames = config.num_history_frames + 1  # e.g., 3 frames for 2 history
        # Concat fusion: no extra params needed - just concatenate all frame tokens

        # Trajectory head: paper MLP, or optional conditional DDPM on flattened path
        self.use_diffusion_trajectory = config.use_diffusion_trajectory
        if self.use_diffusion_trajectory:
            self.traj_diffusion = TrajectoryDiffusionHead(
                cond_dim=self.llm_dim,
                num_points=config.trajectory_points,
                coord_dim=config.trajectory_dim,
                num_timesteps=config.diffusion_num_timesteps,
                hidden_dim=config.diffusion_hidden_dim,
                cond_proj_dim=config.diffusion_cond_dim,
                traj_scale=config.diffusion_traj_scale,
                cfg_dropout_prob=config.diffusion_cfg_dropout,
            )
            self.trajectory_mlp = None
        else:
            self.traj_diffusion = None
            self.trajectory_mlp = TrajectoryMLP(
                input_dim=self.llm_dim,
                num_points=config.trajectory_points,
                coord_dim=config.trajectory_dim,
            )

        # Optional projector for trajectory-query feature distillation (student hidden -> teacher hidden size)
        self.traj_feat_projector: Optional[nn.Linear] = None
        if config.distill_traj_feat_weight > 0:
            if config.distill_teacher_llm_dim is None:
                raise ValueError(
                    "distill_traj_feat_weight > 0 requires distill_teacher_llm_dim (teacher language_model.config.hidden_size)"
                )
            self.traj_feat_projector = nn.Linear(self.llm_dim, config.distill_teacher_llm_dim)

        # The world queries follow the trajectory queries in the causal sequence.
        self.use_world_model = config.use_world_model
        if self.use_world_model:
            if self.vae_world_target:
                self.num_world_queries = self.grid_size ** 2
                target_dim = self.world_vae.config.latent_channels
            else:
                patch_size = self.vision_encoder.config.vision_config.patch_size
                self.num_clip_patches = (config.image_size // patch_size) ** 2
                self.num_world_queries = self.num_clip_patches
                target_dim = self.vision_dim
            self.world_queries = nn.Parameter(torch.randn(1, self.num_world_queries, self.llm_dim) * 0.02)
            self.world_head = nn.Linear(self.llm_dim, target_dim)
            if self.vae_world_target and config.vae_world_residual:
                nn.init.zeros_(self.world_head.weight)
                nn.init.zeros_(self.world_head.bias)
        else:
            self.num_clip_patches = 0
            self.num_world_queries = 0
            self.world_queries = None
            self.world_head = None

        # Loss weights
        self.smoothing_weight = config.smoothing_weight

        # Print model info
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        model_type = config.model_size.upper()
        print(f"✓ CoVLA-Agent initialized ({model_type})")
        print(f"  Vision: {config.vae_checkpoint if self.shared_vae else config.vision_encoder}")
        print(f"  Language: {config.language_model}")
        print(f"  Ego state: {'extended (vEgo, aEgo, steering)' if config.use_extended_ego_state else 'speed only'}")
        print(f"  Nav command: {'enabled (LEFT/RIGHT/STRAIGHT)' if config.use_nav_cmd else 'disabled'}")
        print(f"  Temporal: {self.num_frames} frames (concat)")
        if self.use_diffusion_trajectory:
            print(
                f"  Trajectory: diffusion DDPM (T={config.diffusion_num_timesteps}, "
                f"scale={config.diffusion_traj_scale}, "
                f"CFG drop={config.diffusion_cfg_dropout}, "
                f"CFG eval={config.diffusion_cfg_scale}, "
                f"CFG fan={config.diffusion_cfg_fan_scale})"
            )
        else:
            print("  Trajectory: MLP (paper)")
        if self.use_world_model:
            mode = "residual" if self.vae_world_target and config.vae_world_residual else "absolute"
            print(
                f"  World model: next-frame {config.world_target_type} target, {mode} prediction "
                f"({self.num_world_queries}×{target_dim}), offset={config.world_frame_offset}"
            )
        print(f"  Total params: {total:,}")
        print(f"  Trainable: {trainable:,}")

    def _apply_lora(self):
        """Apply LoRA to language model. Targets attention for standard models, attention + expert gates for MoE."""
        try:
            from peft import get_peft_model, LoraConfig, TaskType

            target_modules = ["q_proj", "v_proj"]

            lora_config = LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_rank * 2,
                target_modules=target_modules,
                lora_dropout=0.1,
                task_type=TaskType.CAUSAL_LM,
            )
            self.language_model = get_peft_model(self.language_model, lora_config)
            print(f"✓ LoRA applied (targets: {target_modules})")
        except ImportError:
            print("⚠ PEFT not installed, training full model")

    def save_trainable(self, path: str = "covla_trainable.pt"):
        """
        Save only trainable components (efficient - ~50MB instead of ~5GB).

        Saves: LoRA adapters, vision_projection, speed_embedding,
               trajectory_queries, trajectory_mlp or traj_diffusion
        """
        trainable_state = {
            'vision_projection': self.vision_projection.state_dict(),
            'speed_embedding': self.speed_embedding.state_dict(),
            'trajectory_queries': self.trajectory_queries.data,
            'config': self.config,
        }
        if self.shared_vae:
            trainable_state['spatial_position'] = self.spatial_position.detach()
        if self.use_diffusion_trajectory:
            trainable_state['traj_diffusion'] = self.traj_diffusion.state_dict()
        else:
            trainable_state['trajectory_mlp'] = self.trajectory_mlp.state_dict()

        if self.traj_feat_projector is not None:
            trainable_state['traj_feat_projector'] = self.traj_feat_projector.state_dict()

        # Save nav_cmd_embedding if used
        if self.use_nav_cmd:
            trainable_state['nav_cmd_embedding'] = self.nav_cmd_embedding.state_dict()

        if self.use_world_model:
            trainable_state['world_queries'] = self.world_queries.data
            trainable_state['world_head'] = self.world_head.state_dict()

        # Save LoRA weights if using PEFT
        if hasattr(self.language_model, 'peft_config'):
            trainable_state['lora'] = {
                k: v for k, v in self.language_model.state_dict().items()
                if 'lora' in k.lower()
            }

        torch.save(trainable_state, path)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"✓ Saved trainable weights to: {path} ({size_mb:.1f} MB)")

    def load_trainable(self, path: str = "covla_trainable.pt"):
        """
        Load only trainable components.

        Usage:
            model = CoVLAAgentPaper(config)  # Creates fresh base models
            model.load_trainable("covla_trainable.pt")  # Loads trained weights
        """
        checkpoint = torch.load(path, map_location=self.config.device)

        saved_backbone = getattr(checkpoint.get('config'), 'visual_backbone', 'clip')
        if saved_backbone != self.config.visual_backbone:
            raise ValueError(f"Checkpoint uses {saved_backbone}, model uses {self.config.visual_backbone}")
        if self.use_world_model and 'world_head' in checkpoint:
            saved = checkpoint.get('config')
            saved_target = getattr(saved, 'world_target_type', None)
            if saved_target is None:
                saved_target = "vae_latent" if saved_backbone == "shared_vae" else "clip_patches"
            if saved_target != self.config.world_target_type:
                raise ValueError(f"Checkpoint world target {saved_target} differs from {self.config.world_target_type}")
            if self.vae_world_target and getattr(saved, 'vae_world_residual', False) != self.config.vae_world_residual:
                raise ValueError("Checkpoint and model use different VAE residual settings")
        if self.shared_vae:
            with torch.no_grad():
                self.spatial_position.copy_(checkpoint['spatial_position'])
        self.vision_projection.load_state_dict(checkpoint['vision_projection'])
        self.speed_embedding.load_state_dict(checkpoint['speed_embedding'])
        self.trajectory_queries.data = checkpoint['trajectory_queries'].to(self.config.device)
        if self.use_diffusion_trajectory:
            if 'traj_diffusion' not in checkpoint:
                raise ValueError(
                    "Checkpoint has no traj_diffusion. Use a checkpoint trained with "
                    "use_diffusion_trajectory=True, or set use_diffusion_trajectory=False for MLP ckpts."
                )
            self.traj_diffusion.load_state_dict(checkpoint['traj_diffusion'])
        else:
            self.trajectory_mlp.load_state_dict(checkpoint['trajectory_mlp'])

        if 'traj_feat_projector' in checkpoint and self.traj_feat_projector is not None:
            self.traj_feat_projector.load_state_dict(checkpoint['traj_feat_projector'])

        # Load nav_cmd_embedding if present
        if 'nav_cmd_embedding' in checkpoint and self.use_nav_cmd:
            self.nav_cmd_embedding.load_state_dict(checkpoint['nav_cmd_embedding'])

        if self.use_world_model:
            if 'world_queries' in checkpoint:
                saved_queries = checkpoint['world_queries']
                if saved_queries.shape == self.world_queries.data.shape:
                    self.world_queries.data = saved_queries.to(self.config.device)
                else:
                    print(
                        "  Skipping world_queries: checkpoint shape "
                        f"{tuple(saved_queries.shape)} != current {tuple(self.world_queries.data.shape)}"
                    )
            if 'world_head' in checkpoint:
                self.world_head.load_state_dict(checkpoint['world_head'])

        # Load LoRA weights (strict=False so quant buffers like .absmax/.quant_map from 4bit are OK if not in current model)
        if 'lora' in checkpoint and hasattr(self.language_model, 'peft_config'):
            lora_state = checkpoint['lora']
            result = self.language_model.load_state_dict(lora_state, strict=False)
            if result.missing_keys:
                print(f"  Missing keys (kept as-is): {len(result.missing_keys)}")
            if result.unexpected_keys:
                print(f"  Unexpected keys (ignored): {len(result.unexpected_keys)}")

        # Move entire model to device
        self.to(self.config.device)

        print(f"✓ Loaded trainable weights from: {path}")

    @property
    def world_vae(self):
        return self.vision_encoder if self.shared_vae else self.target_vae

    @staticmethod
    def _camera_rgb(images):
        # The dataset supplies ImageNet-normalized RGB for both encoders.
        mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (images * std + mean).clamp(0, 1)

    @torch.no_grad()
    def _vae_world_target(self, images):
        pixels = self._camera_rgb(images) * 2 - 1
        # Use raw posterior means throughout; the VAE decoder expects these units.
        return self.world_vae.encode(pixels.to(self.world_vae.dtype)).latent_dist.mean.float()

    @torch.no_grad()
    def decode_world_latent(self, latent):
        rgb = self.world_vae.decode(latent.to(self.world_vae.dtype)).sample
        return (rgb.float() / 2 + 0.5).clamp(0, 1)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode images using vision encoder.
        Returns all patch tokens (not just CLS) for richer visual representation.

        Args:
            images: (batch, C, H, W) single frame per sample
        Returns:
            patch_tokens: (batch, num_patches+1, vision_dim)
        """
        device = images.device

        if self.shared_vae:
            with torch.no_grad():
                encoder = self.vision_encoder.encoder
                features = encoder.conv_in(self._camera_rgb(images) * 2 - 1)
                for block in encoder.down_blocks:
                    features = block(features)
                features = encoder.mid_block(features)
            return features.flatten(2).transpose(1, 2)

        # Convert to PIL for processor
        pil_images = []
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

        for img in images:
            img_denorm = (img * std + mean).clamp(0, 1)
            img_np = (img_denorm.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            pil_images.append(Image.fromarray(img_np))

        inputs = self.vision_processor(images=pil_images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            # Get all patch tokens (LLaVA-style), not just CLS
            vision_outputs = self.vision_encoder.vision_model(pixel_values=inputs['pixel_values'])
            # last_hidden_state: (batch, num_patches+1, hidden_dim)
            # For ViT-L/14 with 224x224: (batch, 257, 1024)
            # For ViT-B/32 with 224x224: (batch, 50, 768)
            patch_tokens = vision_outputs.last_hidden_state

        return patch_tokens  # (batch, num_patches+1, vision_dim)

    def encode_clip_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) → raw CLIP patch tokens without CLS (B, P, vision_dim)."""
        return self.encode_image(images)[:, 1:, :].float()

    def encode_temporal_images(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode multiple frames and concatenate them.

        Args:
            images: (batch, num_frames, C, H, W) multiple frames per sample
        Returns:
            fused_features: (batch, num_frames * num_patches, llm_dim) concatenated features
        """
        batch_size, num_frames, C, H, W = images.shape

        # Flatten batch and frames for efficient encoding
        flat_images = images.view(batch_size * num_frames, C, H, W)

        # Encode all frames at once
        patch_tokens = self.encode_image(flat_images)  # (B*T, num_patches, vision_dim)
        num_patches = patch_tokens.shape[1]

        # Reshape back: (batch, num_frames, num_patches, vision_dim)
        patch_tokens = patch_tokens.view(batch_size, num_frames, num_patches, -1)

        # Project to LLM space
        vision_embeds = self.vision_projection(patch_tokens)  # (B, T, P, llm_dim)

        if self.shared_vae:
            vision_embeds = vision_embeds + self.spatial_position.to(vision_embeds.dtype)

        # Concatenate all frame tokens: (batch, num_frames * num_patches, llm_dim)
        # Order: [frame_t-2, frame_t-1, frame_t] (oldest to newest)
        fused_features = vision_embeds.view(batch_size, num_frames * num_patches, -1)

        return fused_features

    def forward(
        self,
        images: torch.Tensor,
        captions: Optional[List[str]] = None,
        trajectories: Optional[torch.Tensor] = None,
        ego_state: torch.Tensor = None,
        nav_cmd_idx: Optional[torch.Tensor] = None,
        next_images: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for both training and inference.

        Args:
            images: (batch, num_frames, C, H, W) multi-frame input
            captions: Captions for sequence (GT during training, predicted/GT during inference)
            trajectories: Ground truth trajectories (batch, 10, 3) - only for training
            ego_state: (batch, D) where D=1 for speed only, D=3 for extended [vEgo, aEgo, steering]
            nav_cmd_idx: (batch,) navigation command indices (0=LEFT, 1=RIGHT, 2=STRAIGHT)

        Training: captions = GT captions (for both trajectory conditioning and caption loss)
        Inference: captions = predicted (caption_mode="pred") or GT (caption_mode="gt")

        Returns:
            Dictionary with predictions and losses
        """
        device = images.device
        batch_size = images.shape[0]

        # Encode multi-frame input: (batch, num_frames, C, H, W)
        vision_embeds = self.encode_temporal_images(images)  # (batch, num_frames * num_patches, llm_dim)
        num_vision_tokens = vision_embeds.shape[1]

        # Ego state embedding - 1 token
        # ego_state shape: (batch, 1) for speed only, (batch, 3) for extended
        ego_input = ego_state.float()
        speed_embeds = self.speed_embedding(ego_input)  # (batch, llm_dim)
        speed_embeds = speed_embeds.unsqueeze(1)  # (batch, 1, llm_dim)

        # Navigation command embedding - 1 token (optional)
        if self.use_nav_cmd and nav_cmd_idx is not None:
            nav_embeds = self.nav_cmd_embedding(nav_cmd_idx)  # (batch, llm_dim)
            nav_embeds = nav_embeds.unsqueeze(1)  # (batch, 1, llm_dim)
        else:
            nav_embeds = None

        # Prepare text prompt (paper format from Figure 5); CoT always on: R2 then caption
        prompt = "USER: <image> List critical objects (e.g. lead vehicle, traffic lights) and describe the traffic scene. ASSISTANT: "
        prompt_inputs = self.tokenizer(
            [prompt] * batch_size,
            return_tensors="pt",
            padding=True,
        ).to(device)
        prompt_embeds = self.language_model.get_input_embeddings()(prompt_inputs.input_ids).to(device)

        # Trajectory + optional world query tokens at sequence end
        query_embeds = self.trajectory_queries.expand(batch_size, -1, -1)
        if self.use_world_model:
            query_embeds = torch.cat([
                query_embeds,
                self.world_queries.expand(batch_size, -1, -1),
            ], dim=1)
        num_query_tokens = query_embeds.shape[1]

        # Match dtypes and device (8-bit quantization can leave embeddings on CPU)
        vision_embeds = vision_embeds.to(device=device, dtype=prompt_embeds.dtype)
        query_embeds = query_embeds.to(device=device, dtype=prompt_embeds.dtype)
        speed_embeds = speed_embeds.to(device=device, dtype=prompt_embeds.dtype)
        if nav_embeds is not None:
            nav_embeds = nav_embeds.to(device=device, dtype=prompt_embeds.dtype)

        # During inference: generate captions if not provided
        # During training: captions should be GT captions (passed explicitly)
        if captions is None:
            with torch.no_grad():
                # Use all frames for caption generation
                captions = self.generate_caption(images, ego_state, nav_cmd_idx=nav_cmd_idx)

        caption_inputs = self.tokenizer(
            captions,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        caption_embeds = self.language_model.get_input_embeddings()(caption_inputs.input_ids).to(device=device, dtype=prompt_embeds.dtype)

        # Sequence: [vision] + [speed] + [nav_cmd?] + [prompt] + [caption] + [query_embeds]
        if nav_embeds is not None:
            combined_embeds = torch.cat([
                vision_embeds, speed_embeds, nav_embeds, prompt_embeds, caption_embeds, query_embeds
            ], dim=1)
            attention_mask = torch.cat([
                torch.ones(batch_size, num_vision_tokens, device=device),
                torch.ones(batch_size, 1, device=device),  # speed
                torch.ones(batch_size, 1, device=device),  # nav_cmd
                prompt_inputs.attention_mask,
                caption_inputs.attention_mask,
                torch.ones(batch_size, num_query_tokens, device=device),
            ], dim=1)
            prefix_len = num_vision_tokens + 2 + prompt_inputs.input_ids.shape[1]  # +2 for speed + nav
        else:
            combined_embeds = torch.cat([
                vision_embeds, speed_embeds, prompt_embeds, caption_embeds, query_embeds
            ], dim=1)
            attention_mask = torch.cat([
                torch.ones(batch_size, num_vision_tokens, device=device),
                torch.ones(batch_size, 1, device=device),
                prompt_inputs.attention_mask,
                caption_inputs.attention_mask,
                torch.ones(batch_size, num_query_tokens, device=device),
            ], dim=1)
            prefix_len = num_vision_tokens + 1 + prompt_inputs.input_ids.shape[1]

        # Forward through language model
        outputs = self.language_model(
            inputs_embeds=combined_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        # Get hidden states
        hidden_states = outputs.hidden_states[-1]  # (batch, seq_len, llm_dim)

        # Extract query outputs: [traj_queries] then [world_query] when enabled
        query_outputs = hidden_states[:, -num_query_tokens:, :]
        traj_query_outputs = query_outputs[:, :self.num_trajectory_queries, :]

        traj_q = traj_query_outputs.float()
        trajectory_loss = None
        if self.use_diffusion_trajectory:
            cond = traj_q.mean(dim=1)  # (batch, llm_dim)
            result_diffusion = {'diffusion_cond': cond}
            if trajectories is not None:
                trajectory_loss, pred_trajectory, t_b, mse_per, x_t_phys = (
                    self.traj_diffusion.training_loss_and_x0_hat(
                        trajectories,
                        cond,
                        debug_forward=self.config.diffusion_debug_forward and self.training,
                        train_step=self.global_step if self.training else None,
                    )
                )
                if self.config.diffusion_aux_x0_weight > 0:
                    trajectory_loss = trajectory_loss + self.config.diffusion_aux_x0_weight * F.mse_loss(
                        pred_trajectory, trajectories
                    )
                result_diffusion['diffusion_t'] = t_b.detach()
                result_diffusion['diffusion_mse_per'] = mse_per
                result_diffusion['diffusion_x_t'] = x_t_phys
            else:
                pred_trajectory = self.traj_diffusion.sample(cond, cfg_scale=self.config.diffusion_cfg_scale)
        else:
            pred_trajectory = self.trajectory_mlp(traj_q)
            if trajectories is not None:
                trajectory_loss = F.mse_loss(pred_trajectory, trajectories)

        result = {
            'pred_trajectory': pred_trajectory,
            'hidden_states': hidden_states,
            'traj_query_outputs': traj_query_outputs,
        }
        if self.use_diffusion_trajectory:
            result.update(result_diffusion)

        if self.use_world_model:
            world_hidden = query_outputs[:, self.num_trajectory_queries:, :]
            pred_world = self.world_head(world_hidden.float()).float()
            cur_world = None
            if self.vae_world_target:
                pred_world = pred_world.transpose(1, 2).reshape(batch_size, -1, self.grid_size, self.grid_size)
                if self.config.vae_world_residual:
                    cur_world = self._vae_world_target(images[:, -1])
                    pred_world = cur_world + pred_world
                result['pred_world_latent'] = pred_world

        # Calculate losses if training (trajectories provided)
        if trajectories is not None:
            # Task 2: Trajectory — MSE (MLP) or noise prediction (diffusion)
            result['trajectory_loss'] = trajectory_loss

            smoothing_loss = trajectory_smoothing_loss(pred_trajectory)
            caption_loss, r2_loss = caption_losses(
                outputs.logits, prefix_len, caption_inputs.input_ids, self.tokenizer,
                debug=not hasattr(self, '_r2_verified'),
            )
            self._r2_verified = True
            result.update(smoothing_loss=smoothing_loss, caption_loss=caption_loss, r2_loss=r2_loss)
            loss = (self.config.caption_weight * caption_loss
                    + self.config.trajectory_weight * trajectory_loss
                    + self.smoothing_weight * smoothing_loss
                    + self.config.caption_r2_weight * r2_loss)

            if self.use_world_model:
                if next_images is None:
                    raise ValueError("World-model training requires next_images")
                encode_target = self._vae_world_target if self.vae_world_target else self.encode_clip_patch_features
                gt_world = encode_target(next_images)
                if cur_world is None:
                    cur_world = encode_target(images[:, -1])
                if pred_world.shape != gt_world.shape:
                    raise ValueError(f"World prediction {pred_world.shape} != target {gt_world.shape}")
                world_loss = F.smooth_l1_loss(pred_world, gt_world)
                world_baseline = F.smooth_l1_loss(cur_world, gt_world)
                result['world_loss'] = world_loss
                result['world_baseline'] = world_baseline.detach()
                loss = loss + self.config.world_loss_weight * world_loss

            result['loss'] = loss

        if self.training and trajectories is not None:
            self.global_step += 1

        return result

    @torch.no_grad()
    def generate_caption(
        self,
        images: torch.Tensor,
        ego_state: torch.Tensor,
        nav_cmd_idx: torch.Tensor,
        max_length: int = 100,
    ) -> List[str]:
        """
        Generate driving scene captions conditioned on vision + ego state + nav command.

        Args:
            images: (B, num_frames, C, H, W) batch of multi-frame images
            ego_state: (B, D) where D=1 for speed only, D=3 for extended [vEgo, aEgo, steering]
            nav_cmd_idx: (B,) navigation command indices (0=LEFT, 1=RIGHT, 2=STRAIGHT)
        """
        self.eval()
        device = images.device
        batch_size = images.shape[0]
        dtype = next(self.language_model.parameters()).dtype

        # 1. Encode all frames and project to LLM space
        vision_embeds = self.encode_temporal_images(images).to(device=device, dtype=dtype)

        # 2. Add ego state embedding
        speed_embeds = self.speed_embedding(ego_state.float().to(device))
        speed_embeds = speed_embeds.to(device=device, dtype=dtype).unsqueeze(1)

        prefix = [vision_embeds, speed_embeds]
        if self.use_nav_cmd and nav_cmd_idx is not None:
            nav_embeds = self.nav_cmd_embedding(nav_cmd_idx.to(device))
            prefix.append(nav_embeds.to(device=device, dtype=dtype).unsqueeze(1))

        # 4. Use SAME prompt as training (must match forward()); CoT always on
        prompt = "USER: <image> List critical objects (e.g. lead vehicle, traffic lights) and describe the traffic scene. ASSISTANT: "
        prompt_inputs = self.tokenizer(
            [prompt] * batch_size,
            return_tensors="pt",
            padding=True,
        ).to(device)
        prompt_embeds = self.language_model.get_input_embeddings()(prompt_inputs.input_ids).to(device=device, dtype=dtype)

        # 5. Combine: [Vision] + [Speed] + [Nav] + [Prompt] (matches training forward())
        combined_embeds = torch.cat(prefix + [prompt_embeds], dim=1)
        attention_mask = torch.ones(batch_size, combined_embeds.shape[1], device=device)

        # 5. Generate using HuggingFace generate() with inputs_embeds
        prefix_length = combined_embeds.shape[1]

        # Pass dummy input_ids on device so generate() keeps all internal tensors on CUDA
        # (8-bit quantized models can misplace tensors without this)
        dummy_input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        outputs = self.language_model.generate(
            input_ids=dummy_input_ids,
            inputs_embeds=combined_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_length,
            do_sample=False,  # Greedy for consistency
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # DEBUG: Uncomment to debug token generation
        # print(f"DEBUG: prefix_length={prefix_length}, outputs.shape={outputs.shape}")
        # print(f"DEBUG: first 10 tokens: {outputs[0, :10].tolist()}")

        # 6. Decode tokens
        captions = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        # Clean up
        captions = [cap.strip() for cap in captions]

        return captions

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        ego_state: torch.Tensor,
        nav_cmd_idx,
        caption: str = None,
        caption_mode: str = "pred",
    ) -> Dict:
        """
        Make prediction for single sample with multi-frame input.

        Paper Table 4 shows two inference modes with different ADE results:
        - "Pred. caption" (caption_mode="pred"): ADE 0.955 - generate caption, then predict trajectory
        - "GT caption" (caption_mode="gt"): ADE 0.814 - use GT caption for trajectory (oracle)

        Args:
            images: (num_frames, C, H, W) or (1, num_frames, C, H, W) multi-frame input
            ego_state: (D,) ego state - D=1 for speed only, D=3 for extended [vEgo, aEgo, steering]
            nav_cmd_idx: Navigation command index (0=LEFT, 1=RIGHT, 2=STRAIGHT)
            caption: Ground truth caption (required if caption_mode="gt")
            caption_mode: How to use captions for trajectory prediction
                - "pred": Generate caption first, use it for trajectory (default)
                - "gt": Use provided GT caption for trajectory (oracle mode, better ADE)

        Returns:
            - trajectory: (10, 3) predicted waypoints
            - caption: The caption used for prediction
        """
        self.eval()

        # Handle input shape: (num_frames, C, H, W) -> (1, num_frames, C, H, W)
        if images.dim() == 4:
            images = images.unsqueeze(0)

        device = next(self.parameters()).device
        images = images.to(device)

        # Ensure ego_state is batched tensor
        if not isinstance(ego_state, torch.Tensor):
            ego_state = torch.tensor(ego_state, device=device)
        if ego_state.dim() == 1:
            ego_state = ego_state.unsqueeze(0)  # (D,) -> (1, D)
        ego_state = ego_state.to(device)

        # Ensure nav_cmd_idx is batched tensor
        if not isinstance(nav_cmd_idx, torch.Tensor):
            nav_cmd_idx = torch.tensor([nav_cmd_idx], dtype=torch.long, device=device)
        elif nav_cmd_idx.dim() == 0:
            nav_cmd_idx = nav_cmd_idx.unsqueeze(0)
        nav_cmd_idx = nav_cmd_idx.to(device)

        # Prepare caption based on mode
        if caption_mode == "gt":
            if caption is None:
                raise ValueError("caption_mode='gt' requires caption to be provided")
            caption_for_trajectory = caption
        else:
            # Pred caption mode: generate caption conditioned on all frames + ego_state + nav_cmd
            generated_captions = self.generate_caption(images, ego_state, nav_cmd_idx)
            caption_for_trajectory = generated_captions[0]

        # Get trajectory using the caption (either GT or predicted)
        output = self.forward(images, captions=[caption_for_trajectory], ego_state=ego_state, nav_cmd_idx=nav_cmd_idx)
        trajectory = output['pred_trajectory'][0].cpu().numpy()

        out = {
            'trajectory': trajectory,
            'caption': caption_for_trajectory,
        }
        if 'pred_world_latent' in output:
            out['pred_world_latent'] = output['pred_world_latent']
        if self.use_diffusion_trajectory and output.get('diffusion_cond') is not None:
            out['diffusion_cond'] = output['diffusion_cond']
        return out


def load_model(path: str = "covla_trainable.pt", device: str = "cuda") -> CoVLAAgentPaper:
    """
    Load a trained model (efficient - loads only trainable weights).

    Usage:
        model = load_model("covla_trainable.pt")
        result = model.predict(image, ego_state, nav_cmd_idx, caption_mode="pred")

    Continue training (use load_trainable so your config.learning_rate is used):
        config.learning_rate = 6.7e-6
        model = CoVLAAgentPaper(config); model.load_trainable("covla_best.pt")
        trainer = CoVLATrainerPaper(model, config); trainer.train(..., num_epochs=2)
    """
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get('config', CoVLAConfig(device=device))
    config.device = device

    model = CoVLAAgentPaper(config)
    model.load_trainable(path)
    model.eval()

    return model
