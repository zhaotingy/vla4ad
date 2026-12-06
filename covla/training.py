import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import CoVLAConfig
from .data import parse_r2_from_caption
from .evaluation import compute_ade, compute_fde
from .model import CoVLAAgentPaper
from .visualization import save_loss_plot, visualize_training_sample, visualize_vae_prediction


class CoVLATrainerPaper:
    """
    Trainer following paper's experiment setup.

    - Combined loss: 0.5 * caption_loss + 0.5 * trajectory_loss
    - Optional trajectory distillation: distill_traj_weight * MSE(student pred, frozen teacher pred);
      distill_traj_feat_weight * MSE(projector(student traj-query hiddens), teacher traj-query hiddens)
    - Metrics: ADE, FDE
    """

    def __init__(
        self,
        model: CoVLAAgentPaper,
        config: CoVLAConfig,
        teacher: Optional[CoVLAAgentPaper] = None,
    ):
        self.model = model.to(config.device)
        self.config = config
        self.device = config.device
        self.teacher = teacher
        if self.teacher is not None:
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad = False

        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        lr, m = config.learning_rate, config.diffusion_lr_multiplier
        if config.use_diffusion_trajectory and m != 1.0:
            diff_p, rest_p = [], []
            for n, p in trainable:
                b = n[7:] if n.startswith("module.") else n
                (diff_p if b.startswith("traj_diffusion") else rest_p).append(p)
            self.optimizer = (
                torch.optim.AdamW(
                    [{"params": diff_p, "lr": lr * m}, {"params": rest_p, "lr": lr}]
                )
                if diff_p
                else torch.optim.AdamW([p for _, p in trainable], lr=lr)
            )
        else:
            self.optimizer = torch.optim.AdamW([p for _, p in trainable], lr=lr)
        print(
            "  Optimizer LR(s):",
            [f"{g['lr']:.2e}" for g in self.optimizer.param_groups],
            "— [traj_diffusion, rest]" if len(self.optimizer.param_groups) > 1 else "",
        )
        print(
            f"  Train viz interval: {config.train_viz_interval}"
            + (" (disabled)" if config.train_viz_interval <= 0 else " steps")
        )
        self.scheduler = None  # Will be set in train()

        # Mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if config.device == "cuda" else None

        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_ade': [],
            'val_fde': [],
        }

    def _teacher_distill_forward(
        self,
        images: torch.Tensor,
        captions: List[str],
        ego_state: torch.Tensor,
        nav_cmd_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One frozen teacher forward (GT captions): (pred_trajectory, traj_query_outputs) on images.device."""
        t_dev = next(self.teacher.parameters()).device
        with torch.no_grad():
            te = self.teacher(
                images.to(t_dev),
                captions=captions,
                trajectories=None,
                ego_state=ego_state.to(t_dev),
                nav_cmd_idx=nav_cmd_idx.to(t_dev),
            )
        dev = images.device
        return te['pred_trajectory'].to(dev), te['traj_query_outputs'].to(dev)

    def _teacher_pred_trajectory(
        self,
        images: torch.Tensor,
        captions: List[str],
        ego_state: torch.Tensor,
        nav_cmd_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Frozen teacher trajectory prediction (viz / eval). Same forward as distillation."""
        return self._teacher_distill_forward(images, captions, ego_state, nav_cmd_idx)[0]

    def _compute_distill_losses(
        self,
        images: torch.Tensor,
        captions: List[str],
        ego_state: torch.Tensor,
        nav_cmd_idx: torch.Tensor,
        output: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-term MSE vs teacher; one teacher forward if any distill weight > 0."""
        device = images.device
        zero = torch.tensor(0.0, device=device)
        w_traj = self.config.distill_traj_weight
        w_feat = self.config.distill_traj_feat_weight
        if w_traj <= 0 and w_feat <= 0:
            return zero, zero
        t_pred, t_feat = self._teacher_distill_forward(images, captions, ego_state, nav_cmd_idx)
        distill_traj = (
            F.mse_loss(output['pred_trajectory'], t_pred.to(dtype=output['pred_trajectory'].dtype))
            if w_traj > 0
            else zero
        )
        distill_traj_feat = (
            F.mse_loss(
                self.model.traj_feat_projector(output['traj_query_outputs']).float(),
                t_feat.float(),
            )
            if w_feat > 0
            else zero
        )
        return distill_traj, distill_traj_feat

    def _distill_header_suffix(self) -> str:
        """Extra table columns when trajectory / feature distillation is enabled."""
        s = ""
        if self.config.distill_traj_weight > 0:
            s += f"{'dTraj':<10}"
        if self.config.distill_traj_feat_weight > 0:
            s += f"{'dFeat':<10}"
        return s

    def _distill_metrics_suffix(self, train_metrics: Dict[str, float]) -> str:
        s = ""
        if self.config.distill_traj_weight > 0:
            s += f"{train_metrics['distill_traj_loss']:<10.4f}"
        if self.config.distill_traj_feat_weight > 0:
            s += f"{train_metrics['distill_traj_feat_loss']:<10.4f}"
        return s

    def _batch_next_images(self, batch: Dict) -> Optional[torch.Tensor]:
        if not self.config.use_world_model:
            return None
        return batch['next_image'].to(self.device)

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.

        Training uses GT captions for both:
        1. Caption loss (cross-entropy, train caption generation)
        2. Trajectory conditioning (MSE loss, train trajectory prediction)

        Single forward pass with GT captions - simple and stable.
        """
        self.model.train()

        total_loss = 0
        total_traj_loss = 0
        total_caption_loss = 0
        total_r2_loss = 0
        total_smooth_loss = 0
        total_distill_traj = 0
        total_distill_traj_feat = 0
        total_world_loss = 0
        total_world_baseline = 0
        n_batches = 0
        global_step = getattr(self, '_global_step', -1)
        accum_steps = self.config.gradient_accumulation_steps
        num_bins = self.config.diffusion_loss_bins
        diff_bin_sum = [0.0] * num_bins
        diff_bin_cnt = [0] * num_bins

        for batch_idx, batch in enumerate(dataloader):
            images = batch['images'].to(self.device)  # (B, num_frames, C, H, W)
            trajectories = batch['trajectory'].to(self.device)
            captions = batch['caption']  # GT captions for both conditioning and loss
            ego_state = batch['ego_state'].to(self.device)
            nav_cmd_idx = batch['nav_cmd_idx'].to(self.device)
            next_images = self._batch_next_images(batch)

            if self.scaler:
                with torch.cuda.amp.autocast():
                    output = self.model(
                        images,
                        captions=captions,
                        trajectories=trajectories,
                        ego_state=ego_state,
                        nav_cmd_idx=nav_cmd_idx,
                        next_images=next_images,
                    )
                    distill_traj, distill_traj_feat = self._compute_distill_losses(
                        images, captions, ego_state, nav_cmd_idx, output
                    )
                    loss = (
                        output["loss"]
                        + self.config.distill_traj_weight * distill_traj
                        + self.config.distill_traj_feat_weight * distill_traj_feat
                    ) / accum_steps

                self.scaler.scale(loss).backward()

                # Step optimizer every accum_steps
                if (batch_idx + 1) % accum_steps == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                output = self.model(
                    images,
                    captions=captions,
                    trajectories=trajectories,
                    ego_state=ego_state,
                    nav_cmd_idx=nav_cmd_idx,
                    next_images=next_images,
                )
                distill_traj, distill_traj_feat = self._compute_distill_losses(
                    images, captions, ego_state, nav_cmd_idx, output
                )
                loss = (
                    output["loss"]
                    + self.config.distill_traj_weight * distill_traj
                    + self.config.distill_traj_feat_weight * distill_traj_feat
                ) / accum_steps
                loss.backward()

                if (batch_idx + 1) % accum_steps == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            total_loss += loss.item() * accum_steps  # Unscale for logging
            total_traj_loss += output.get('trajectory_loss', torch.tensor(0)).item()
            total_caption_loss += output.get('caption_loss', torch.tensor(0)).item()
            total_r2_loss += output['r2_loss'].item()
            total_smooth_loss += output.get('smoothing_loss', torch.tensor(0)).item()
            total_distill_traj += distill_traj.item()
            total_distill_traj_feat += distill_traj_feat.item()
            if self.config.use_world_model:
                total_world_loss += output['world_loss'].item()
                total_world_baseline += output['world_baseline'].item()
            n_batches += 1
            global_step += 1

            if output.get('diffusion_t') is not None:
                t_b = output['diffusion_t']
                mse_b = output['diffusion_mse_per']
                Tn = self.model.traj_diffusion.num_timesteps
                bin_idx = (t_b.float() * num_bins / Tn).long().clamp(0, num_bins - 1)
                for bi in range(num_bins):
                    m = bin_idx == bi
                    if m.any():
                        diff_bin_sum[bi] += mse_b[m].sum().item()
                        diff_bin_cnt[bi] += int(m.sum().item())

            viz_interval = self.config.train_viz_interval
            if viz_interval > 0 and global_step % viz_interval == 0:
                self._visualize_training_sample(batch, output, global_step)

        self._global_step = global_step

        diffusion_bin_mse = [
            diff_bin_sum[i] / diff_bin_cnt[i] if diff_bin_cnt[i] else float('nan')
            for i in range(num_bins)
        ]

        metrics = {
            'loss': total_loss / n_batches,
            'trajectory_loss': total_traj_loss / n_batches,
            'caption_loss': total_caption_loss / n_batches,
            'r2_loss': total_r2_loss / n_batches,
            'smoothing_loss': total_smooth_loss / n_batches,
            'distill_traj_loss': total_distill_traj / n_batches,
            'distill_traj_feat_loss': total_distill_traj_feat / n_batches,
            'diffusion_bin_mse': diffusion_bin_mse,
        }
        if self.config.use_world_model:
            metrics['world_loss'] = total_world_loss / n_batches
            metrics['world_baseline'] = total_world_baseline / n_batches
        return metrics

    def _visualize_training_sample(self, batch, output, step):
        visualize_training_sample(self, batch, output, step)

    @torch.no_grad()
    def evaluate(self, dataloader, compute_r2: bool = True) -> Dict[str, float]:
        """Evaluate on validation/test set. Accepts Dataset or DataLoader.
        When compute_r2 is False, skips caption generation (faster); R2 fields are NaN."""
        if isinstance(dataloader, Dataset):
            print(f"Evaluating {len(dataloader)} samples (batch_size={self.config.eval_batch_size})...")
            dataloader = DataLoader(dataloader, batch_size=self.config.eval_batch_size, shuffle=False)
        self.model.eval()

        total_loss = 0
        total_caption_loss = 0
        total_trajectory_loss = 0
        all_pred = []
        all_gt = []
        n_batches = 0
        # R2 (lead vehicle) metrics: precision & recall for "lead" class
        n_gt_lead = 0
        n_gt_none = 0
        n_pred_lead = 0
        n_correct_lead = 0
        n_correct_none = 0
        r2_dist_errors = []

        for batch in dataloader:
            images = batch['images'].to(self.device)  # (B, num_frames, C, H, W)
            trajectories = batch['trajectory'].to(self.device)
            captions = batch['caption']
            ego_state = batch['ego_state'].to(self.device)
            nav_cmd_idx = batch['nav_cmd_idx'].to(self.device)
            next_images = self._batch_next_images(batch)

            output = self.model(images, captions=captions, trajectories=trajectories,
                              ego_state=ego_state, nav_cmd_idx=nav_cmd_idx,
                              next_images=next_images)

            total_loss += output['loss'].item()
            total_caption_loss += output['caption_loss'].item()
            total_trajectory_loss += output['trajectory_loss'].item()
            all_pred.append(output['pred_trajectory'].cpu())
            all_gt.append(trajectories.cpu())
            n_batches += 1

            # R2: generate captions and parse lead vehicle (GT vs pred) — optional (expensive)
            if compute_r2:
                pred_captions = self.model.generate_caption(images, ego_state, nav_cmd_idx)
                for gt_cap, pred_cap in zip(captions, pred_captions):
                    has_lead_gt, x_gt, y_gt = parse_r2_from_caption(gt_cap)
                    has_lead_pred, x_pred, y_pred = parse_r2_from_caption(pred_cap)
                    if has_lead_pred:
                        n_pred_lead += 1
                    if has_lead_gt:
                        n_gt_lead += 1
                        if has_lead_pred:
                            n_correct_lead += 1
                            if x_gt is not None and y_gt is not None and x_pred is not None and y_pred is not None:
                                dist = np.sqrt((x_pred - x_gt) ** 2 + (y_pred - y_gt) ** 2)
                                r2_dist_errors.append(float(dist))
                    else:
                        n_gt_none += 1
                        if not has_lead_pred:
                            n_correct_none += 1

        # Trajectory metrics
        all_pred = torch.cat(all_pred, dim=0)
        all_gt = torch.cat(all_gt, dim=0)
        ade = compute_ade(all_pred, all_gt)
        fde = compute_fde(all_pred, all_gt)

        # R2 metrics: precision = when we predicted lead, % correct; recall = when GT lead, % we predicted lead
        if not compute_r2:
            nan = float('nan')
            r2_acc = r2_recall = r2_precision = r2_ratio_lead = nan
            r2_dist_mean = nan
            n_gt_lead = n_correct_lead = 0
        else:
            total_r2 = n_gt_lead + n_gt_none
            n_correct_presence = n_correct_lead + n_correct_none
            r2_acc = (n_correct_presence / total_r2) if total_r2 else 0.0
            r2_recall = (n_correct_lead / n_gt_lead) if n_gt_lead else 0.0   # TP / (TP+FN)
            r2_precision = (n_correct_lead / n_pred_lead) if n_pred_lead else 0.0  # TP / (TP+FP)
            r2_ratio_lead = (n_gt_lead / total_r2) if total_r2 else 0.0      # fraction of val samples with lead
            r2_dist_mean = float(np.mean(r2_dist_errors)) if r2_dist_errors else float('nan')

        return {
            'loss': total_loss / n_batches,
            'caption_loss': total_caption_loss / n_batches,
            'trajectory_loss': total_trajectory_loss / n_batches,
            'ade': ade,
            'fde': fde,
            'r2_acc': r2_acc,
            'r2_recall': r2_recall,
            'r2_precision': r2_precision,
            'r2_ratio_lead': r2_ratio_lead,
            'r2_dist_mean': r2_dist_mean,
            'r2_n_lead': n_gt_lead,
            'r2_n_correct_lead': n_correct_lead,
        }

    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset = None,
        num_epochs: int = None,
    ):
        """Full training loop."""
        w_traj, w_feat = self.config.distill_traj_weight, self.config.distill_traj_feat_weight
        if w_traj > 0 or w_feat > 0:
            errs = []
            if self.teacher is None:
                errs.append("Pass teacher=CoVLAAgentPaper(...) to CoVLATrainerPaper.")
            if w_feat > 0 and self.config.distill_teacher_llm_dim is None:
                errs.append("distill_traj_feat_weight > 0 requires distill_teacher_llm_dim (teacher LM hidden size).")
            if w_feat > 0 and getattr(self.model, "traj_feat_projector", None) is None:
                errs.append("Feature distillation requires student built with distill_traj_feat_weight > 0 and distill_teacher_llm_dim set.")
            if errs:
                raise ValueError("Distillation setup: " + " ".join(errs))

        num_epochs = num_epochs or self.config.num_epochs

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=2,
        )

        val_loader = None
        if val_dataset:
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.eval_batch_size,
                shuffle=False,
            )

        # Two LR groups: shared eta_min would equalize floors; use 0 to keep diffusion/base ratio.
        m = self.config.diffusion_lr_multiplier
        eta_min = 0.0 if (self.config.use_diffusion_trajectory and m != 1.0) else self.config.learning_rate / 3
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epochs, eta_min=eta_min
        )

        dist_parts = []
        if self.config.distill_traj_weight > 0:
            dist_parts.append(f"traj pred w={self.config.distill_traj_weight}")
        if self.config.distill_traj_feat_weight > 0:
            dist_parts.append(
                f"traj-query hiddens w={self.config.distill_traj_feat_weight} "
                f"(teacher_dim={self.config.distill_teacher_llm_dim})"
            )
        dist_line = "Distillation: " + ", ".join(dist_parts) if dist_parts else None

        # Store training info for reprinting after clear_output
        self._training_info = [
            "",
            "=" * 70,
            "Training CoVLA-Agent (Paper Implementation)",
            "=" * 70,
            f"Train samples: {len(train_dataset)}",
            f"Val samples: {len(val_dataset)}" if val_dataset else None,
            f"Epochs: {num_epochs}",
            f"Batch size: {self.config.batch_size}",
            f"Learning rate: {self.config.learning_rate} → {self.config.learning_rate/3:.1e} (cosine)"
            + (
                f", traj_diffusion lr={self.config.learning_rate * self.config.diffusion_lr_multiplier:.1e}"
                if self.config.use_diffusion_trajectory and self.config.diffusion_lr_multiplier != 1.0
                else ""
            ),
            f"Loss weights: caption={self.config.caption_weight}, trajectory={self.config.trajectory_weight}",
            dist_line,
            "=" * 70,
            "",
        ]
        self._training_info = [line for line in self._training_info if line is not None]

        for line in self._training_info:
            print(line)

        base = f"{'Epoch':<6}{'Loss':<10}{'Traj':<10}{'Cap':<10}{'R2':<10}{'Smooth':<10}"
        if self.config.use_world_model:
            base += f"{'Wld':<10}{'Wbase':<10}"
        header = base + self._distill_header_suffix() + f"{'Val':<10}{'ADE':<8}{'FDE':<8}"
        self._header = header
        print(header)
        print("-" * len(header))

        os.makedirs(self.config.output_dir, exist_ok=True)
        best_ade = float('inf')
        self._epoch_summaries = []  # Store for reprinting after clear_output

        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history.setdefault('train_caption_loss', []).append(train_metrics['caption_loss'])
            self.history.setdefault('train_trajectory_loss', []).append(train_metrics['trajectory_loss'])
            if self.config.use_world_model:
                self.history.setdefault('train_world_loss', []).append(train_metrics['world_loss'])
                self.history.setdefault('train_world_baseline', []).append(train_metrics['world_baseline'])

            # Validate (R2 via generate_caption from eval_r2_from_epoch onward, and always on last epoch)
            if val_loader:
                epoch_1based = epoch + 1
                compute_r2 = (
                    epoch_1based >= self.config.eval_r2_from_epoch
                    or epoch == num_epochs - 1
                )
                val_metrics = self.evaluate(val_loader, compute_r2=compute_r2)
                if self.model.vae_world_target and self.model.use_world_model:
                    visualize_vae_prediction(
                        self.model, val_dataset[0],
                        os.path.join(self.config.output_dir, f"world_epoch_{epoch_1based:02d}.png"),
                        title=f"Epoch {epoch_1based}",
                    )
                self.history['val_loss'].append(val_metrics['loss'])
                self.history.setdefault('val_caption_loss', []).append(val_metrics['caption_loss'])
                self.history.setdefault('val_trajectory_loss', []).append(val_metrics['trajectory_loss'])
                self.history['val_ade'].append(val_metrics['ade'])
                self.history['val_fde'].append(val_metrics['fde'])
                self.history.setdefault('r2_acc', []).append(val_metrics['r2_acc'])
                self.history.setdefault('r2_recall', []).append(val_metrics['r2_recall'])
                self.history.setdefault('r2_precision', []).append(val_metrics['r2_precision'])
                self.history.setdefault('r2_dist_mean', []).append(val_metrics['r2_dist_mean'])

                summary = (f"{epoch+1:<6}{train_metrics['loss']:<10.4f}"
                          f"{train_metrics['trajectory_loss']:<10.4f}"
                          f"{train_metrics['caption_loss']:<10.4f}"
                          f"{train_metrics['r2_loss']:<10.4f}"
                          f"{train_metrics['smoothing_loss']:<10.4f}")
                if self.config.use_world_model:
                    summary += (f"{train_metrics.get('world_loss', 0):<10.4f}"
                               f"{train_metrics.get('world_baseline', 0):<10.4f}")
                summary += (f"{self._distill_metrics_suffix(train_metrics)}"
                          f"{val_metrics['loss']:<10.4f}"
                          f"{val_metrics['ade']:<8.3f}{val_metrics['fde']:<8.3f}")
                print(summary)
                self._epoch_summaries.append(summary)
                # R2 (lead vehicle): precision & recall for "lead" class, dist_err when both have coords
                if compute_r2:
                    r2_dist = val_metrics['r2_dist_mean']
                    r2_dist_s = f"{r2_dist:.2f}" if not np.isnan(r2_dist) else "n/a"
                    print(f"      R2: acc={val_metrics['r2_acc']:.3f} prec={val_metrics['r2_precision']:.3f} rec={val_metrics['r2_recall']:.3f} "
                          f"lead_ratio={val_metrics['r2_ratio_lead']:.2f} dist_err(m)={r2_dist_s} "
                          f"({val_metrics['r2_n_correct_lead']}/{val_metrics['r2_n_lead']} lead detected)")
                else:
                    print(f"      R2: (skipped — runs from epoch {self.config.eval_r2_from_epoch}+ and on final epoch)")
                if self.config.use_diffusion_trajectory:
                    if hasattr(self.model.traj_diffusion, 'last_debug_info'):
                        print(f"      {self.model.traj_diffusion.last_debug_info}")

                # Save best model
                if val_metrics['ade'] < best_ade:
                    best_ade = val_metrics['ade']
                    self.model.save_trainable(os.path.join(self.config.output_dir, "covla_best.pt"))
            else:
                summary = (f"{epoch+1:<6}{train_metrics['loss']:<10.4f}"
                          f"{train_metrics['trajectory_loss']:<10.4f}"
                          f"{train_metrics['caption_loss']:<10.4f}"
                          f"{train_metrics['r2_loss']:<10.4f}"
                          f"{train_metrics['smoothing_loss']:<10.4f}")
                if self.config.use_world_model:
                    summary += (f"{train_metrics.get('world_loss', 0):<10.4f}"
                               f"{train_metrics.get('world_baseline', 0):<10.4f}")
                summary += self._distill_metrics_suffix(train_metrics)
                print(summary)
                self._epoch_summaries.append(summary)
                if self.config.use_diffusion_trajectory:
                    bm = train_metrics.get('diffusion_bin_mse', [])
                    if bm:
                        parts = [f"{x:.4f}" if x == x else "nan" for x in bm]
                        print(f"      diff ε-MSE by t-bin (low t → high t): [{', '.join(parts)}]")

            # Save checkpoint each epoch
            self.model.save_trainable(os.path.join(self.config.output_dir, f"covla_epoch_{epoch+1}.pt"))

            # Step LR scheduler
            self.scheduler.step()

        print("\n✓ Training complete!")

        if val_loader:
            final_ade = self.history['val_ade'][-1]
            final_fde = self.history['val_fde'][-1]
            inputs = "GT captions and noised GT waypoints" if self.config.use_diffusion_trajectory else "GT captions"
            print(f"\nFinal validation metrics ({inputs})")
            print(f"  ADE: {final_ade:.3f} m")
            print(f"  FDE: {final_fde:.3f} m")
            print(f"  Best ADE: {best_ade:.3f} (saved as covla_best.pt)")

        save_loss_plot(self.history, os.path.join(self.config.output_dir, "final_loss.png"))
        return self.history
