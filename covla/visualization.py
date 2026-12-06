import os
import textwrap
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import EGO_STATE_SCALES, NAV_CMD_TO_IDX, denormalize_ego_state
from .evaluation import compute_ade, compute_fde


@torch.no_grad()
def _plot_vae_frames(axes, model, current, future, pred_world, caption_source):
    gt_latent = model._vae_world_target(future)
    recon, pred = model.decode_world_latent(torch.cat([gt_latent, pred_world]))
    gt = model._camera_rgb(future)[0]
    offset = model.config.world_frame_offset * 0.5
    panels = (
        (model._camera_rgb(current)[0], "Current frame (t)"),
        (gt, f"GT next frame (+{offset:g} s)"),
        (recon, "Frozen VAE reconstruction of next frame"),
        (pred, f"Predicted next frame ({caption_source})"),
    )
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image.permute(1, 2, 0).cpu().numpy())
        ax.set_title(title)
        ax.axis("off")


def _add_caption_footer(fig, reference, generated, row_spacing=None):
    """Reserve two text columns below the plots and keep the full captions legible."""
    width, plot_height = fig.get_size_inches()
    font_size = 11
    # DejaVu Sans Mono character width is about 0.60 em.
    columns = max(1, int(width * 0.46 * 72 / (0.61 * font_size)))
    captions = []
    for caption in (reference, generated):
        lines = [textwrap.fill(line.strip(), width=columns) for line in caption.splitlines() if line.strip()]
        captions.append("\n".join(lines) or "(empty)")
    max_lines = max(len(caption.splitlines()) for caption in captions)
    footer = 0.52 + max_lines * 1.5 * font_size / 72
    height = plot_height + footer
    fig.set_size_inches(width, height)
    # Reserve a little headroom above panel titles, even on short, wide frame strips.
    if row_spacing is None:
        fig.tight_layout(rect=(0, footer / height, 1, 1 - 0.24 / height))
    else:
        # Nested grids share the figure margins. Allocate the text area explicitly.
        fig.subplots_adjust(left=0.045, right=0.985, bottom=(footer + 0.18) / height,
                            top=1 - 0.70 / height, hspace=row_spacing)
    for x, label, caption in zip((0.02, 0.52), ("Ground-truth caption", "Generated caption"), captions):
        fig.text(x, (footer - 0.04) / height, label, va="top", fontsize=12, fontweight="bold")
        fig.text(x, (footer - 0.32) / height, caption, va="top", fontsize=font_size,
                 fontfamily="DejaVu Sans Mono", linespacing=1.15, parse_math=False)


@torch.no_grad()
def visualize_vae_prediction(model, sample, save_path=None, title=None, trajectory_seed=42):
    """Predict from camera history; use the held-out frame only for the two reference panels."""
    import matplotlib.pyplot as plt

    # Use the same trajectory noise across epochs without disturbing the training RNG.
    with torch.random.fork_rng():
        torch.manual_seed(trajectory_seed)
        prediction = model.predict(sample['images'], sample['ego_state'], sample['nav_cmd_idx'])
    future = sample['next_image'].unsqueeze(0).to(prediction['pred_world_latent'].device)
    has_paths = 'trajectory' in sample and 'trajectory' in prediction
    if has_paths:
        fig = plt.figure(figsize=(16, 8))
        paths, frames = fig.add_gridspec(2, 1)
        _plot_epoch_trajectory(fig, paths, sample, prediction['trajectory'])
        axes = frames.subgridspec(1, 4).subplots()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    _plot_vae_frames(axes, model, sample['images'][-1:], future, prediction['pred_world_latent'], "generated caption")
    if title:
        fig.suptitle(title, fontweight="bold")
    _add_caption_footer(fig, sample['caption'], prediction['caption'], row_spacing=0.44 if has_paths else None)
    if save_path is not None:
        fig.savefig(save_path)
    plt.show()
    plt.close(fig)


def _plot_epoch_trajectory(fig, row, sample, predicted):
    gt = _to_numpy(sample['trajectory'])
    curves = [(gt, "Ground truth", "tab:green", "-"),
              (predicted, "Model", "tab:red", "-")]
    if sample.get('trajectory_physics') is not None:
        curves.append((_to_numpy(sample['trajectory_physics']), "Physics", "tab:blue", "--"))

    if sample.get('image_paths') and all(sample.get(k) is not None for k in ('extrinsic_matrix', 'intrinsic_matrix')):
        camera, bev = row.subgridspec(1, 2).subplots()
        frame = _load_frame(sample)
        camera.imshow(frame)
        for points, label, color, style in curves:
            plot_trajectory_on_image(frame, points, _to_numpy(sample['extrinsic_matrix']),
                                     _to_numpy(sample['intrinsic_matrix']), color=color, label=label,
                                     ax=camera, imshow_frame=False, linestyle=style)
        camera.set_title("Waypoints on the current frame")
    else:
        bev = fig.add_subplot(row)

    for points, label, color, style in curves:
        bev.plot(points[:, 0], points[:, 1], linestyle=style, marker='o', markersize=4, color=color, label=label)
    bev.scatter(0, 0, marker='*', color='black', label="Ego")
    distances = np.linalg.norm(predicted - gt, axis=1)
    bev.set(title=f"Bird’s-eye view · ADE {distances.mean():.2f} m · FDE {distances[-1]:.2f} m",
            xlabel="Forward (m)", ylabel="Lateral (m)", aspect="equal", adjustable="datalim")
    bev.grid(alpha=0.25)
    bev.legend(loc="best", ncol=2)


def device_to_camera(P_device: np.ndarray, extrinsic_matrix: np.ndarray) -> np.ndarray:
    """Convert device coordinates to camera coordinates."""
    P_device_hom = np.append(P_device, 1)
    P_camera_hom = np.dot(extrinsic_matrix, P_device_hom)
    return P_camera_hom[:3]


def camera_to_image(P_camera: np.ndarray, intrinsic_matrix: np.ndarray) -> np.ndarray:
    """Convert camera coordinates to image coordinates."""
    P_image_hom = np.dot(intrinsic_matrix, P_camera)
    P_image = P_image_hom[:2] / P_image_hom[2]
    return P_image


def plot_trajectory_on_image(
    frame: np.ndarray,
    trajectory: np.ndarray,
    extrinsic_matrix: np.ndarray,
    intrinsic_matrix: np.ndarray,
    color: str = "red",
    label: str = "Trajectory",
    ax=None,
    imshow_frame: bool = True,
    linestyle: str = "-",
):
    """
    Plot trajectory on image (following tutorial.ipynb style).

    Args:
        frame: Image array (H, W, 3)
        trajectory: Trajectory points (N, 3) in device coordinates
        extrinsic_matrix: Camera extrinsic (3, 4) or (4, 4)
        intrinsic_matrix: Camera intrinsic (3, 3)
        color: Trajectory color
        label: Legend label
        ax: Matplotlib axis (creates new if None)
        imshow_frame: If False, skip ax.imshow (overlay more curves on same axes)
        linestyle: Matplotlib line style for the polyline
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))

    # Ensure extrinsic is (3, 4)
    if extrinsic_matrix.shape[0] == 4:
        extrinsic_matrix = extrinsic_matrix[:3, :]

    # Convert trajectory to camera then image coordinates
    traj_camera = np.array([device_to_camera(p, extrinsic_matrix) for p in trajectory])

    # Keep only points in front of camera (z > 0)
    valid_mask = traj_camera[:, 2] > 0
    traj_camera = traj_camera[valid_mask]

    if len(traj_camera) == 0:
        if imshow_frame:
            ax.imshow(frame)
        ax.set_title("No trajectory points visible")
        ax.axis('off')
        return ax

    # Convert to image coordinates
    traj_image = np.array([camera_to_image(p, intrinsic_matrix) for p in traj_camera])

    # Filter points within image bounds
    h, w = frame.shape[:2]
    valid_mask = (
        (traj_image[:, 0] >= 0) & (traj_image[:, 0] < w) &
        (traj_image[:, 1] >= 0) & (traj_image[:, 1] < h)
    )
    traj_image = traj_image[valid_mask]

    # Plot
    if imshow_frame:
        ax.imshow(frame)
    if len(traj_image) > 0:
        ax.plot(traj_image[:, 0], traj_image[:, 1],
               marker='o', color=color, linestyle=linestyle,
               linewidth=3, markersize=8, alpha=0.9, label=label)
    ax.axis('off')

    return ax


def visualize_sample(
    sample_idx: int,
    image_files: List[str],
    states: List[Dict],
    captions_data: List[Dict],
    num_traj_points: int = 60,
):
    """
    Simple function to visualize a sample with trajectory overlay.

    Args:
        sample_idx: Index into the data arrays
        image_files: List of image file paths
        states: List of state dicts (with trajectory, extrinsic_matrix, etc.)
        captions_data: List of caption dicts
        num_traj_points: Number of trajectory points to show (default 60 = 3s at 20Hz)
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    if sample_idx >= len(image_files) or sample_idx >= len(states):
        print(f"Error: sample_idx {sample_idx} out of range")
        return

    # Load data
    sample_image = image_files[sample_idx]
    state = states[sample_idx]
    caption = captions_data[sample_idx] if sample_idx < len(captions_data) else {}

    # Load frame
    frame = np.array(Image.open(sample_image))

    # Extract trajectory and matrices
    trajectory = np.array(state['trajectory'][:num_traj_points])
    extrinsic = np.array(state['extrinsic_matrix'])
    intrinsic = np.array(state['intrinsic_matrix'])

    # Get speed (required field - called 'vEgo' in dataset)
    if 'vEgo' not in state:
        raise KeyError(f"'vEgo' not found in state. Available keys: {list(state.keys())}")
    speed = state['vEgo']
    aEgo = state.get('aEgo', None)
    steer = state.get('steeringAngleDeg', None)

    # Get caption
    caption_text = caption.get('rich_caption', caption.get('plain_caption', 'No caption'))

    # Get file info
    video_id = os.path.basename(os.path.dirname(sample_image))
    frame_name = os.path.basename(sample_image)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Image with trajectory
    plot_trajectory_on_image(frame, trajectory, extrinsic, intrinsic,
                             color='lime', label='GT Trajectory', ax=axes[0])
    title = f"idx={sample_idx} | {video_id}/{frame_name} | {speed:.1f} m/s"
    if aEgo is not None and steer is not None:
        title += f" | Accel: {aEgo:.1f} | Steer: {steer:.0f}°"
    axes[0].set_title(title)
    axes[0].legend(loc='upper right')

    # Right: Bird's eye view
    axes[1].plot(trajectory[:, 0], trajectory[:, 1], 'g-o', markersize=3, label='Trajectory')
    axes[1].scatter([0], [0], c='red', s=100, marker='*', label='Ego', zorder=5)
    axes[1].set_xlabel('Forward (m)')
    axes[1].set_ylabel('Lateral (m)')
    axes[1].set_title(f"Bird's Eye View ({len(trajectory)} points)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_aspect('equal')

    plt.tight_layout()
    plt.show()

    # Print info
    print(f"🚗 Speed: {speed:.1f} m/s", end="")
    if aEgo is not None and steer is not None:
        print(f" | Accel: {aEgo:.1f} m/s² | Steer: {steer:.0f}°")
    else:
        print()
    print(f"📍 First 5 trajectory points (x, y, z):")
    for i, pt in enumerate(trajectory[:5]):
        print(f"   [{i}]: ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})")
    print(f"📝 Caption:\n{caption_text[:500]}{'...' if len(caption_text) > 500 else ''}")

    return


def visualize_dataset_sample(dataset, sample_idx: int):
    """
    Visualize a sample from CoVLADatasetPaper (train_dataset or val_dataset).
    Shows first frame (t-1s), current frame with trajectory, and bird's eye view.

    Usage:
        visualize_dataset_sample(val_dataset, 0)
        visualize_dataset_sample(train_dataset, 100)
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    if sample_idx >= len(dataset):
        print(f"Error: sample_idx {sample_idx} out of range (dataset has {len(dataset)} samples)")
        return

    sample = dataset[sample_idx]

    # Load frames:
    # - First frame: from tensor (224x224, no projection needed)
    # - Last frame: from path (original resolution for trajectory projection)
    first_frame, last_frame = _load_frames(sample)

    # Get data (handle both tensor and list/array formats)
    trajectory = sample['trajectory'].numpy() if hasattr(sample['trajectory'], 'numpy') else np.array(sample['trajectory'])
    extrinsic = sample['extrinsic_matrix'].numpy() if hasattr(sample['extrinsic_matrix'], 'numpy') else np.array(sample['extrinsic_matrix'])
    intrinsic = sample['intrinsic_matrix'].numpy() if hasattr(sample['intrinsic_matrix'], 'numpy') else np.array(sample['intrinsic_matrix'])
    ego_state_raw = sample['ego_state'].numpy() if hasattr(sample['ego_state'], 'numpy') else np.array(sample['ego_state'])
    caption = sample.get('caption', 'No caption')

    # Denormalize ego state
    ego = denormalize_ego_state(ego_state_raw)

    # Create figure - 2x2 panels
    num_frames = len(sample['image_paths'])
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    # Top-left: First frame (history, t-1s)
    axes[0].imshow(first_frame)
    axes[0].set_title(f"First Frame (t-{num_frames-1}×0.5s)")
    axes[0].axis('off')

    # Top-right: Current frame with trajectory
    plot_trajectory_on_image(last_frame, trajectory, extrinsic, intrinsic,
                             color='lime', label='GT Trajectory', ax=axes[1])
    axes[1].set_title(f"Current Frame | {ego['vEgo']:.1f} m/s | Steer: {ego['steeringAngleDeg']:.0f}°")
    axes[1].legend(loc='upper right')

    # Bottom-left: Next frame (world model target)
    next_frame = _load_next_frame(sample)
    offset = getattr(dataset.config, 'world_frame_offset', 1)
    if next_frame is not None:
        axes[2].imshow(next_frame)
        axes[2].set_title(f"Next Frame (world target, t+{offset}×0.5s)")
    else:
        axes[2].text(0.5, 0.5, "No next frame\n(use_world_model=False)",
                     ha='center', va='center', transform=axes[2].transAxes)
        axes[2].set_title("Next Frame (unavailable)")
    axes[2].axis('off')

    # Bottom-right: Bird's eye view
    axes[3].plot(trajectory[:, 0], trajectory[:, 1], 'g-o', markersize=4, label='Trajectory')
    axes[3].scatter([0], [0], c='red', s=100, marker='*', label='Ego', zorder=5)
    axes[3].set_xlabel('Forward (m)')
    axes[3].set_ylabel('Lateral (m)')
    axes[3].set_title(f"Bird's Eye View ({len(trajectory)} points)")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    axes[3].set_aspect('equal')

    plt.suptitle(f"Dataset sample {sample_idx}", fontsize=12)
    plt.tight_layout()
    plt.show()

    # Print info
    print(f"🚗 Speed: {ego['vEgo']:.1f} m/s | Accel: {ego['aEgo']:.1f} m/s² | Steer: {ego['steeringAngleDeg']:.0f}°")
    print(f"📍 First 5 trajectory points (x, y, z):")
    for i, pt in enumerate(trajectory[:5]):
        print(f"   [{i}]: ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})")
    print(f"📝 Caption:\n{caption[:500]}{'...' if len(caption) > 500 else ''}")


def save_loss_plot(history: Dict, path):
    """Save the available epoch losses, including runs without an evaluation split."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    panels = [
        ("Total loss", (("train_loss", "Train"), ("val_loss", "Eval"))),
        ("Caption cross-entropy", (("train_caption_loss", "Train"), ("val_caption_loss", "Eval"))),
        ("Trajectory loss", (("train_trajectory_loss", "Train"), ("val_trajectory_loss", "Eval"))),
        ("Next-frame Smooth L1", (("train_world_loss", "Model"), ("train_world_baseline", "Copy current"))),
    ]
    panels = [(title, series) for title, series in panels if any(len(history.get(key, [])) for key, _ in series)]
    rows, cols = (2, 2) if len(panels) == 4 else (1, len(panels))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.7 * rows), squeeze=False, constrained_layout=True)
    for ax, (title, series) in zip(axes.flat, panels):
        for (key, label), style in zip(series, ("-o", "--s")):
            values = history.get(key, [])
            if len(values):
                ax.plot(range(1, len(values) + 1), values, style, markersize=3, label=label)
        ax.set(title=title, xlabel="Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        ax.grid(alpha=0.22)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_training_curves(history: Dict):
    """Plot training curves."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Loss
    axes[0].plot(history['train_loss'], 'b-', label='Train')
    if history['val_loss']:
        axes[0].plot(history['val_loss'], 'r-', label='Val')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ADE
    if history['val_ade']:
        axes[1].plot(history['val_ade'], 'g-o')
        axes[1].axhline(y=0.955, color='r', linestyle='--', label='Paper (pred captions)')
        axes[1].axhline(y=0.814, color='b', linestyle='--', label='Paper (GT captions)')
        axes[1].set_title('Average Displacement Error')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('ADE (m)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    # FDE
    if history['val_fde']:
        axes[2].plot(history['val_fde'], 'g-o')
        axes[2].axhline(y=2.239, color='r', linestyle='--', label='Paper (pred captions)')
        axes[2].axhline(y=1.655, color='b', linestyle='--', label='Paper (GT captions)')
        axes[2].set_title('Final Displacement Error')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('FDE (m)')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def _draw_trajectory(frame, trajectory, extrinsic, intrinsic, color):
    """Helper: project and draw trajectory on frame. Returns modified frame."""
    import cv2
    h, w = frame.shape[:2]
    if extrinsic.shape[0] == 4:
        extrinsic = extrinsic[:3, :]

    traj_cam = np.array([device_to_camera(p, extrinsic) for p in trajectory])
    valid = traj_cam[:, 2] > 0
    if not np.any(valid):
        return frame

    traj_img = np.array([camera_to_image(p, intrinsic) for p in traj_cam[valid]])
    mask = (traj_img[:, 0] >= 0) & (traj_img[:, 0] < w) & (traj_img[:, 1] >= 0) & (traj_img[:, 1] < h)
    traj_img = traj_img[mask]

    if len(traj_img) > 1:
        pts = traj_img.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], False, color, 3)
        for pt in traj_img:
            cv2.circle(frame, tuple(pt.astype(int)), 5, color, -1)
    return frame


def _to_numpy(x):
    """Convert tensor/list to numpy array."""
    if hasattr(x, 'numpy'):
        return x.numpy()
    return np.array(x)


def _load_frame(sample, debug=False):
    """Load high-res frame from sample (current frame) for projection."""
    path = sample['image_paths'][-1]
    return np.array(Image.open(path).convert('RGB'))


def _load_frames(sample, debug=False):
    """
    Load first and last frames from sample (both from paths for consistent resolution).
    """
    first_frame = np.array(Image.open(sample['image_paths'][0]).convert('RGB'))
    last_frame = np.array(Image.open(sample['image_paths'][-1]).convert('RGB'))
    return first_frame, last_frame


def _load_next_frame(sample):
    """Load the world-model target (next) frame, or None if unavailable (use_world_model=False)."""
    path = sample.get('next_image_path')
    if not path:
        return None
    return np.array(Image.open(path).convert('RGB'))


def _predict_sample(
    model,
    sample,
    caption_mode="pred",
    debug=False,
    speed: Optional[float] = None,
    nav_cmd: Optional[str] = None,
):
    """
    Run inference on a dataset sample. Returns dict with all needed data.

    ``speed`` (m/s) and ``nav_cmd`` optionally override the sample inputs without
    modifying the sample. Navigation accepts LEFT/RIGHT/STRAIGHT or "turn left"/
    "turn right", case-insensitively.

    Returns:
        dict with: first_frame, last_frame, gt_traj, pred_traj, trajectory_physics, extrinsic, intrinsic,
                   ego_state, gt_caption, pred_caption, ade, fde, nav_cmd
    """
    device = next(model.parameters()).device

    # Extract data from sample
    first_frame, last_frame = _load_frames(sample, debug=debug)
    gt_traj = _to_numpy(sample['trajectory'])
    extrinsic = _to_numpy(sample['extrinsic_matrix'])
    intrinsic = _to_numpy(sample['intrinsic_matrix'])
    ego_state = sample['ego_state']  # (3,) tensor: [vEgo/30, aEgo/5, steering/500]
    gt_caption = sample.get('caption', '')
    effective_nav_cmd = sample['nav_cmd']
    nav_cmd_idx = sample['nav_cmd_idx']

    if speed is not None:
        speed = float(speed)
        if not np.isfinite(speed):
            raise ValueError(f"speed must be finite, got {speed}")
        ego_state = torch.as_tensor(ego_state).clone()
        ego_state[0] = speed / EGO_STATE_SCALES['vEgo']

    if nav_cmd is not None:
        nav_key = str(nav_cmd).strip().lower()
        nav_aliases = {
            'left': 'LEFT',
            'turn left': 'LEFT',
            'right': 'RIGHT',
            'turn right': 'RIGHT',
            'straight': 'STRAIGHT',
        }
        if nav_key not in nav_aliases:
            raise ValueError(
                "nav_cmd must be LEFT, RIGHT, STRAIGHT, 'turn left', or 'turn right'"
            )
        effective_nav_cmd = nav_aliases[nav_key]
        nav_cmd_idx = torch.tensor(NAV_CMD_TO_IDX[effective_nav_cmd], dtype=torch.long)
    nav_cmd = effective_nav_cmd

    # Physics-based trajectory (from IMU simulation)
    traj_physics = sample.get('trajectory_physics')
    if traj_physics is not None:
        traj_physics = _to_numpy(traj_physics)  # (10, 3)

    # Run inference with multi-frame input
    with torch.no_grad():
        images_input = sample['images'].unsqueeze(0).to(device)  # (1, num_frames, C, H, W)
        result = model.predict(
            images_input,
            ego_state,
            nav_cmd_idx,
            caption=gt_caption if caption_mode == "gt" else None,
            caption_mode=caption_mode,
        )
    pred_traj = result['trajectory']
    pred_caption = result.get('caption', gt_caption)

    # Compute metrics
    ade = compute_ade(torch.tensor(pred_traj).unsqueeze(0), torch.tensor(gt_traj).unsqueeze(0))
    fde = compute_fde(torch.tensor(pred_traj).unsqueeze(0), torch.tensor(gt_traj).unsqueeze(0))

    # Convert ego_state to numpy for display
    ego_state_np = ego_state.numpy() if hasattr(ego_state, 'numpy') else np.array(ego_state)

    return {
        'first_frame': first_frame,  # First frame (t-1s)
        'last_frame': last_frame,    # Current frame
        'gt_traj': gt_traj,
        'pred_traj': pred_traj,
        'trajectory_physics': traj_physics,  # (10, 3) or None - simulated from IMU
        'extrinsic': extrinsic,
        'intrinsic': intrinsic,
        'ego_state': ego_state_np,  # (3,) [vEgo/30, aEgo/5, steering/500] normalized
        'nav_cmd': nav_cmd,  # 'LEFT', 'RIGHT', or 'STRAIGHT'
        'gt_caption': gt_caption,
        'pred_caption': pred_caption,
        'ade': ade,
        'fde': fde,
        'diffusion_cond': result.get('diffusion_cond'),
    }


def visualize(
    model,
    dataset,
    idx: int = 0,
    caption_mode: str = "pred",
    diffusion_fan_k: Optional[int] = None,
    speed: Optional[float] = None,
    nav_cmd: Optional[str] = None,
):
    """
    Visualize model prediction on a dataset sample (matplotlib).

    ``speed`` (m/s) and ``nav_cmd`` override one sample's inference inputs. When
    omitted, the original dataset values are used.

    With ``use_diffusion_trajectory``, optional K extra DDPM samples (fan) on camera + BEV.
    ``diffusion_fan_k=None`` uses ``config.diffusion_eval_num_samples``; set ``0`` to disable.

    Usage:
        visualize(model, val_dataset, idx=0)
        visualize(model, val_dataset, idx=10, caption_mode="gt")
        visualize(model, val_dataset, idx=0, diffusion_fan_k=8)
        visualize(model, val_dataset, idx=0, speed=10, nav_cmd="turn left")
    """
    import matplotlib.pyplot as plt

    sample = dataset[idx]
    r = _predict_sample(
        model,
        sample,
        caption_mode,
        speed=speed,
        nav_cmd=nav_cmd,
    )

    use_d = getattr(model.config, "use_diffusion_trajectory", False)
    if diffusion_fan_k is None:
        k_fan = getattr(model.config, "diffusion_eval_num_samples", 8) if use_d else 0
    else:
        k_fan = int(diffusion_fan_k) if use_d else 0

    fan_trajs = []
    if k_fan > 0 and r.get("diffusion_cond") is not None and getattr(model, "traj_diffusion", None) is not None:
        dc = r["diffusion_cond"]
        cfg_s = getattr(model.config, "diffusion_cfg_fan_scale", 0.7)
        with torch.no_grad():
            for _ in range(k_fan):
                fan_trajs.append(model.traj_diffusion.sample(dc, cfg_scale=cfg_s).cpu().numpy()[0])
    cmap = plt.cm.tab10

    # Get physics trajectory from prediction result
    traj_physics = r.get('trajectory_physics')  # (10, 3) or None

    # Create figure: 3 panels [First Frame | Current Frame | Bird's Eye View]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Denormalize ego state
    ego = denormalize_ego_state(r['ego_state'])
    nav_cmd = r['nav_cmd']

    # Left: First frame (t-1s)
    ax1 = axes[0]
    ax1.imshow(r['first_frame'])
    ax1.set_title(f"First Frame (t-1s)")
    ax1.axis('off')

    # Middle: Current frame with trajectories
    ax2 = axes[1]
    plot_trajectory_on_image(r['last_frame'], r['gt_traj'], r['extrinsic'], r['intrinsic'],
                             color='green', label='GT', ax=ax2, imshow_frame=True)
    plot_trajectory_on_image(r['last_frame'], r['pred_traj'], r['extrinsic'], r['intrinsic'],
                             color='red', label='Pred', ax=ax2, imshow_frame=False)

    # Plot physics trajectory on image if available
    if traj_physics is not None:
        plot_trajectory_on_image(r['last_frame'], traj_physics, r['extrinsic'], r['intrinsic'],
                                 color='blue', label='Physics', ax=ax2, imshow_frame=False)

    for j, ft in enumerate(fan_trajs):
        plot_trajectory_on_image(
            r['last_frame'], ft, r['extrinsic'], r['intrinsic'],
            color=cmap((j % 10) / 9.0), label=(f"s{j}" if j < 4 else None),
            ax=ax2, imshow_frame=False,
        )

    ax2.legend(loc='upper right')
    fan_note = f" | fan K={len(fan_trajs)}" if fan_trajs else ""
    ax2.set_title(f"Current Frame | Nav: {nav_cmd} | ADE: {r['ade']:.2f}m | FDE: {r['fde']:.2f}m | {ego['vEgo']:.1f} m/s{fan_note}")

    # Right: Bird's eye view
    ax3 = axes[2]
    ax3.plot(r['gt_traj'][:, 0], r['gt_traj'][:, 1], 'g-o', markersize=5, label='GT')
    ax3.plot(r['pred_traj'][:, 0], r['pred_traj'][:, 1], 'r-o', markersize=5, label='Pred')

    # Plot physics trajectory in bird's eye view
    if traj_physics is not None:
        ax3.plot(traj_physics[:, 0], traj_physics[:, 1], 'b-s', markersize=4,
                 label='Physics (IMU)', alpha=0.7, linewidth=1.5)

    for j, ft in enumerate(fan_trajs):
        ax3.plot(ft[:, 0], ft[:, 1], '-', color=cmap((j % 10) / 9.0), linewidth=1.2, alpha=0.85)

    ax3.scatter([0], [0], c='blue', s=100, marker='*', label='Ego', zorder=5)
    ax3.set_xlabel('Forward (m)')
    ax3.set_ylabel('Lateral (m)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')
    bev_note = f" +{len(fan_trajs)} samples" if fan_trajs else ""
    ax3.set_title(f"Bird's Eye View{bev_note}")

    plt.tight_layout()
    plt.show()

    # Print ego state and nav cmd info
    print(f"🧭 Nav: {nav_cmd} | Speed: {ego['vEgo']:.1f} m/s | Accel: {ego['aEgo']:.1f} m/s² | Steer: {ego['steeringAngleDeg']:.0f}°")
    print(f"📝 GT Caption: {r['gt_caption'][:500]}...")
    print(f"📝 Pred Caption: {r['pred_caption'][:500]}...")
    if traj_physics is not None:
        print(f"📐 Physics trajectory available (10 points from IMU yaw rate)")


def generate_eval_images(
    model,
    dataset,
    output_dir: str = "eval",
    start_idx: int = 0,
    num_frames: int = 50,
    caption_mode: str = "pred",
    show_gt: bool = True,
    generate_video: bool = True,
    fps: int = 3,
    diffusion_fan_k: Optional[int] = None,
):
    """
    Generate evaluation images with trajectory overlay + bird's eye view + captions.
    Optionally generates a video from the images.

    Usage:
        generate_eval_images(model, val_dataset, "eval", num_frames=30)
        generate_eval_images(model, val_dataset, "eval", num_frames=30, generate_video=True, fps=5)

    Output: eval/0000.png, eval/0001.png, ... and eval/eval.mp4 (if generate_video=True)
    """
    import matplotlib.pyplot as plt
    from tqdm import tqdm

    os.makedirs(output_dir, exist_ok=True)
    end_idx = min(start_idx + num_frames, len(dataset))
    print(f"🖼️ Generating {end_idx - start_idx} images → {output_dir}/")
    model.eval()

    use_d = getattr(model.config, "use_diffusion_trajectory", False)
    if diffusion_fan_k is None:
        k_fan = getattr(model.config, "diffusion_eval_num_samples", 4) if use_d else 0
    else:
        k_fan = int(diffusion_fan_k) if use_d else 0

    cmap = plt.cm.tab10
    metrics = []
    saved_images = []

    for i in tqdm(range(start_idx, end_idx), desc="Processing", mininterval=300.0):
        sample = dataset[i]
        r = _predict_sample(model, sample, caption_mode)
        metrics.append({'ade': r['ade'], 'fde': r['fde']})

        fan_trajs = []
        if k_fan > 0 and r.get("diffusion_cond") is not None and getattr(model, "traj_diffusion", None) is not None:
            dc = r["diffusion_cond"]
            cfg_s = getattr(model.config, "diffusion_cfg_fan_scale", 0.7)
            with torch.no_grad():
                for _ in range(k_fan):
                    fan_trajs.append(model.traj_diffusion.sample(dc, cfg_scale=cfg_s).cpu().numpy()[0])

        # Get GT caption from sample
        gt_caption = sample.get('caption', 'N/A')

        # Denormalize ego state and get nav_cmd
        ego = denormalize_ego_state(r['ego_state'])
        nav_cmd = r['nav_cmd']

        # Create figure with 3 columns: [First Frame | Current Frame | Bird's Eye View]
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # Left: First frame (t-1s)
        ax1 = axes[0]
        ax1.imshow(r['first_frame'])
        ax1.set_title(f"First Frame (t-1s)")
        ax1.axis('off')

        # Middle: Current frame with trajectory overlay
        ax2 = axes[1]
        plot_trajectory_on_image(r['last_frame'], r['gt_traj'], r['extrinsic'], r['intrinsic'],
                                 color='green', label='GT', ax=ax2, imshow_frame=True)
        plot_trajectory_on_image(r['last_frame'], r['pred_traj'], r['extrinsic'], r['intrinsic'],
                                 color='red', label='Pred', ax=ax2, imshow_frame=False)
        for j, ft in enumerate(fan_trajs):
            plot_trajectory_on_image(
                r['last_frame'], ft, r['extrinsic'], r['intrinsic'],
                color=cmap((j % 10) / 9.0), label=(f"s{j}" if j < 4 else None),
                ax=ax2, imshow_frame=False,
            )
        ax2.legend(loc='upper right')
        fan_note = f" | fan K={len(fan_trajs)}" if fan_trajs else ""
        ax2.set_title(f"Frame {i} | Nav: {nav_cmd} | ADE: {r['ade']:.2f}m | FDE: {r['fde']:.2f}m | {ego['vEgo']:.1f} m/s{fan_note}")

        # Right: Bird's eye view
        ax3 = axes[2]
        ax3.plot(r['gt_traj'][:, 0], r['gt_traj'][:, 1], 'g-o', markersize=6, linewidth=2, label='GT')
        ax3.plot(r['pred_traj'][:, 0], r['pred_traj'][:, 1], 'r-o', markersize=6, linewidth=2, label='Pred')
        for j, ft in enumerate(fan_trajs):
            ax3.plot(ft[:, 0], ft[:, 1], '-', color=cmap((j % 10) / 9.0), linewidth=1.2, alpha=0.85)
        ax3.scatter([0], [0], c='blue', s=150, marker='*', label='Ego', zorder=5)
        ax3.set_xlabel('Forward (m)')
        ax3.set_ylabel('Lateral (m)')
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
        ax3.set_aspect('equal')
        bev_note = f" +{len(fan_trajs)} samples" if fan_trajs else ""
        ax3.set_title(f"Bird's Eye View{bev_note}")

        plt.tight_layout()

        # Add captions as text below the figure
        gt_text = f"GT: {gt_caption[:500]}..." if len(gt_caption) > 500 else f"GT: {gt_caption}"
        pred_text = f"Pred: {r['pred_caption'][:500]}..." if len(r['pred_caption']) > 500 else f"Pred: {r['pred_caption']}"

        # Adjust layout first to make room for captions (bottom) and title (top)
        plt.subplots_adjust(bottom=0.22, top=0.92)

        # Place captions in the margin area (y in figure coordinates, 0=bottom, 1=top)
        fig.text(0.02, 0.12, gt_text, fontsize=9, color='green', wrap=True)
        fig.text(0.02, 0.02, pred_text, fontsize=9, color='red', wrap=True)

        # Save (no bbox_inches='tight' to ensure consistent image sizes for video)
        img_path = f"{output_dir}/{i-start_idx:04d}.png"
        plt.savefig(img_path, dpi=120)
        plt.close(fig)
        saved_images.append(img_path)

    avg_ade = np.mean([m['ade'] for m in metrics])
    avg_fde = np.mean([m['fde'] for m in metrics])
    print(f"✅ Saved {len(metrics)} images to {output_dir}/ | ADE: {avg_ade:.3f}m, FDE: {avg_fde:.3f}m")

    # Generate video from saved images
    if generate_video and saved_images:
        try:
            import imageio
            video_path = f"{output_dir}/eval.mp4"

            # Read images and write video
            writer = imageio.get_writer(video_path, fps=fps, codec='libx264', quality=8)
            for img_path in saved_images:
                frame = imageio.imread(img_path)
                writer.append_data(frame)
            writer.close()

            print(f"🎬 Generated video: {video_path} ({len(saved_images)} frames @ {fps} fps)")
        except ImportError:
            print("⚠️ imageio not installed. Run: pip install imageio imageio-ffmpeg")
        except Exception as e:
            print(f"⚠️ Video generation failed: {e}")
    return {'output_dir': output_dir, 'num_frames': len(metrics), 'avg_ade': avg_ade, 'avg_fde': avg_fde}


def find_worst_predictions(
    model,
    dataset,
    output_dir: str = "worst_predictions",
    num_worst: int = 200,
    caption_mode: str = "pred",
    batch_size: int = 16,
):
    """
    Find and save the worst ADE predictions for error analysis.
    Uses batched inference for speed.

    Usage:
        results = find_worst_predictions(model, val_dataset, num_worst=200)
        results = find_worst_predictions(model, val_dataset, num_worst=200, batch_size=32)

    Output files: worst_predictions/0000_ade5.23_idx1234.png (ranked by ADE, worst first)
    """
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    from torch.utils.data import DataLoader

    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    device = next(model.parameters()).device

    # Create dataloader for batched inference
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Evaluate all samples in batches
    print(f"Evaluating {len(dataset)} samples (batch_size={batch_size})...")
    all_ade_fde = []  # Store (idx, ade, fde) for all samples

    sample_idx = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Computing ADE", mininterval=120.0):
            images = batch['images'].to(device)  # (B, num_frames, C, H, W)
            trajectories = batch['trajectory'].to(device)
            captions = batch['caption'] if caption_mode == "gt" else None
            ego_state = batch['ego_state'].to(device)
            nav_cmd_idx = batch['nav_cmd_idx'].to(device)

            # Forward pass
            output = model(images, captions=captions, ego_state=ego_state, nav_cmd_idx=nav_cmd_idx)

            pred_trajs = output['pred_trajectory'].cpu()  # (B, 10, 3)
            gt_trajs = trajectories.cpu()  # (B, 10, 3)

            # Compute ADE/FDE for each sample in batch
            for i in range(len(images)):
                ade = compute_ade(pred_trajs[i:i+1], gt_trajs[i:i+1])
                fde = compute_fde(pred_trajs[i:i+1], gt_trajs[i:i+1])
                all_ade_fde.append({
                    'idx': sample_idx,
                    'ade': ade,
                    'fde': fde,
                })
                sample_idx += 1

    # Sort by ADE (worst first) and get top N indices
    all_ade_fde.sort(key=lambda x: x['ade'], reverse=True)

    actual_num_worst = min(num_worst, len(all_ade_fde))
    print(f"\nWorst {actual_num_worst} ADE range: {all_ade_fde[actual_num_worst-1]['ade']:.2f} - {all_ade_fde[0]['ade']:.2f} m")

    # Load, predict, and save worst samples in one pass
    print(f"Saving worst {actual_num_worst} predictions to {output_dir}/...")
    worst = []
    for rank, item in enumerate(tqdm(all_ade_fde[:actual_num_worst], desc="Processing worst")):
        idx = item['idx']
        sample = dataset[idx]
        r = _predict_sample(model, sample, caption_mode)

        worst.append({
            'idx': idx,
            'ade': item['ade'],
            'fde': item['fde'],
        })

        # Save visualization: 3 panels [First Frame | Current Frame | Bird's Eye View]
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        ego = denormalize_ego_state(r['ego_state'])
        nav_cmd = r['nav_cmd']
        traj_physics = r.get('trajectory_physics')

        # Left: First frame (t-1s)
        ax1 = axes[0]
        ax1.imshow(r['first_frame'])
        ax1.set_title(f"First Frame (t-1s)")
        ax1.axis('off')

        # Middle: Current frame with trajectory
        ax2 = axes[1]
        plot_trajectory_on_image(r['last_frame'], r['gt_traj'], r['extrinsic'], r['intrinsic'],
                                 color='green', label='GT', ax=ax2)
        plot_trajectory_on_image(r['last_frame'], r['pred_traj'], r['extrinsic'], r['intrinsic'],
                                 color='red', label='Pred', ax=ax2)

        # Plot physics trajectory if available
        if traj_physics is not None:
            plot_trajectory_on_image(r['last_frame'], traj_physics, r['extrinsic'], r['intrinsic'],
                                     color='blue', label='Physics', ax=ax2)

        ax2.legend(loc='upper right')
        ax2.set_title(f"Rank {rank+1} | Idx {item['idx']} | Nav: {nav_cmd} | ADE: {item['ade']:.2f}m | FDE: {item['fde']:.2f}m\n"
                      f"Speed: {ego['vEgo']:.1f} m/s | Steer: {ego['steeringAngleDeg']:.0f}°")

        # Right: Bird's eye view
        ax3 = axes[2]
        ax3.plot(r['gt_traj'][:, 0], r['gt_traj'][:, 1], 'g-o', markersize=6, linewidth=2, label='GT')
        ax3.plot(r['pred_traj'][:, 0], r['pred_traj'][:, 1], 'r-o', markersize=6, linewidth=2, label='Pred')

        # Plot physics trajectory in bird's eye view
        if traj_physics is not None:
            ax3.plot(traj_physics[:, 0], traj_physics[:, 1], 'b-s', markersize=4,
                     linewidth=1.5, label='Physics', alpha=0.7)

        ax3.scatter([0], [0], c='blue', s=150, marker='*', label='Ego', zorder=5)
        ax3.set_xlabel('Forward (m)')
        ax3.set_ylabel('Lateral (m)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_aspect('equal')
        ax3.set_title("Bird's Eye View")

        plt.tight_layout()

        # Add captions (same layout as generate_eval_images)
        gt_caption = sample.get('caption', 'N/A')[:500]
        pred_caption = r['pred_caption'][:500]
        gt_text = f"GT: {gt_caption}..." if len(sample.get('caption', '')) > 500 else f"GT: {gt_caption}"
        pred_text = f"Pred: {pred_caption}..." if len(r['pred_caption']) > 500 else f"Pred: {pred_caption}"

        # Adjust layout to make room for captions (bottom) and title (top)
        plt.subplots_adjust(bottom=0.22, top=0.92)

        # Place captions in the margin area
        fig.text(0.02, 0.12, gt_text, fontsize=9, color='green', wrap=True)
        fig.text(0.02, 0.02, pred_text, fontsize=9, color='red', wrap=True)

        plt.savefig(f"{output_dir}/{rank:04d}_ade{item['ade']:.2f}_idx{item['idx']}.png", dpi=100)
        plt.close(fig)

    print(f"✅ Saved {len(worst)} worst predictions to {output_dir}/")

    # Return summary
    return {
        'worst': worst,  # List of {idx, ade, fde} for worst samples
        'all_ade_fde': all_ade_fde,  # List of {idx, ade, fde} for all samples
        'mean_ade': np.mean([r['ade'] for r in all_ade_fde]),
        'worst_ade': worst[0]['ade'] if worst else 0,
        'output_dir': output_dir,
    }


def visualize_training_sample(trainer, batch, output, step):
    """Visualize a training sample (first item in batch)."""
    import matplotlib.pyplot as plt

    # Clear previous visualization only, then reprint epoch summaries.
    # Skip clear when diffusion_debug_forward: clear_output wipes earlier [diffusion] prints in the cell.
    try:
        from IPython.display import clear_output
        if not getattr(trainer.model.config, "diffusion_debug_forward", False):
            clear_output(wait=True)

        # Reprint training info and epoch summaries
        if hasattr(trainer, '_training_info'):
            for line in trainer._training_info:
                print(line)

        if hasattr(trainer, '_header'):
            print(trainer._header)
            print("-" * len(trainer._header))

        if hasattr(trainer, '_epoch_summaries') and trainer._epoch_summaries:
            for summary in trainer._epoch_summaries:
                print(summary)
            print()
    except ImportError:
        pass

    trainer.model.eval()

    # Get first sample from batch
    gt_traj = batch['trajectory'][0].cpu().numpy()

    # Get nav command
    nav_cmd = batch['nav_cmd'][0]
    nav_cmd_idx = batch['nav_cmd_idx'][0:1].to(trainer.device)

    # Re-compute prediction in eval mode (training output has dropout noise)
    images_input = batch['images'][0:1].to(trainer.device)  # (1, num_frames, C, H, W)
    gt_tensor = batch['trajectory'][0:1].to(trainer.device)
    next_images = trainer._batch_next_images(batch)
    if next_images is not None:
        next_images = next_images[0:1]

    # With GT in forward: same as val — diffusion uses x0_hat (noise estimate), not full sample().
    # Without GT, diffusion would plot pure sample() which is often chaotic until sampling is well trained.
    with torch.no_grad():
        eval_output = trainer.model(
            images_input,
            captions=[batch['caption'][0]],
            trajectories=gt_tensor,
            ego_state=batch['ego_state'][0:1].to(trainer.device),
            nav_cmd_idx=nav_cmd_idx,
            next_images=next_images,
        )
    pred_traj = eval_output['pred_trajectory'][0].cpu().numpy()
    if trainer.model.config.use_diffusion_trajectory and hasattr(trainer.model.traj_diffusion, 'last_debug_info'):
        print(trainer.model.traj_diffusion.last_debug_info)
    # Diffusion: optional extra full sample() curves (same cond); Pred(x0_hat) is always above
    sample_trajs = []
    if trainer.model.config.use_diffusion_trajectory:
        cmap = plt.cm.tab10
        dc = eval_output["diffusion_cond"]
        n_s = max(0, int(trainer.model.config.diffusion_viz_num_samples))
        for _ in range(n_s):
            sample_trajs.append(trainer.model.traj_diffusion.sample(dc, cfg_scale=trainer.model.config.diffusion_cfg_fan_scale).cpu().numpy()[0])
    else:
        cmap = None
    caption = batch['caption'][0] if isinstance(batch['caption'], list) else batch['caption']

    teacher_traj = None
    if trainer.teacher is not None:
        with torch.no_grad():
            tt = trainer._teacher_pred_trajectory(
                images_input,
                [caption],
                batch['ego_state'][0:1].to(trainer.device),
                nav_cmd_idx,
            )
        teacher_traj = tt[0].cpu().numpy()

    # Get ego state and denormalize
    ego_state_raw = batch['ego_state'][0].cpu().numpy()  # (3,) normalized
    ego = denormalize_ego_state(ego_state_raw)

    # Get matrices - DataLoader collates as [row][col][batch_idx]
    extrinsic = np.array([[col[0].item() for col in row] for row in batch['extrinsic_matrix']])
    intrinsic = np.array([[col[0].item() for col in row] for row in batch['intrinsic_matrix']])

    # Load frames from paths (original resolution for consistent display)
    # DataLoader collates lists as: batch['image_paths'][frame_idx][batch_idx]
    # So first sample's first frame = batch['image_paths'][0][0]
    # And first sample's last frame = batch['image_paths'][-1][0]
    first_path = batch['image_paths'][0][0]   # First frame of first sample
    last_path = batch['image_paths'][-1][0]   # Last frame of first sample
    first_frame = np.array(Image.open(first_path).convert('RGB'))
    last_frame = np.array(Image.open(last_path).convert('RGB'))

    # Metrics: val-aligned on x0_hat; optional sample ADE (first sample curve)
    ade = np.mean(np.linalg.norm(pred_traj - gt_traj, axis=1))
    fde = np.linalg.norm(pred_traj[-1] - gt_traj[-1])
    ade_s = (
        np.mean(np.linalg.norm(sample_trajs[0] - gt_traj, axis=1))
        if sample_trajs
        else None
    )

    # Generate predicted caption (uses all frames)
    with torch.no_grad():
        ego_tensor = batch['ego_state'][0:1].to(trainer.device)
        nav_cmd_idx = batch['nav_cmd_idx'][0:1].to(trainer.device)
        pred_caption = trainer.model.generate_caption(images_input, ego_tensor, nav_cmd_idx)[0]

    # Get physics trajectory (always available like gt_traj)
    traj_physics = batch['trajectory_physics'][0].cpu().numpy()

    has_diff_viz = trainer.model.config.use_diffusion_trajectory and output.get('diffusion_t') is not None
    pred_world = eval_output.get('pred_world_latent')
    if pred_world is not None:
        fig = plt.figure(figsize=(20, 10))
        top, bottom = fig.add_gridspec(2, 1)
        ax1, ax2, ax3 = top.subgridspec(1, 3).subplots()
        frame_axes = bottom.subgridspec(1, 4).subplots()
        _plot_vae_frames(frame_axes, trainer.model, images_input[:, -1], next_images, pred_world, "GT caption")
    else:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        ax1, ax2, ax_next, ax3 = axes.flat
        if next_images is not None:
            with Image.open(batch['next_image_path'][0]) as img:
                ax_next.imshow(img.convert('RGB'))
            offset = trainer.model.config.world_frame_offset * 0.5
            ax_next.set_title(f"Next frame (+{offset:g} s)")
        ax_next.axis('off')

    ax1.imshow(first_frame)
    ax1.set_title(f"First Frame (t-1s)")
    ax1.axis('off')

    # Use actual x_t from training forward pass
    x_t_viz = None
    diff_title_extra = ""
    if has_diff_viz:
        diff = trainer.model.traj_diffusion
        sqrt_acp_arr = diff.sqrt_acp.cpu().numpy()
        sqrt_om_arr = diff.sqrt_one_minus_acp.cpu().numpy()
        diff_ti = int(output['diffusion_t'][0].item())
        s_w, n_w = sqrt_acp_arr[diff_ti], sqrt_om_arr[diff_ti]
        x_t_viz = output['diffusion_x_t'][0].cpu().numpy()
        diff_title_extra = f" | t={diff_ti}/{diff.num_timesteps} sig={s_w:.2f} noise={n_w:.2f} ᾱT={sqrt_acp_arr[-1]**2:.3f}"

    # Current frame with trajectory
    plot_trajectory_on_image(last_frame, gt_traj, extrinsic, intrinsic, color='green', label='GT', ax=ax2, imshow_frame=True)
    pred_lbl = "Pred (x0_hat)" if trainer.model.config.use_diffusion_trajectory else "Pred"
    plot_trajectory_on_image(last_frame, pred_traj, extrinsic, intrinsic, color='red', label=pred_lbl, ax=ax2, imshow_frame=False)
    if sample_trajs:
        plot_trajectory_on_image(
            last_frame, sample_trajs[0], extrinsic, intrinsic,
            color='magenta', linestyle='--', label='Pred (sample)', ax=ax2, imshow_frame=False,
        )
        for j, st in enumerate(sample_trajs[1:], start=1):
            plot_trajectory_on_image(
                last_frame, st, extrinsic, intrinsic,
                color=cmap((j % 10) / 9.0), label=(f"sample+{j}" if j <= 2 else None),
                ax=ax2, imshow_frame=False,
            )
    if teacher_traj is not None:
        plot_trajectory_on_image(
            last_frame, teacher_traj, extrinsic, intrinsic, color='darkorange', label='Teacher', ax=ax2, imshow_frame=False
        )
    plot_trajectory_on_image(last_frame, traj_physics, extrinsic, intrinsic, color='blue', label='Physics', ax=ax2, imshow_frame=False)
    if x_t_viz is not None:
        plot_trajectory_on_image(last_frame, x_t_viz, extrinsic, intrinsic, color='orange', linestyle=':', label=f'x_t (t={diff_ti})', ax=ax2, imshow_frame=False)
    ax2.legend(loc='upper right')
    samp_note = f" | ADE_s {ade_s:.2f}m" if ade_s is not None else ""
    world_note = ""
    if trainer.model.config.use_world_model and eval_output.get('world_baseline') is not None:
        wld = float(eval_output['world_loss'])
        wbase = float(eval_output['world_baseline'])
        world_note = f" | Wld {wld:.3f} Wbase {wbase:.3f} WΔ {wbase - wld:+.3f}"
    ax2.set_title(
        f"Current Frame | Nav: {nav_cmd} | ADE {ade:.2f}m | FDE {fde:.2f}m | {ego['vEgo']:.1f} m/s{samp_note}{world_note}"
    )

    # Bird's eye view
    ax3.plot(gt_traj[:, 0], gt_traj[:, 1], 'g-o', markersize=5, label='GT')
    ax3.plot(pred_traj[:, 0], pred_traj[:, 1], 'r-o', markersize=5, label=pred_lbl)
    if teacher_traj is not None:
        ax3.plot(
            teacher_traj[:, 0],
            teacher_traj[:, 1],
            color='darkorange',
            marker='^',
            markersize=4,
            label='Teacher',
            linewidth=1.5,
        )
    ax3.plot(traj_physics[:, 0], traj_physics[:, 1], 'b-s', markersize=4,
             label='Physics', alpha=0.7, linewidth=1.5)
    if sample_trajs:
        ax3.plot(sample_trajs[0][:, 0], sample_trajs[0][:, 1], '--', color='magenta', linewidth=2, markersize=4, label='Pred (sample)')
        for j, st in enumerate(sample_trajs[1:], start=1):
            ax3.plot(st[:, 0], st[:, 1], '-', color=cmap((j % 10) / 9.0), linewidth=1.2, alpha=0.85)
    if x_t_viz is not None:
        ax3.plot(x_t_viz[:, 0], x_t_viz[:, 1], ':', color='orange', marker='x', markersize=4, linewidth=1.5, label=f'x_t (t={diff_ti})')
    ax3.scatter([0], [0], c='blue', s=100, marker='*', label='Ego', zorder=5)
    ax3.set_xlabel('Forward (m)')
    ax3.set_ylabel('Lateral (m)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')
    bev_note = f" | +{len(sample_trajs)} sample()" if sample_trajs else ""
    ax3.set_title(f"Bird's Eye View{bev_note}{diff_title_extra}")

    fig.suptitle(f"Step {step}", fontsize=12, fontweight='bold')
    _add_caption_footer(fig, caption, pred_caption)
    fig.savefig(os.path.join(trainer.config.output_dir, f"train_step_{step:05d}.png"), dpi=90)
    plt.show()
    plt.close(fig)

    # Print captions
    if world_note:
        print(f"🌍 World:{world_note.replace(' | ', ' ')}")
    print(f"📝 GT:   {caption[:500]}...")
    print(f"🤖 Pred: {pred_caption[:500]}...")

    trainer.model.train()
