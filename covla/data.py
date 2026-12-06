import json
import os
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import CoVLAConfig


NAV_COMMANDS = ['LEFT', 'RIGHT', 'STRAIGHT']  # 3 basic commands
NAV_CMD_TO_IDX = {cmd: i for i, cmd in enumerate(NAV_COMMANDS)}

def get_nav_cmd(text: str) -> str:
    """
    Extract navigation command from caption text.
    Returns: 'LEFT', 'RIGHT', or 'STRAIGHT'

    Navigation semantics (like Google Maps):
    - LEFT/RIGHT = actual turn at intersection, exit ramp, etc.
    - STRAIGHT = continue on current road (including curves, lane follow)

    Note: "curve left/right" = following curved road = STRAIGHT (not a turn)
    """
    import re
    text_lower = text.lower()

    # LEFT: actual turns only (not curves - curves are lane following)
    # Matches: "turn left", "turning left", "left turn", "takes a left"
    if re.search(r'\bturn(?:ing|s)?\s+left|\bleft\s+turn|\btakes?\s+a\s+left', text_lower):
        return 'LEFT'

    # RIGHT: actual turns only
    if re.search(r'\bturn(?:ing|s)?\s+right|\bright\s+turn|\btakes?\s+a\s+right', text_lower):
        return 'RIGHT'

    # Default: STRAIGHT (includes curves, lane following, highway driving)
    return 'STRAIGHT'


# =============================================================================
# Ego State Normalization Constants
# =============================================================================

EGO_STATE_SCALES = {
    'vEgo': 30.0,           # Speed: 0-30 m/s → 0-1
    'aEgo': 5.0,            # Accel: -5 to 5 m/s² → -1 to 1
    'steeringAngleDeg': 500.0,  # Steering: -500 to 500° → -1 to 1
}

def normalize_ego_state(vEgo: float, aEgo: float = 0.0, steeringAngleDeg: float = 0.0) -> np.ndarray:
    """Normalize ego state values to [-1, 1] range."""
    return np.array([
        vEgo / EGO_STATE_SCALES['vEgo'],
        aEgo / EGO_STATE_SCALES['aEgo'],
        steeringAngleDeg / EGO_STATE_SCALES['steeringAngleDeg'],
    ], dtype=np.float32)

def denormalize_ego_state(ego_state: np.ndarray) -> dict:
    """Denormalize ego state array back to original units."""
    return {
        'vEgo': ego_state[0] * EGO_STATE_SCALES['vEgo'],
        'aEgo': ego_state[1] * EGO_STATE_SCALES['aEgo'],
        'steeringAngleDeg': ego_state[2] * EGO_STATE_SCALES['steeringAngleDeg'],
    }


# =============================================================================
# CoT R2 (EMMA-style: critical objects with BEV coordinates)
# =============================================================================

def format_r2_emma(lead_car: dict = None) -> str:
    """
    Format R2 (critical objects) in EMMA style. Lead car only; traffic lights skipped (add in next exp).
    EMMA: "Critical objects are on-road agents that can influence driving, with precise 3D/BEV coordinates."
    """
    parts = []
    if lead_car and lead_car.get('has_lead', False):
        x = lead_car.get('lead_x')
        y = lead_car.get('lead_y')
        if x is not None and y is not None:
            parts.append(f"vehicle at [{float(x):.1f}, {float(y):.1f}]")
        else:
            parts.append("vehicle ahead")
    if parts:
        return "Critical objects: " + "; ".join(parts)
    return "Critical objects: none"


def parse_r2_from_caption(caption: str) -> Tuple[bool, Optional[float], Optional[float]]:
    """
    Parse R2 (lead vehicle) from a caption string.
    Returns (has_lead, x, y). x,y are None if no lead or not parseable.
    """
    import re
    if not caption:
        return False, None, None
    # "Critical objects: none" or "... vehicle at [x, y] ..."
    if "Critical objects: none" in caption:
        return False, None, None
    match = re.search(r"vehicle at\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]", caption)
    if match:
        try:
            x, y = float(match.group(1)), float(match.group(2))
            return True, x, y
        except ValueError:
            return True, None, None
    if "vehicle at" in caption or "vehicle ahead" in caption:
        return True, None, None  # lead present but no coords
    return False, None, None


class CoVLADatasetPaper(Dataset):
    """
    Dataset following paper's Section 4.1 preprocessing:
    - Frames sampled at 2Hz
    - 10 trajectory points (uniformly sampled from 60)
    - Excludes frames without complete 3-second trajectory
    - Optional CoT R2 (EMMA-style): critical objects with BEV coords
    """

    def __init__(
        self,
        states_data: List[Dict],
        captions_data: List[Dict],
        image_files: List[str],
        config: CoVLAConfig,
        split: str = "train",  # "train", "val", or "test"
        lead_car_data: Optional[List[Dict]] = None,   # For CoT R2 (aligned with states_data indices)
        traffic_light_data: Optional[List[Dict]] = None,
    ):
        self.config = config
        self.split = split
        assert lead_car_data is not None, "lead_car_data required (CoT: lead car first; traffic_light_data optional for later)"

        # Data is already sampled at 2Hz (0.5s between consecutive frames)
        # sample_interval is kept for backward compatibility but should be 1 for 2Hz data
        sample_interval = 1  # Data is already at 2Hz

        # Filter and prepare samples with logging
        self.samples = []
        self.physics_mismatch_indices = []  # Store indices for debugging
        filter_counts = {
            'total_candidates': 0,
            'insufficient_history': 0,
            'cross_video_boundary': 0,
            'no_next_frame': 0,
            'incomplete_trajectory': 0,
            'absolute_too_large': 0,
            'delta_too_large': 0,
            'lateral_delta_too_large': 0,
            'physics_mismatch': 0,
            'no_imu_data': 0,
            'passed': 0,
        }

        for i in range(0, len(states_data), sample_interval):
            if i >= len(image_files):
                break

            filter_counts['total_candidates'] += 1

            # Check if we have enough history frames (at 2Hz, each index is 0.5s apart)
            # Need frames at i, i-1, i-2, ... for temporal model
            history_indices = [i - k for k in range(config.num_history_frames + 1)]
            if any(idx < 0 or idx >= len(image_files) for idx in history_indices):
                filter_counts['insufficient_history'] += 1
                continue

            # Check all frames are from the same video (same parent directory = same video ID)
            frame_paths = [image_files[idx] for idx in history_indices]
            video_dirs = [os.path.dirname(p) for p in frame_paths]
            if len(set(video_dirs)) > 1:
                filter_counts['cross_video_boundary'] += 1
                continue

            next_image_path = None
            if config.use_world_model:
                next_idx = i + config.world_frame_offset
                if next_idx >= len(image_files):
                    filter_counts['no_next_frame'] += 1
                    continue
                if os.path.dirname(image_files[next_idx]) != video_dirs[0]:
                    filter_counts['no_next_frame'] += 1
                    continue
                next_image_path = image_files[next_idx]

            state = states_data[i]
            trajectory = state.get('trajectory', [])

            # Paper: "excluding those lacking complete trajectory data for subsequent 3 seconds"
            if len(trajectory) < 60:
                filter_counts['incomplete_trajectory'] += 1
                continue

            # Uniformly sample 10 points from 60 (paper specification)
            traj_indices = np.linspace(0, 59, config.trajectory_points, dtype=int)
            sampled_trajectory = [trajectory[j] for j in traj_indices]

            # Filter corrupted trajectories
            traj_array = np.array(sampled_trajectory)

            # Check 1: Absolute values (should be <200m in 3s horizon)
            if np.any(np.abs(traj_array) > 200):
                filter_counts['absolute_too_large'] += 1
                continue

            # Check 2: Delta between consecutive points
            deltas = np.diff(traj_array, axis=0)  # (9, 3)
            if np.any(np.abs(deltas) > 20):  # 20m per interval = ~67 m/s = 240 km/h
                filter_counts['delta_too_large'] += 1
                continue

            # Check 3: Lateral (y) delta - cars can't move sideways fast
            if np.any(np.abs(deltas[:, 1]) > 5):  # Max 5m lateral per interval
                filter_counts['lateral_delta_too_large'] += 1
                continue

            # Check 4: Physics-based trajectory validation using IMU yaw rate
            final_x = traj_array[-1, 0]  # Actual forward distance (meters)
            final_y = traj_array[-1, 1]  # Actual lateral distance (meters, signed)

            # Note: final_x can be negative for sharp turns (U-turn, 90° turn)
            # The physics simulation will validate if the trajectory matches sensor data
            angular_vel = state.get('angular_velocities_calib', None)
            trajectory_physics = None  # Simulated trajectory from physics model

            if angular_vel is not None and len(angular_vel) >= 3:
                raw_speed = state['vEgo']  # m/s
                raw_accel = state.get('aEgo', 0.0)  # m/s²
                # Yaw rate from IMU: [2] = rotation around vertical axis
                # In standard coords: negative yaw_rate = turning right (clockwise from above)
                # Our Y+ = right, so we negate to get correct lateral direction
                yaw_rate = -angular_vel[2]

                # Simulate trajectory over 3 seconds, sample 10 points to match GT
                dt = 0.1
                sim_x, sim_y, sim_heading = 0.0, 0.0, 0.0
                sim_v = raw_speed
                sim_points = []
                sim_1s = None  # Position at 1 second for validation

                for step in range(30):  # 30 steps × 0.1s = 3s
                    sim_v = max(0, sim_v + raw_accel * dt)
                    sim_heading += yaw_rate * dt
                    sim_x += sim_v * np.cos(sim_heading) * dt
                    sim_y += sim_v * np.sin(sim_heading) * dt

                    # Save position at 1 second (step 10)
                    if step == 9:
                        sim_1s = (sim_x, sim_y)

                    # Sample at same intervals as GT (every 3rd step for 10 points)
                    if (step + 1) % 3 == 0:
                        sim_points.append([sim_x, sim_y, 0.0])  # z=0 for ground plane

                trajectory_physics = sim_points  # 10 points [(x, y, z), ...]

                # Compare at 1 second (more reliable than 3s where errors accumulate)
                # GT point 3 ≈ 1 second (10 points over 3s, so point 3 = 0.9s)
                gt_1s = traj_array[3]  # (x, y, z) at ~1 second

                # Tolerance: min 3m base + 50% of distance (relaxed)
                dist_1s = np.sqrt(sim_1s[0]**2 + sim_1s[1]**2) if sim_1s else 0
                tolerance = max(3.0, dist_1s * 0.5)

                error_1s = np.sqrt((gt_1s[0] - sim_1s[0])**2 + (gt_1s[1] - sim_1s[1])**2) if sim_1s else 0
                gt_dist_1s = np.sqrt(gt_1s[0]**2 + gt_1s[1]**2)

                if error_1s > tolerance and gt_dist_1s > 2:  # Only check if moved >2m in 1s
                    filter_counts['physics_mismatch'] += 1
                    self.physics_mismatch_indices.append(i)
                    continue
            else:
                filter_counts['no_imu_data'] += 1

            # Get caption
            caption_idx = min(i // sample_interval, len(captions_data) - 1)
            caption = captions_data[caption_idx] if captions_data else {}
            caption_text = caption.get('rich_caption', caption.get('plain_caption', ''))

            # CoT R2 (EMMA-style): R2 first, then caption. Lead car only; traffic lights skipped (add in next exp).
            assert i < len(lead_car_data), f"lead_car_data index {i} >= len {len(lead_car_data)}"
            lead_car = lead_car_data[i]
            r2_text = format_r2_emma(lead_car)
            full_caption = f"{r2_text}\n{caption_text}"

            # Get speed (required field - called 'vEgo' in dataset)
            if 'vEgo' not in state:
                raise KeyError(f"'vEgo' not found in state at index {i}. Available keys: {list(state.keys())}")

            # Extended ego state: [vEgo, aEgo, steeringAngleDeg] normalized
            ego_state = normalize_ego_state(
                state['vEgo'],
                state.get('aEgo', 0.0),
                state.get('steeringAngleDeg', 0.0),
            )

            # Extract navigation command from caption
            nav_cmd = get_nav_cmd(caption_text)

            filter_counts['passed'] += 1

            # Collect frame paths (oldest to newest): [t-2, t-1, t]
            image_paths = [
                image_files[i - k]
                for k in range(config.num_history_frames, -1, -1)  # 2, 1, 0
            ]

            self.samples.append({
                'image_paths': image_paths,  # All frames: [oldest, ..., current]
                'next_image_path': next_image_path,
                'trajectory': sampled_trajectory,
                'trajectory_physics': trajectory_physics,  # Simulated from IMU (10 points or None)
                'caption': full_caption,
                'ego_state': ego_state,  # [vEgo/30, aEgo/5, steering/500] normalized
                'nav_cmd': nav_cmd,  # 'LEFT', 'RIGHT', or 'STRAIGHT'
                'extrinsic_matrix': state['extrinsic_matrix'],
                'intrinsic_matrix': state['intrinsic_matrix'],
            })

        # Print filter summary
        total = filter_counts['total_candidates']
        passed = filter_counts['passed']
        filtered = total - passed
        print(f"\n📊 Data filtering summary:")
        print(f"   Total candidates: {total}")
        print(f"   ├─ Insufficient history: {filter_counts['insufficient_history']}")
        print(f"   ├─ Cross video boundary: {filter_counts['cross_video_boundary']}")
        if self.config.use_world_model:
            print(f"   ├─ No next frame: {filter_counts['no_next_frame']}")
        print(f"   ├─ Incomplete trajectory: {filter_counts['incomplete_trajectory']}")
        print(f"   ├─ Absolute value >200m: {filter_counts['absolute_too_large']}")
        print(f"   ├─ Delta >20m: {filter_counts['delta_too_large']}")
        print(f"   ├─ Lateral delta >5m: {filter_counts['lateral_delta_too_large']}")
        print(f"   ├─ Physics mismatch: {filter_counts['physics_mismatch']}")
        print(f"   └─ No IMU data (kept): {filter_counts['no_imu_data']}")
        print(f"   ✓ Passed: {passed} ({100*passed/total:.1f}%)")
        print(f"   ✗ Filtered: {filtered} ({100*filtered/total:.1f}%)")
        num_frames = config.num_history_frames + 1
        if config.visual_backbone == "shared_vae":
            tokens_per_frame = (config.image_size // 8) ** 2
        else:
            tokens_per_frame = 50 if 'base' in config.vision_encoder else 257
        print(f"   📹 Temporal: {num_frames} frames/sample ({num_frames} × {tokens_per_frame} = {num_frames * tokens_per_frame} tokens)")
        print(f"   📝 CoT R2 (EMMA-style): R2 then caption")

        # Subsample to cover more videos with less compute
        if config.sample_stride > 1:
            original_count = len(self.samples)
            self.samples = self.samples[::config.sample_stride]
            print(f"   📉 Subsampled: {original_count} → {len(self.samples)} (stride={config.sample_stride})")

        # Split data (80/20 train/val)
        n = len(self.samples)
        train_end = int(n * config.train_ratio)
        val_end = train_end + int(n * config.val_ratio)

        if split == "train":
            self.samples = self.samples[:train_end]
        elif split == "val":
            self.samples = self.samples[train_end:val_end]
        else:  # test
            self.samples = self.samples[val_end:]

        resize = transforms.Resize((config.image_size, config.image_size))
        to_tensor = transforms.ToTensor()
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        clean_transform = transforms.Compose([resize, to_tensor, normalize])
        self.transform = clean_transform
        if split == "train" and config.augment_image:
            jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
            self.transform = transforms.Compose([resize, jitter, to_tensor, normalize])
        # The RGB prediction target is the actual next frame, including its original colors.
        self.next_transform = clean_transform if config.world_target_type == "vae_latent" else self.transform
        print(f"✓ {split.upper()} set: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        # Load all frames (oldest to newest): [t-2, t-1, t]
        images = []
        for img_path in sample['image_paths']:
            try:
                img = Image.open(img_path).convert('RGB')
                img = self.transform(img)
            except Exception:
                img = torch.zeros(3, self.config.image_size, self.config.image_size)
            images.append(img)

        # Stack: (num_frames, C, H, W) - oldest to newest
        images = torch.stack(images, dim=0)

        # Trajectory: (10, 3)
        trajectory = torch.tensor(sample['trajectory'], dtype=torch.float32)

        # Ego state: [vEgo/30, aEgo/5, steering/500] normalized
        ego_state = torch.tensor(sample['ego_state'], dtype=torch.float32)

        # Data augmentation (training only)
        if self.split == "train":
            # Trajectory noise (small Gaussian, ~5cm std)
            if self.config.augment_trajectory:
                trajectory = trajectory + torch.randn_like(trajectory) * self.config.trajectory_noise_std

            # Ego state noise (relative, ~2%)
            if self.config.augment_ego_state:
                ego_state = ego_state * (1 + torch.randn_like(ego_state) * self.config.ego_state_noise_std)
        # Navigation command as index (tensor for DataLoader)
        nav_cmd = sample.get('nav_cmd', 'STRAIGHT')
        nav_cmd_idx = torch.tensor(NAV_CMD_TO_IDX.get(nav_cmd, NAV_CMD_TO_IDX['STRAIGHT']), dtype=torch.long)

        # Physics-based simulated trajectory (for visualization/debugging)
        traj_physics = sample.get('trajectory_physics')
        if traj_physics is not None:
            traj_physics = torch.tensor(traj_physics, dtype=torch.float32)  # (10, 3)

        out = {
            'images': images,  # (num_frames, C, H, W) - all frames [t-2, t-1, t]
            'trajectory': trajectory,
            'trajectory_physics': traj_physics,  # (10, 3) or None - simulated from IMU
            'caption': sample['caption'],
            'ego_state': ego_state,  # (3,) [vEgo/30, aEgo/5, steering/500] normalized
            'nav_cmd': nav_cmd,  # string: 'LEFT', 'RIGHT', 'STRAIGHT'
            'nav_cmd_idx': nav_cmd_idx,  # tensor: 0, 1, or 2
            'extrinsic_matrix': sample.get('extrinsic_matrix'),
            'intrinsic_matrix': sample.get('intrinsic_matrix'),
            'image_paths': sample['image_paths'],  # All frame paths [t-2, t-1, t] for visualization
        }
        if sample.get('next_image_path'):
            out['next_image_path'] = sample['next_image_path']
            try:
                nimg = Image.open(sample['next_image_path']).convert('RGB')
                out['next_image'] = self.next_transform(nimg)
            except Exception:
                out['next_image'] = torch.zeros(3, self.config.image_size, self.config.image_size)
        elif self.config.use_world_model:
            raise RuntimeError(f"sample {idx} missing next_image_path with use_world_model=True")
        return out


def _download_dataset_file(root, repo_id, filename):
    """Copy a Hub file into the dataset only after the download is complete."""
    from huggingface_hub import hf_hub_download

    destination = root / filename
    if not destination.is_file():
        source = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temp:
            staged = Path(temp) / destination.name
            shutil.copyfile(source, staged)
            staged.replace(destination)
    return destination


def load_video_ids(data_dir, repo_id):
    """Read video IDs in metadata order, downloading the manifest on first use."""
    metadata = _download_dataset_file(Path(data_dir), repo_id, "metadata.jsonl")
    with metadata.open() as stream:
        return [json.loads(line)["video_id"] for line in stream if line.strip()]


def prepare_annotation_archive(data_dir, repo_id, name):
    """Prepare one CoVLA annotation folder using the notebook's existing cache marker."""
    root = Path(data_dir)
    folder = root / name
    marker = folder / ".extracted"
    cached_message = f"Using cached {name} annotations in {folder}"
    if marker.is_file():
        print(cached_message, flush=True)
        return

    from filelock import FileLock
    from huggingface_hub import hf_hub_download

    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / f".{name}.lock")):
        if marker.is_file():
            print(cached_message, flush=True)
            return
        filename = f"{name}.tar.gz"
        print(f"Preparing {filename} …", flush=True)
        archive = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(root, filter="data")
        marker.touch()
        print(f"Extracted {filename} to {folder}", flush=True)


def _frame_annotations(path):
    """Read CoVLA JSONL, where each line maps a frame number to its annotation."""
    if not path.is_file():
        return []
    rows = []
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = next(iter(record), None) if isinstance(record, dict) else None
            if key is None or not key.isdigit():
                raise ValueError(f"{path}:{number}: expected an annotation keyed by frame number")
            rows.append(record[key])
    return rows


def load_annotations(data_dir, video_ids, fps=2):
    """Load annotations in the same video order and at the same stride as the notebooks."""
    if fps <= 0 or 20 % fps:
        raise ValueError("Annotation FPS must divide the original 20 Hz")
    root = Path(data_dir)
    states, captions, leads, lights, loaded = [], [], [], [], []
    for video in video_ids:
        filename = f"{video}.jsonl"
        frames = _frame_annotations(root / "states" / filename)
        if not frames:
            continue
        states.extend(frames)
        captions.extend(_frame_annotations(root / "captions" / filename))
        while len(captions) < len(states):
            captions.append(captions[-1] if captions else {})
        lead = _frame_annotations(root / "front_car" / filename)
        light = _frame_annotations(root / "traffic_lights" / filename)
        leads.extend((lead + [{}] * max(0, len(frames) - len(lead)))[:len(frames)])
        lights.extend((light[i] or []) if i < len(light) else [] for i in range(len(frames)))
        loaded.append(video)
    stride = 20 // fps
    return states[::stride], captions[:len(states):stride], leads[::stride], lights[::stride], loaded


def collect_image_files(frames_dir, video_ids):
    files = []
    for video in video_ids:
        folder = Path(frames_dir) / video
        if folder.is_dir():
            files.extend(str(p) for p in sorted(folder.iterdir()) if p.suffix in (".jpg", ".png", ".jpeg"))
    return files


def _has_camera_frames(folder):
    return folder.is_dir() and any(p.suffix in (".png", ".jpg", ".jpeg") for p in folder.iterdir())


def download_videos_for_extraction(data_dir, repo_id, video_ids):
    """Fetch selected MP4s only when their extracted frames are missing."""
    root = Path(data_dir)
    for video_id in video_ids:
        if not _has_camera_frames(root / "frames" / video_id):
            _download_dataset_file(root, repo_id, f"videos/{video_id}.mp4")


def extract_video_frames(data_dir, video_ids, fps=2, delete_after=False):
    """Prepare all selected videos before pairing frames with their annotations."""
    for video_id in video_ids:
        _, ok = extract_frames_from_video(data_dir, video_id, fps=fps, delete_after=delete_after)
        if not ok:
            raise OSError(f"Could not extract camera frames for {video_id} in {data_dir}")


def extract_frames_from_video(data_dir, video_id, fps=2, delete_after=False):
    """Extract camera images with their original frame numbers. Return (folder, success)."""
    import cv2
    root = Path(data_dir)
    video = root / "videos" / f"{video_id}.mp4"
    output = root / "frames" / video_id
    if fps <= 0:
        raise ValueError("Frame extraction FPS must be positive")
    if _has_camera_frames(output):
        if delete_after:
            video.unlink(missing_ok=True)
        return str(output), True
    if not video.exists():
        return None, False

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        frames = Path(staging) / "frames"
        frames.mkdir()
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():
                return None, False
            interval = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 20) / fps))
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % interval == 0:
                    if not cv2.imwrite(str(frames / f"{index:04d}.png"), frame):
                        raise OSError(f"Could not save frame {index} of {video}")
                index += 1
        finally:
            cap.release()
        if not index:
            return str(output), False
        frames.replace(output)
    if delete_after:
        video.unlink(missing_ok=True)
    return str(output), True
