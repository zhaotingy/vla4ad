import numpy as np
import torch
import torch.nn.functional as F


def compute_ade(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """
    Average Displacement Error.

    Paper: "Mean Euclidean distance between predicted and ground truth
    trajectory points over all time steps."
    """
    # pred, gt: (batch, num_points, 3) or (num_points, 3)
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        gt = gt.unsqueeze(0)

    # Euclidean distance at each point
    distances = torch.sqrt(((pred - gt) ** 2).sum(dim=-1))  # (batch, num_points)

    # Mean over all points and batches
    ade = distances.mean().item()
    return ade


def compute_fde(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """
    Final Displacement Error.

    Paper: "Euclidean distance between the predicted final point and
    the ground truth final point."
    """
    # pred, gt: (batch, num_points, 3) or (num_points, 3)
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        gt = gt.unsqueeze(0)

    # Distance at final point
    final_dist = torch.sqrt(((pred[:, -1, :] - gt[:, -1, :]) ** 2).sum(dim=-1))

    # Mean over batches
    fde = final_dist.mean().item()
    return fde


@torch.no_grad()
def score_driving_predictions(model, dataset, seed=0):
    """Score sampled trajectories with predicted captions on the same ordered validation clips."""
    if not len(dataset):
        raise ValueError("Cannot score an empty dataset")
    errors = []
    rgb_errors = []
    with torch.random.fork_rng():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            torch.manual_seed(seed + idx)
            prediction = model.predict(sample['images'], sample['ego_state'], sample['nav_cmd_idx'])
            distances = np.linalg.norm(prediction['trajectory'] - sample['trajectory'].numpy(), axis=1)
            errors.append((distances.mean(), distances[-1]))
            if 'pred_world_latent' in prediction:
                predicted = model.decode_world_latent(prediction['pred_world_latent']).cpu()
                target = model._camera_rgb(sample['next_image'][None])
                current = model._camera_rgb(sample['images'][-1:])
                rgb_errors.append((F.l1_loss(predicted, target).item(), F.l1_loss(current, target).item()))
    ade, fde = np.mean(errors, axis=0)
    metrics = {'clips': len(errors), 'ADE (m)': ade, 'FDE (m)': fde}
    if rgb_errors:
        metrics['RGB MAE'], metrics['Copy-last RGB MAE'] = np.mean(rgb_errors, axis=0)
    return metrics
