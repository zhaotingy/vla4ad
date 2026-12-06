import torch
import torch.nn.functional as F


def trajectory_smoothing_loss(trajectory):
    velocity = trajectory[:, 1:] - trajectory[:, :-1]
    return (velocity[:, 1:] - velocity[:, :-1]).square().mean()


def caption_losses(logits, prefix_len, targets, tokenizer, debug=False):
    """Full-caption CE and CE over the lead-vehicle line before the first newline."""
    length = targets.shape[1]
    logits = logits[:, prefix_len - 1:prefix_len + length - 1, :]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    caption_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=pad_id)
    newline_id = tokenizer.encode("\n", add_special_tokens=False)[-1]
    ends = (targets == newline_id).float().argmax(dim=1)
    mask = (torch.arange(length, device=targets.device)[None, :] < ends[:, None]) & (targets != pad_id)
    assert mask.any(), "No R2 tokens found — no newline in tokenized caption"
    if debug:
        for row in range(min(targets.shape[0], 3)):
            print(f"  R2 target {row}: {tokenizer.decode(targets[row, :ends[row]])}")
    token_losses = F.cross_entropy(flat_logits, flat_targets, ignore_index=pad_id, reduction="none")
    return caption_loss, token_losses.view_as(targets)[mask].mean()
