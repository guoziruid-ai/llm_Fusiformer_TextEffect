import math


def normalized_adamw_decay(normalized_decay, learning_rate, total_steps):
    """Convert Appendix B.1 decay to PyTorch AdamW's coefficient."""
    if learning_rate <= 0 or total_steps <= 0:
        raise ValueError("Normalized weight decay requires a positive learning rate and training step count")
    # PyTorch AdamW multiplies the supplied coefficient by the scheduled learning rate.
    return normalized_decay / (math.sqrt(total_steps) * learning_rate)


def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]
