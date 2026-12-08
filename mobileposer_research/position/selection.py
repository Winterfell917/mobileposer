"""Explicit checkpoint-selection contract for validation and train-all refits."""


def selection_policy(cfg):
    policy = cfg.get("train", {}).get("selection", "best_joint_acc")
    if policy not in ("best_joint_acc", "fixed_epochs"):
        raise ValueError(f"Unknown train.selection: {policy}")
    if policy == "fixed_epochs" and not cfg["train"].get("epoch_selection_source"):
        raise ValueError("fixed_epochs requires epoch_selection_source fixed before test evaluation")
    if cfg.get("template_only") or int(cfg.get("train", {}).get("epochs", 1)) <= 0:
        raise ValueError("Training requires a resolved non-template config with positive epochs")
    return policy


def check_selection_split(cfg, n_train, n_val):
    policy = selection_policy(cfg)
    if n_train <= 0:
        raise ValueError("Training split must not be empty")
    if policy == "fixed_epochs" and n_val != 0:
        raise ValueError("Train-all fixed_epochs refit must have no validation samples")
    if policy == "best_joint_acc" and n_val <= 0:
        raise ValueError("best_joint_acc requires nonempty validation samples")
    return policy
