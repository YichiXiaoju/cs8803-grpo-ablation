"""Treatment definitions for the 1B ablation arms (single source of truth).

Each arm fixes loss_type, scale_rewards and dynamic_sampling, plus optional DAPO
fields. Multi-update arms (E4C, E4, E6, E8) must leave the policy that sampled a
rollout before the last update on it, or the importance ratio is exactly 1 and clipping
can never fire. Two schedules do that:
  * num_iterations=K: the same rollout is trained on K times (TRL's reuse);
  * groups_per_rollout=M: M prompts are sampled at once and spent over M optimizer
    steps, each completion used once (DAPO's mini-batch schedule). With Dynamic Sampling
    the M groups are the informative ones, refilled as in DAPO.
"""

BASE_KEYS = ("experiment", "loss_type", "scale_rewards", "dynamic_sampling")
OPTIONAL_KEYS = ("epsilon_high", "num_iterations", "overlong_filtering", "overlong_penalty", "learning_rate",
                 "max_completion_length", "groups_per_rollout", "tail_mask", "overlong_gate")
# Single-change checks on top of E0 for the lock-in analysis:
#   overlong_penalty: DAPO's soft overlong penalty alone (E8 combines it with four other changes);
#   tail_mask: no gradient on completion tokens after the first final answer, except the one token
#   right after it, where the policy decides to stop or continue. The reward is unchanged.
#   overlong_gate: with overlong_penalty, a group whose answers are all right or all wrong gets no
#   gradient, so the penalty acts only within groups that also carry a correctness signal (as when
#   Dynamic Sampling drops such groups in E8). Without it, the penalty alone collapses E0 to
#   answers of a few tokens.
E0_CHECKS = {"overlong_penalty", "tail_mask", "overlong_gate"}
MULTI_UPDATE = ("E4C", "E4", "E6", "E8")
MINI_BATCH = MULTI_UPDATE  # every multi-update arm may use the mini-batch schedule

# arm -> (loss_type, scale_rewards, dynamic_sampling, required optional fields)
SETTINGS = {
    "E0": ("grpo", "group", False, {}),
    "E1": ("dr_grpo", "group", False, {}),
    "E2": ("grpo", "none", False, {}),
    "E3": ("dr_grpo", "none", False, {}),
    "E5": ("grpo", "group", True, {}),
    "E7": ("dapo", "group", False, {}),
    "E4C": ("grpo", "group", False, {"epsilon_high": 0.20}),  # control for E4: same update schedule
    "E4": ("grpo", "group", False, {"epsilon_high": 0.28}),
    "E6": ("grpo", "group", True, {"epsilon_high": 0.28}),
    "E8": ("dapo", "group", True, {
        "epsilon_high": 0.28, "overlong_filtering": True, "overlong_penalty": True,
    }),
}


def validate_treatment(overrides: dict) -> dict:
    """Check a treatment config against SETTINGS and return it with defaults filled in."""
    name = overrides.get("experiment")
    if name not in SETTINGS:
        raise ValueError(f"Unknown experiment {name!r}")
    keys = set(overrides)
    if not set(BASE_KEYS) <= keys or not keys <= set(BASE_KEYS) | set(OPTIONAL_KEYS):
        raise ValueError("An ablation config may change only the declared treatment fields.")
    loss, scale, dynamic, extra = SETTINGS[name]
    if (overrides["loss_type"], overrides["scale_rewards"], overrides["dynamic_sampling"]) != (loss, scale, dynamic):
        raise ValueError(f"Config does not implement {name}.")
    for key, value in extra.items():
        if overrides.get(key) != value:
            raise ValueError(f"{name} requires {key}={value!r}.")
    tunable = {"num_iterations", "learning_rate", "max_completion_length", "groups_per_rollout"} | E0_CHECKS
    if name != "E0" and (keys & E0_CHECKS) - set(extra):
        raise ValueError(f"{sorted((keys & E0_CHECKS) - set(extra))} are single-change checks on E0 only")
    for key in keys & E0_CHECKS - set(extra):
        if overrides[key] is not True:
            raise ValueError(f"{key} must be true when given")
    if "overlong_gate" in keys and "overlong_penalty" not in keys:
        raise ValueError("overlong_gate only applies with overlong_penalty")
    if keys - set(BASE_KEYS) - set(extra) - tunable:
        raise ValueError(f"{name} does not accept these fields: {sorted(keys - set(BASE_KEYS) - set(extra) - tunable)}")
    iterations = overrides.get("num_iterations", 1)
    groups = overrides.get("groups_per_rollout", 1)
    if "groups_per_rollout" in overrides:
        if name not in MINI_BATCH:
            raise ValueError(f"{name} does not support groups_per_rollout")
        if isinstance(groups, bool) or not isinstance(groups, int) or not 2 <= groups <= 64:
            raise ValueError("groups_per_rollout must be an integer in [2, 64]")
        if "num_iterations" in overrides:
            raise ValueError("Use either num_iterations (reuse) or groups_per_rollout (mini-batches), not both")
    elif name in MULTI_UPDATE and (not isinstance(iterations, int) or iterations < 2):
        raise ValueError(f"{name} requires num_iterations >= 2 or groups_per_rollout >= 2")
    if name not in MULTI_UPDATE and "num_iterations" in overrides:
        raise ValueError(f"{name} uses one update per rollout; remove num_iterations")
    # Multi-update arms may lower the peak LR so K reused updates do not multiply the
    # per-rollout step size (the K=4, LR=1e-6 runs of E4C/E4 diverged).
    lr = overrides.get("learning_rate")
    if lr is not None:
        if name not in MULTI_UPDATE:
            raise ValueError(f"{name} uses the E0 learning rate; remove learning_rate")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not 0 < lr <= 1e-6:
            raise ValueError("learning_rate must be in (0, 1e-6], the E0 peak")
    # Sensitivity runs may raise the shared 192-token cap; the token budget stays the same.
    cap = overrides.get("max_completion_length")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 192):
        raise ValueError("max_completion_length must be an integer >= 192")
    return {
        "epsilon_high": overrides.get("epsilon_high"),
        "num_iterations": iterations,
        "overlong_filtering": bool(overrides.get("overlong_filtering", False)),
        "overlong_penalty": bool(overrides.get("overlong_penalty", False)),
        "learning_rate": None if lr is None else float(lr),
        "max_completion_length": cap,
        "groups_per_rollout": groups,
        "tail_mask": bool(overrides.get("tail_mask", False)),
        "overlong_gate": bool(overrides.get("overlong_gate", False)),
    }
