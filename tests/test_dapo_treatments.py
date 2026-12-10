import pytest

from grpo_ablation.treatments import MULTI_UPDATE, SETTINGS, validate_treatment


def cfg(name, **extra):
    loss, scale, dynamic, required = SETTINGS[name]
    out = {"experiment": name, "loss_type": loss, "scale_rewards": scale, "dynamic_sampling": dynamic, **required}
    if name in MULTI_UPDATE:
        out["num_iterations"] = 4
    out.update(extra)
    return out


@pytest.mark.parametrize("name", list(SETTINGS))
def test_every_arm_validates(name):
    t = validate_treatment(cfg(name))
    assert t["num_iterations"] == (4 if name in MULTI_UPDATE else 1)


def test_original_arms_unchanged():
    assert validate_treatment({"experiment": "E5", "loss_type": "grpo", "scale_rewards": "group",
                               "dynamic_sampling": True}) == {
        "epsilon_high": None, "num_iterations": 1, "overlong_filtering": False, "overlong_penalty": False,
        "learning_rate": None, "max_completion_length": None, "groups_per_rollout": 1, "tail_mask": False, "overlong_gate": False}


def test_e4_pair_differs_only_in_epsilon_high():
    a, b = cfg("E4C"), cfg("E4")
    assert {k for k in a if a[k] != b[k]} == {"experiment", "epsilon_high"}


def test_multi_update_arms_need_iterations():
    bad = cfg("E4"); bad["num_iterations"] = 1
    with pytest.raises(ValueError):
        validate_treatment(bad)
    missing = cfg("E4"); del missing["num_iterations"]
    with pytest.raises(ValueError):
        validate_treatment(missing)


def test_single_update_arms_reject_iterations():
    with pytest.raises(ValueError):
        validate_treatment(cfg("E7", num_iterations=2))


def test_wrong_treatment_rejected():
    with pytest.raises(ValueError):
        validate_treatment(cfg("E7", loss_type="grpo"))
    with pytest.raises(ValueError):
        validate_treatment(cfg("E4", epsilon_high=0.2))
    with pytest.raises(ValueError):
        validate_treatment(cfg("E7", overlong_filtering=True))
    with pytest.raises(ValueError):
        validate_treatment({"experiment": "E9"})


def test_multi_update_arms_accept_lower_learning_rate():
    assert validate_treatment(cfg("E4", num_iterations=2, learning_rate=5e-7))["learning_rate"] == 5e-7
    for bad in (0, 2e-6, True, "5e-7"):
        with pytest.raises(ValueError):
            validate_treatment(cfg("E4", learning_rate=bad))
    with pytest.raises(ValueError):
        validate_treatment(cfg("E5", learning_rate=5e-7))


@pytest.mark.parametrize("pair", [("E4C-K2", "E4C"), ("E4-K2", "E4"), ("E6-K2", "E6"), ("E8-K2", "E8")])
def test_k2_configs_validate(pair):
    from pathlib import Path
    import yaml
    path = Path(__file__).resolve().parents[1] / f"configs/ice_olmo_1b_{pair[0]}.yaml"
    conf = yaml.safe_load(path.read_text())
    assert conf["experiment"] == pair[1]
    t = validate_treatment(conf)
    assert (t["num_iterations"], t["learning_rate"]) == (2, 5e-7)


def test_k2_pair_differs_only_in_epsilon_high():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1] / "configs"
    a, b = (yaml.safe_load((root / f"ice_olmo_1b_{n}-K2.yaml").read_text()) for n in ("E4C", "E4"))
    assert {k for k in a if a[k] != b[k]} == {"experiment", "epsilon_high"}


@pytest.mark.parametrize("arm", ["E0", "E7"])
def test_l512_configs_change_only_the_cap(arm):
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1] / "configs"
    base = yaml.safe_load((root / f"ice_olmo_1b_{arm}.yaml").read_text())
    long = yaml.safe_load((root / f"ice_olmo_1b_{arm}-L512.yaml").read_text())
    assert {k: v for k, v in long.items() if k != "max_completion_length"} == base
    assert validate_treatment(long)["max_completion_length"] == 512
    with pytest.raises(ValueError):
        validate_treatment({**base, "max_completion_length": 100})


def test_l512_eval_config_changes_only_the_cap():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1] / "configs"
    a = yaml.safe_load((root / "ice_olmo_grpo.yaml").read_text())
    b = yaml.safe_load((root / "ice_olmo_grpo_L512.yaml").read_text())
    assert {k for k in a if a[k] != b[k]} == {"max_completion_length"} and b["max_completion_length"] == 512


def _mini_batch(name, **extra):
    c = cfg(name, **extra)
    c.pop("num_iterations")
    return c


@pytest.mark.parametrize("name", ["E4C", "E4"])
def test_mini_batch_schedule_replaces_reuse(name):
    out = validate_treatment(_mini_batch(name, groups_per_rollout=16))
    assert out["groups_per_rollout"] == 16 and out["num_iterations"] == 1
    assert validate_treatment(cfg(name))["groups_per_rollout"] == 1
    with pytest.raises(ValueError, match="not both"):
        validate_treatment(cfg(name, groups_per_rollout=16))
    for bad in (1, 65, True, 2.0):
        with pytest.raises(ValueError):
            validate_treatment(_mini_batch(name, groups_per_rollout=bad))
    with pytest.raises(ValueError, match="num_iterations >= 2 or groups_per_rollout"):
        validate_treatment(_mini_batch(name))


@pytest.mark.parametrize("name", ["E0", "E1", "E2", "E3", "E5", "E7"])
def test_mini_batch_schedule_only_for_multi_update_arms(name):
    c = cfg(name, groups_per_rollout=16)
    c.pop("num_iterations", None)
    with pytest.raises(ValueError):
        validate_treatment(c)


def test_mb16_pair_differs_only_in_epsilon_high():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1] / "configs"
    a, b = (yaml.safe_load((root / f"ice_olmo_1b_{n}-MB16.yaml").read_text()) for n in ("E4C", "E4"))
    assert {k for k in a if a[k] != b[k]} == {"experiment", "epsilon_high"}
    for c in (a, b):
        t = validate_treatment(c)
        assert t["groups_per_rollout"] == 16 and t["num_iterations"] == 1 and t["learning_rate"] is None


@pytest.mark.parametrize("arm", ["E6", "E8"])
def test_mb16_dynamic_sampling_configs_match_their_k2_versions(arm):
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1] / "configs"
    mb = yaml.safe_load((root / f"ice_olmo_1b_{arm}-MB16.yaml").read_text())
    k2 = yaml.safe_load((root / f"ice_olmo_1b_{arm}-K2.yaml").read_text())
    assert {k for k in set(mb) | set(k2) if mb.get(k) != k2.get(k)} == {
        "groups_per_rollout", "num_iterations", "learning_rate"}
    t = validate_treatment(mb)
    assert t["groups_per_rollout"] == 16 and t["num_iterations"] == 1 and t["learning_rate"] is None


@pytest.mark.parametrize("arm,key", [("E0-OP", "overlong_penalty"), ("E0-TM", "tail_mask")])
def test_lock_in_checks_change_one_thing_on_e0(arm, key):
    from pathlib import Path
    import yaml
    c = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / f"ice_olmo_1b_{arm}.yaml").read_text())
    assert {k for k in c if k not in ("experiment", "loss_type", "scale_rewards", "dynamic_sampling")} == {key}
    t = validate_treatment(c)
    assert t[key] is True and t["num_iterations"] == 1 and t["learning_rate"] is None
    with pytest.raises(ValueError, match="E0 only"):
        validate_treatment(cfg("E5", **{key: True}))
    with pytest.raises(ValueError, match="must be true"):
        validate_treatment(cfg("E0", **{key: False}))


def test_overlong_gate_needs_the_penalty():
    from pathlib import Path
    import yaml
    c = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "ice_olmo_1b_E0-OPG.yaml").read_text())
    t = validate_treatment(c)
    assert t["overlong_penalty"] and t["overlong_gate"] and not t["tail_mask"]
    with pytest.raises(ValueError, match="only applies with overlong_penalty"):
        validate_treatment(cfg("E0", overlong_gate=True))
    with pytest.raises(ValueError, match="E0 only"):
        validate_treatment(cfg("E5", overlong_penalty=True, overlong_gate=True))
