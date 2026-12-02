from pathlib import Path

import pytest
import torch

import sae_bench.evals.scr_and_tpp.main as scr_and_tpp
from sae_bench.evals.scr_and_tpp.eval_config import ScrAndTppEvalConfig

DATASET_NAME = "LabHC/bias_in_bios_class_set1"


@pytest.fixture
def collected(monkeypatch: pytest.MonkeyPatch) -> list[ScrAndTppEvalConfig]:
    """Replace the model, SAE and probe training, and record each activation collection."""
    collected: list[ScrAndTppEvalConfig] = []

    def fake_get_dataset_activations(
        dataset_name,
        config,
        model,
        llm_batch_size,
        layer,
        hook_point,
        device,
        chosen_classes,
        column1_vals=None,
        column2_vals=None,
    ):
        collected.append(config)
        generator = torch.Generator().manual_seed(config.random_seed)

        def acts(n: int) -> dict[str, torch.Tensor]:
            return {
                name: torch.randn(n, 4, 8, generator=generator) for name in ("a", "b")
            }

        return acts(config.train_set_size), acts(config.test_set_size)

    monkeypatch.setattr(
        scr_and_tpp, "get_dataset_activations", fake_get_dataset_activations
    )
    monkeypatch.setattr(
        scr_and_tpp.probe_training,
        "train_probe_on_activations",
        lambda train, test, **kwargs: ({"probe_lr": kwargs["lr"]}, {}),
    )
    monkeypatch.setattr(
        scr_and_tpp,
        "get_probe_test_accuracy",
        lambda probes, classes, acts, batch_size, perform_scr: {
            name: float(act.sum()) for name, act in acts.items()
        },
    )
    monkeypatch.setattr(
        scr_and_tpp, "get_all_node_effects_for_one_sae", lambda *args: {}
    )
    monkeypatch.setattr(
        scr_and_tpp, "perform_feature_ablations", lambda probes, *args: probes
    )
    return collected


def run_dataset(tmp_path: Path, **config_kwargs) -> tuple[dict, dict[str, float]]:
    defaults = {
        "random_seed": 0,
        "perform_scr": False,
        "train_set_size": 20,
        "test_set_size": 10,
    }
    config = ScrAndTppEvalConfig(model_name="model", **{**defaults, **config_kwargs})
    return scr_and_tpp.run_eval_single_dataset(
        DATASET_NAME,
        config,
        sae=None,  # type: ignore
        model=None,  # type: ignore
        layer=0,
        hook_point="hook",
        device="cpu",
        artifacts_folder=str(tmp_path),
    )


def test_cached_activations_and_probes_are_reused_for_the_same_config(
    collected: list[ScrAndTppEvalConfig], tmp_path: Path
):
    first = run_dataset(tmp_path)
    second = run_dataset(tmp_path)

    assert len(collected) == 1
    assert first == second


@pytest.mark.parametrize(
    "changed",
    [
        {"random_seed": 1},
        {"train_set_size": 40},
        {"test_set_size": 20},
        {"context_length": 64},
        {"llm_dtype": "float32"},
    ],
)
def test_cached_activations_are_not_reused_for_a_different_config(
    collected: list[ScrAndTppEvalConfig], tmp_path: Path, changed: dict
):
    run_dataset(tmp_path)
    run_dataset(tmp_path, **changed)

    assert len(collected) == 2


def test_cached_probes_are_not_reused_for_different_probe_hyperparameters(
    collected: list[ScrAndTppEvalConfig], tmp_path: Path
):
    run_dataset(tmp_path, probe_lr=1e-3)
    probes, _ = run_dataset(tmp_path, probe_lr=1e-2)

    assert probes == {"probe_lr": 1e-2}
