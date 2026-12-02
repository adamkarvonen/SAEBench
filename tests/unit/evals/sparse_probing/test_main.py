from pathlib import Path

import pytest
import torch

import sae_bench.evals.sparse_probing.main as sparse_probing
from sae_bench.evals.sparse_probing.eval_config import SparseProbingEvalConfig


@pytest.fixture
def collected(monkeypatch: pytest.MonkeyPatch) -> list[SparseProbingEvalConfig]:
    """Replace the model, SAE and probe training, and record each activation collection."""
    collected: list[SparseProbingEvalConfig] = []

    def fake_get_dataset_activations(
        dataset_name, config, model, llm_batch_size, layer, hook_point, device
    ):
        collected.append(config)
        generator = torch.Generator().manual_seed(config.random_seed)

        def acts(n: int) -> dict[str, torch.Tensor]:
            return {
                name: torch.randn(n, 4, 8, generator=generator) for name in ("a", "b")
            }

        return acts(config.probe_train_set_size), acts(config.probe_test_set_size)

    monkeypatch.setattr(
        sparse_probing, "get_dataset_activations", fake_get_dataset_activations
    )
    monkeypatch.setattr(
        sparse_probing.activation_collection,
        "get_sae_meaned_activations",
        lambda acts, sae, batch_size: {k: v.mean(dim=1) for k, v in acts.items()},
    )
    monkeypatch.setattr(
        sparse_probing.probe_training,
        "train_probe_on_activations",
        lambda train, test, **kwargs: (
            {},
            {k: float(v.sum()) for k, v in train.items()},
        ),
    )
    return collected


def run_dataset(tmp_path: Path, **config_kwargs) -> dict[str, float]:
    defaults = {
        "random_seed": 0,
        "probe_train_set_size": 20,
        "probe_test_set_size": 10,
        "k_values": [1],
    }
    config = SparseProbingEvalConfig(
        model_name="model", **{**defaults, **config_kwargs}
    )
    results, _ = sparse_probing.run_eval_single_dataset(
        "dataset",
        config,
        sae=None,  # type: ignore
        model=None,  # type: ignore
        layer=0,
        hook_point="hook",
        device="cpu",
        artifacts_folder=str(tmp_path),
        save_activations=True,
    )
    return results


def test_cached_activations_are_reused_for_the_same_config(
    collected: list[SparseProbingEvalConfig], tmp_path: Path
):
    first = run_dataset(tmp_path)
    second = run_dataset(tmp_path)

    assert len(collected) == 1
    assert first == second


@pytest.mark.parametrize(
    "changed",
    [
        {"random_seed": 1},
        {"probe_train_set_size": 40},
        {"probe_test_set_size": 20},
        {"context_length": 64},
        {"llm_dtype": "float32"},
    ],
)
def test_cached_activations_are_not_reused_for_a_different_config(
    collected: list[SparseProbingEvalConfig], tmp_path: Path, changed: dict
):
    run_dataset(tmp_path)
    run_dataset(tmp_path, **changed)

    assert len(collected) == 2


def test_cached_llm_results_are_not_reused_for_different_k_values(
    collected: list[SparseProbingEvalConfig], tmp_path: Path
):
    run_dataset(tmp_path)
    results = run_dataset(tmp_path, k_values=[2])

    assert "llm_top_2_test_accuracy" in results
    assert "llm_top_1_test_accuracy" not in results
