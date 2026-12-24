from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import torch
from sae_lens import SAE
from transformer_lens import HookedTransformer

from sae_bench.evals.autointerp.eval_config import AutoInterpEvalConfig
from sae_bench.evals.autointerp.main import AutoInterp, run_eval_single_sae


def test_run_eval_single_sae_saves_tokens_to_artifacts_folder(
    gpt2_l4_sae: SAE,
    gpt2_model: HookedTransformer,
    gpt2_l4_sae_sparsity: torch.Tensor,
    tmp_path: Path,
):
    artifacts_folder = tmp_path / "artifacts"

    config = AutoInterpEvalConfig(
        model_name="gpt2",
        dataset_name="roneneldan/TinyStories",
        n_latents=2,
        total_tokens=255,
        llm_context_size=128,
    )
    with patch("sae_bench.evals.autointerp.main.AutoInterp.run", return_value={}):
        run_eval_single_sae(
            config=config,
            sae=gpt2_l4_sae,
            model=gpt2_model,
            device="cpu",
            artifacts_folder=str(artifacts_folder),
            api_key="fake_api_key",
            sae_sparsity=gpt2_l4_sae_sparsity,
        )

    assert (
        artifacts_folder / "gpt2_roneneldan_TinyStories_255_tokens_128_ctx.pt"
    ).exists()
    tokenized_dataset = torch.load(
        artifacts_folder / "gpt2_roneneldan_TinyStories_255_tokens_128_ctx.pt"
    )
    assert tokenized_dataset.shape == (2, 128)


def test_gather_data_labels_random_examples_by_whether_the_latent_is_active():
    torch.manual_seed(0)
    # Every token id is unique, so an example's tokens give its position in acts
    tokens = torch.arange(50 * 64).reshape(50, 64)
    acts = torch.rand(50, 64, 1) * (torch.rand(50, 64, 1) < 0.05)
    config = AutoInterpEvalConfig(n_latents=None, override_latents=[0])

    with patch(
        "sae_bench.evals.autointerp.main.activation_collection.collect_sae_activations",
        return_value=acts,
    ):
        _, scoring_examples = AutoInterp(
            cfg=config,
            model=MagicMock(),
            sae=MagicMock(),
            tokenized_dataset=tokens,
            sparsity=torch.ones(1),
            device="cpu",
            api_key="fake_api_key",
        ).gather_data()

    assert len(scoring_examples[0]) == config.n_ex_for_scoring
    for example in scoring_examples[0]:
        true_acts = acts.flatten()[example.toks]
        assert example.is_active == (true_acts > example.act_threshold).any().item()


def test_run_eval_single_sae_saves_handles_slash_in_model_name(
    gpt2_l4_sae: SAE,
    gpt2_model: HookedTransformer,
    gpt2_l4_sae_sparsity: torch.Tensor,
    tmp_path: Path,
):
    artifacts_folder = tmp_path / "artifacts"

    config = AutoInterpEvalConfig(
        model_name="openai/gpt2",
        dataset_name="roneneldan/TinyStories",
        n_latents=2,
        total_tokens=255,
        llm_context_size=128,
    )
    with patch("sae_bench.evals.autointerp.main.AutoInterp.run", return_value={}):
        run_eval_single_sae(
            config=config,
            sae=gpt2_l4_sae,
            model=gpt2_model,
            device="cpu",
            artifacts_folder=str(artifacts_folder),
            api_key="fake_api_key",
            sae_sparsity=gpt2_l4_sae_sparsity,
        )

    assert (
        artifacts_folder / "openai_gpt2_roneneldan_TinyStories_255_tokens_128_ctx.pt"
    ).exists()


def test_run_eval_single_sae_does_not_reuse_tokens_from_another_dataset(
    tmp_path: Path,
):
    artifacts_folder = tmp_path / "artifacts"
    tokens_by_dataset = {
        "dataset/a": torch.zeros(2, 4, dtype=torch.long),
        "dataset/b": torch.ones(2, 4, dtype=torch.long),
    }
    used_tokens = []

    def fake_load_and_tokenize_dataset(dataset_name, *_args, **_kwargs):
        return tokens_by_dataset[dataset_name].clone()

    def fake_autointerp(*_args, tokenized_dataset, **_kwargs):
        used_tokens.append(tokenized_dataset.clone())
        return MagicMock(run=AsyncMock(return_value={}))

    with (
        patch(
            "sae_bench.evals.autointerp.main.dataset_utils.load_and_tokenize_dataset",
            side_effect=fake_load_and_tokenize_dataset,
        ),
        patch(
            "sae_bench.evals.autointerp.main.AutoInterp",
            side_effect=fake_autointerp,
        ),
    ):
        for dataset_name in tokens_by_dataset:
            config = AutoInterpEvalConfig(
                model_name="gpt2",
                dataset_name=dataset_name,
                n_latents=2,
                total_tokens=7,
                llm_context_size=4,
            )
            run_eval_single_sae(
                config=config,
                sae=MagicMock(),
                model=MagicMock(),
                device="cpu",
                artifacts_folder=str(artifacts_folder),
                api_key="fake_api_key",
                sae_sparsity=torch.zeros(8),
            )

    assert torch.equal(used_tokens[0], tokens_by_dataset["dataset/a"])
    assert torch.equal(used_tokens[1], tokens_by_dataset["dataset/b"])
