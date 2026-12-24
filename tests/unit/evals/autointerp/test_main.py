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


def test_run_eval_single_sae_picks_alive_latents_from_saelens_log_sparsity(
    tmp_path: Path,
):
    config = AutoInterpEvalConfig(
        model_name="gpt2", n_latents=2, total_tokens=1000, dead_latent_threshold=15
    )
    # Active on 1, 10 and 100 of the 1000 tokens, and never
    log_sparsity = torch.tensor([1e-3, 1e-2, 1e-1, 1e-10]).log10()

    with (
        patch(
            "sae_bench.evals.autointerp.main.dataset_utils.load_and_tokenize_dataset",
            return_value=torch.zeros(1, 4, dtype=torch.long),
        ),
        patch.object(AutoInterp, "run", autospec=True, return_value={}) as run,
    ):
        run_eval_single_sae(
            config=config,
            sae=MagicMock(),
            model=MagicMock(),
            device="cpu",
            artifacts_folder=str(tmp_path),
            api_key="fake_api_key",
            sae_sparsity=log_sparsity,
        )

    assert run.call_args.args[0].latents == [2]
