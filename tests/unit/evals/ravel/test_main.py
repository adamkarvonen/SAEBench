from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from sae_bench.evals.ravel.eval_config import RAVELEvalConfig
from sae_bench.evals.ravel.instance import Prompt, RAVELInstance, get_instance_name
from sae_bench.evals.ravel.intervention import generate_batched_interventions
from sae_bench.evals.ravel.main import create_dataloaders, run_eval_single_dataset

ENTITY_CLASS = "nobel_prize_winner"


def _config(tmp_path: Path, force_dataset_recompute: bool) -> RAVELEvalConfig:
    return RAVELEvalConfig(
        model_name="gpt2",
        entity_attribute_selection={ENTITY_CLASS: ["Field", "Gender"]},
        artifact_dir=str(tmp_path),
        llm_batch_size=1,
        force_dataset_recompute=force_dataset_recompute,
    )


@pytest.mark.parametrize("force_dataset_recompute", [False, True])
def test_run_eval_single_dataset_respects_force_dataset_recompute(
    tmp_path: Path, force_dataset_recompute: bool
):
    config = _config(tmp_path, force_dataset_recompute)
    filtered_dataset_path = tmp_path / get_instance_name(
        ENTITY_CLASS,
        config.model_name,
        config.full_dataset_downsample,
        config.top_n_entities,
    )
    filtered_dataset_path.write_text("{}")

    cause_results = {
        "cause_score": 1.0,
        "isolation_score": 1.0,
        "disentangle_score": 1.0,
    }
    with (
        patch("sae_bench.evals.ravel.main.AutoTokenizer"),
        patch("sae_bench.evals.ravel.main.RAVELFilteredDataset"),
        patch(
            "sae_bench.evals.ravel.main.run_eval_single_cause_attribute",
            return_value=cause_results,
        ),
        patch(
            "sae_bench.evals.ravel.main.RAVELInstance.create_from_files"
        ) as create_from_files,
    ):
        run_eval_single_dataset(ENTITY_CLASS, config, MagicMock(), MagicMock())

    assert create_from_files.called == force_dataset_recompute


@pytest.mark.parametrize("force_dataset_recompute", [False, True])
def test_create_from_files_respects_force_dataset_recompute(
    tmp_path: Path, force_dataset_recompute: bool
):
    config = _config(tmp_path, force_dataset_recompute)
    instance_name = get_instance_name(ENTITY_CLASS, config.model_name)
    (tmp_path / f"{instance_name}_unfiltered_full_instance.json").write_text("{}")

    with (
        patch.object(RAVELInstance, "load") as load,
        patch.object(RAVELInstance, "load_files"),
        patch.object(RAVELInstance, "build_and_tokenize_prompts"),
        patch.object(RAVELInstance, "generate_completions") as generate_completions,
        patch.object(RAVELInstance, "evaluate_correctness"),
        patch.object(RAVELInstance, "filter_correct_"),
        patch.object(RAVELInstance, "save_as_instance"),
    ):
        RAVELInstance.create_from_files(
            config=config,
            entity_type=ENTITY_CLASS,
            data_dir=str(tmp_path),
            tokenizer=MagicMock(),
            model=MagicMock(),
            model_name=config.model_name,
        )

    assert load.called != force_dataset_recompute
    assert generate_completions.called == force_dataset_recompute


def _prompt(attribute_label: str, token_id: int, first_generated_token_id: int):
    return Prompt(
        text="text",
        template="%s",
        attribute_type="attribute",
        attribute_label=attribute_label,
        entity_label="entity",
        context_split="train",
        entity_split="train",
        input_ids=[token_id],
        attention_mask=[1],
        final_entity_token_pos=-1,
        first_generated_token_id=first_generated_token_id,
    )


def test_cause_pair_with_the_same_first_token_counts_towards_the_cause_score():
    # "United" is the first generated token for both countries
    base = _prompt("United States", token_id=1, first_generated_token_id=7)
    source = _prompt("United Kingdom", token_id=2, first_generated_token_id=7)
    iso = _prompt("Physics", token_id=3, first_generated_token_id=8)

    # The intervention works on the cause prompts and breaks the isolation prompts
    completions = {1: "United Kingdom", 3: "Peace"}
    model = MagicMock(device="cpu")
    model.generate = lambda input_ids, max_new_tokens, **kwargs: torch.cat(
        [input_ids, input_ids[:, -1:].repeat(1, max_new_tokens)], dim=1
    )
    tokenizer = MagicMock(pad_token_id=0)
    tokenizer.batch_decode = lambda ids: [completions[row[0].item()] for row in ids]

    with (
        patch("sae_bench.evals.ravel.main.AutoTokenizer") as auto_tokenizer,
        patch("sae_bench.evals.ravel.main.random.shuffle"),
        patch("sae_bench.evals.ravel.intervention.activation_collection"),
    ):
        auto_tokenizer.from_pretrained.return_value = tokenizer
        _, val_loader = create_dataloaders(
            [base] * 4,
            [source] * 4,
            [iso] * 4,
            [iso] * 4,
            model,
            RAVELEvalConfig(model_name="gpt2", llm_batch_size=2),
            train_test_split=0.25,
        )
        iso_score, cause_score = generate_batched_interventions(
            model,
            MagicMock(),
            tokenizer,
            val_loader,  # type: ignore
        )

    assert cause_score == 1.0
    assert iso_score == 0.0
