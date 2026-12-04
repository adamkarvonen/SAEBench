from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sae_bench.evals.ravel.eval_config import RAVELEvalConfig
from sae_bench.evals.ravel.instance import RAVELInstance, get_instance_name
from sae_bench.evals.ravel.main import run_eval_single_dataset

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
