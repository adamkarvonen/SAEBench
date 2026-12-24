from types import SimpleNamespace
from typing import Any

import pytest
import torch
from sae_lens import SAE, ActivationsStore, StandardSAE, StandardSAEConfig
from transformer_lens import HookedTransformer

from sae_bench.evals.mdl.main import (
    _get_filtered_buffer,
    calculate_dl,
    quantize_features_to_bin_midpoints,
)


def test_get_filtered_buffer_concatenates_n_llm_batches(
    gpt2_model: HookedTransformer, gpt2_l4_sae: SAE
):
    store_batch_size_prompts = 2
    n_batches = 3
    context_size = 128

    activations_store = ActivationsStore.from_sae(
        gpt2_model,
        gpt2_l4_sae,
        context_size=context_size,
        store_batch_size_prompts=store_batch_size_prompts,
        dataset="roneneldan/TinyStories",
        device="cpu",
    )

    buffer = _get_filtered_buffer(activations_store, n_batches=n_batches)

    expected_rows = n_batches * store_batch_size_prompts * context_size
    assert buffer.shape == (expected_rows, gpt2_l4_sae.cfg.d_in)


def identity_sae(d: int) -> StandardSAE:
    """SAE whose features are the positive part of its input."""
    sae = StandardSAE(StandardSAEConfig(d_in=d, d_sae=d))
    sae.W_enc.data = torch.eye(d)
    sae.W_dec.data = torch.eye(d)
    sae.b_enc.data = torch.zeros(d)
    sae.b_dec.data = torch.zeros(d)
    return sae


@torch.no_grad()
def description_length(
    features_BF: torch.Tensor, bin_edges_Bi: torch.Tensor, k: int | None = None
) -> float:
    num_features = features_BF.shape[1]
    store: Any = SimpleNamespace(get_filtered_llm_batch=lambda: features_BF)
    return calculate_dl(
        num_features=num_features,
        bins_F_list_Bi=[bin_edges_Bi] * num_features,
        device="cpu",
        activations_store=store,
        sae=identity_sae(num_features),
        k=k,
        sae_batch_size=1,
    )


def test_calculate_dl_takes_the_value_entropy_over_active_tokens_only():
    # Active on half of the tokens (1 bit), and then in either of two bins (1 bit)
    active_half = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 3.0, 3.0])
    never_active = torch.zeros(8)

    dl = description_length(
        torch.stack([active_half, never_active], dim=1), torch.tensor([0.0, 2.0, 4.0])
    )

    assert dl == pytest.approx(1 + 0.5 * 1)


def test_calculate_dl_equals_the_entropy_of_the_quantized_feature():
    generator = torch.Generator().manual_seed(0)
    values = torch.rand(1000, generator=generator) * 4
    active = torch.rand(1000, generator=generator) < 0.1
    edges = torch.linspace(0, 4, 9)

    # Symbol 0 is "inactive", symbols 1 to 8 are the bins
    symbols = torch.where(active, torch.bucketize(values, edges), 0)
    probs = torch.bincount(symbols) / len(symbols)
    expected = -(probs[probs > 0] * probs[probs > 0].log2()).sum().item()

    # The second feature is never active and costs nothing
    features_BF = torch.stack([values * active, torch.zeros(1000)], dim=1)
    assert description_length(features_BF, edges) == pytest.approx(expected, rel=1e-4)


def test_calculate_dl_only_counts_the_top_k_features():
    features_BF = torch.tensor([[3.0, 1.0], [3.0, 0.0], [3.0, 1.0], [3.0, 0.0]])
    edges = torch.tensor([0.0, 2.0, 4.0])

    assert description_length(features_BF, edges) == pytest.approx(1.0)
    assert description_length(features_BF, edges, k=1) == 0


def test_quantize_features_to_bin_midpoints_keeps_inactive_features_at_zero():
    features_BF = torch.tensor([[0.0, 0.5], [3.0, 0.0], [9.0, 1.0]])
    edges = torch.tensor([0.0, 2.0, 4.0])

    quantized_BF = quantize_features_to_bin_midpoints(features_BF, [edges, edges])

    expected = torch.tensor([[0.0, 1.0], [3.0, 0.0], [3.0, 1.0]])
    torch.testing.assert_close(quantized_BF, expected)
