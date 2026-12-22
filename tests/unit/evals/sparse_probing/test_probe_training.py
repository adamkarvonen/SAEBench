import torch

from sae_bench.evals.sparse_probing import probe_training


def _noise_data(seed: int, n_train: int = 200, n_test: int = 100, dim: int = 64):
    generator = torch.Generator().manual_seed(seed)
    train_inputs = torch.randn(n_train, dim, generator=generator)
    train_labels = torch.randint(0, 2, (n_train,), generator=generator)
    test_inputs = torch.randn(n_test, dim, generator=generator)
    test_labels = torch.randint(0, 2, (n_test,), generator=generator)
    return train_inputs, train_labels, test_inputs, test_labels


def _train(train_inputs, train_labels, test_inputs, test_labels):
    torch.manual_seed(0)
    # Other tests may leave autograd disabled; train_probe_on_activations
    # enables it before calling train_probe_gpu, so do the same here.
    with torch.enable_grad():
        return probe_training.train_probe_gpu(
            train_inputs,
            train_labels,
            test_inputs,
            test_labels,
            dim=train_inputs.shape[1],
            batch_size=16,
            epochs=20,
            lr=1e-2,
            early_stopping_patience=20,
        )


def test_train_probe_gpu_returned_probe_does_not_depend_on_test_labels():
    train_inputs, train_labels, test_inputs, test_labels = _noise_data(seed=1)

    probe_a, _ = _train(train_inputs, train_labels, test_inputs, test_labels)
    probe_b, _ = _train(train_inputs, train_labels, test_inputs, 1 - test_labels)

    # Same training data and seed: the trained probe must be identical whatever
    # the test labels are. If the test set picks the epoch, it is not.
    assert torch.equal(probe_a.net.weight, probe_b.net.weight)
    assert torch.equal(probe_a.net.bias, probe_b.net.bias)


def test_train_probe_gpu_returns_test_accuracy_of_returned_probe():
    train_inputs, train_labels, test_inputs, test_labels = _noise_data(seed=2)

    probe, test_accuracy = _train(train_inputs, train_labels, test_inputs, test_labels)

    assert test_accuracy == probe_training.test_probe_gpu(
        test_inputs, test_labels, 16, probe
    )
