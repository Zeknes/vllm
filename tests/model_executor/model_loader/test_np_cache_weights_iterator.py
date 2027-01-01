# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os

import numpy as np
import pytest
import torch

from vllm.model_executor.model_loader.weight_utils import (
    np_cache_weights_iterator,
)


def _save_bin_checkpoint(path, state_dict):
    torch.save(state_dict, path)


def test_np_cache_weights_iterator_roundtrip(tmp_path):
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    bin_path = hf_folder / "pytorch_model.bin"
    cache_dir = tmp_path / "lock_cache"
    cache_dir.mkdir()

    expected = {
        "model.embed_tokens.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "model.layers.0.self_attn.q_proj.weight": torch.tensor([5.0, 6.0, 7.0]),
    }
    _save_bin_checkpoint(bin_path, expected)

    # First pass dumps to np cache and yields tensors.
    first = dict(
        np_cache_weights_iterator(
            model_name_or_path="local-test-model",
            cache_dir=str(cache_dir),
            hf_folder=str(hf_folder),
            hf_weights_files=[str(bin_path)],
            use_tqdm_on_load=False,
        )
    )
    assert set(first.keys()) == set(expected.keys())
    for k, v in expected.items():
        assert torch.equal(first[k], v)

    # Second pass reads from np cache without touching the source bin file.
    bin_path.unlink()
    second = dict(
        np_cache_weights_iterator(
            model_name_or_path="local-test-model",
            cache_dir=str(cache_dir),
            hf_folder=str(hf_folder),
            hf_weights_files=[str(bin_path)],
            use_tqdm_on_load=False,
        )
    )
    assert set(second.keys()) == set(expected.keys())
    for k, v in expected.items():
        assert torch.equal(second[k], v)


def test_np_cache_rejects_absolute_path_write(tmp_path):
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    bin_path = hf_folder / "pytorch_model.bin"
    escaped = tmp_path / "escaped_abs.npy"
    _save_bin_checkpoint(bin_path, {str(escaped): torch.tensor([1.0, 2.0])})

    with pytest.raises(ValueError, match="Invalid tensor name"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="abs-traversal",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )

    assert not escaped.exists()
    assert not (hf_folder / "np" / "weight_names.json").exists()


@pytest.mark.parametrize(
    "bad_name",
    [
        "../escaped_rel.npy",
        "../../escaped_rel.npy",
        "subdir/weight",
        "subdir\\weight",
        "",
        ".",
        "..",
        "weight_names.json",
        "WEIGHT_NAMES.JSON",
    ],
)
def test_np_cache_rejects_unsafe_tensor_names(tmp_path, bad_name):
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    bin_path = hf_folder / "pytorch_model.bin"
    _save_bin_checkpoint(bin_path, {bad_name: torch.tensor([1.0, 2.0])})

    with pytest.raises(ValueError, match="Invalid tensor name"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="unsafe-model",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )

    assert not (tmp_path / "escaped_rel.npy").exists()
    assert not (hf_folder / "escaped_rel.npy").exists()
    assert not (hf_folder / "np" / "weight_names.json").exists()


def test_np_cache_rejects_symlink_escape_on_write(tmp_path):
    hf_folder = tmp_path / "model"
    np_folder = hf_folder / "np"
    np_folder.mkdir(parents=True)
    outside = tmp_path / "outside.npy"
    os.symlink(outside, np_folder / "model.weight")

    bin_path = hf_folder / "pytorch_model.bin"
    _save_bin_checkpoint(bin_path, {"model.weight": torch.tensor([9.0, 10.0])})

    with pytest.raises(ValueError, match="symlink"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="symlink-escape",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )

    assert not outside.exists()


@pytest.mark.parametrize("bad_entry", ["../outside.npy", "absolute"])
def test_np_cache_rejects_traversal_on_cached_read(tmp_path, bad_entry):
    hf_folder = tmp_path / "model"
    np_folder = hf_folder / "np"
    np_folder.mkdir(parents=True)

    outside = tmp_path / "outside.npy"
    np.save(outside, np.array([42.0], dtype=np.float32))
    entry = str(outside) if bad_entry == "absolute" else "../../outside.npy"
    (np_folder / "weight_names.json").write_text(json.dumps([entry]))

    with pytest.raises(ValueError, match="Invalid tensor name"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="cached-read-escape",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[],
                use_tqdm_on_load=False,
            )
        )


def test_np_cache_rejects_symlink_np_folder(tmp_path):
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    os.symlink(outside_dir, hf_folder / "np")

    bin_path = hf_folder / "pytorch_model.bin"
    _save_bin_checkpoint(bin_path, {"model.weight": torch.tensor([1.0, 2.0])})

    with pytest.raises(ValueError, match="must not be a symlink"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="symlink-np-folder",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )

    assert list(outside_dir.iterdir()) == []


def test_np_cache_rejects_internal_symlink_to_manifest(tmp_path):
    hf_folder = tmp_path / "model"
    np_folder = hf_folder / "np"
    np_folder.mkdir(parents=True)
    os.symlink(np_folder / "weight_names.json", np_folder / "alias.weight")

    bin_path = hf_folder / "pytorch_model.bin"
    _save_bin_checkpoint(bin_path, {"alias.weight": torch.tensor([3.0, 4.0])})

    with pytest.raises(ValueError, match="symlink"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="internal-symlink",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )

    assert not (np_folder / "weight_names.json").exists()


def test_np_cache_rejects_symlink_manifest_on_read(tmp_path):
    hf_folder = tmp_path / "model"
    np_folder = hf_folder / "np"
    np_folder.mkdir(parents=True)
    external_manifest = tmp_path / "external.json"
    external_manifest.write_text("[]")
    os.symlink(external_manifest, np_folder / "weight_names.json")

    bin_path = hf_folder / "pytorch_model.bin"
    _save_bin_checkpoint(bin_path, {"model.weight": torch.tensor([1.0, 2.0])})

    with pytest.raises(ValueError, match="manifest must not be a symlink"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="symlink-manifest",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )


def test_np_cache_atomic_manifest_recovers_after_interrupted_dump(
    tmp_path, monkeypatch
):
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    bin_path = hf_folder / "pytorch_model.bin"
    cache_dir = tmp_path / "lock_cache"
    cache_dir.mkdir()
    expected = {"model.weight": torch.tensor([1.0, 2.0, 3.0])}
    _save_bin_checkpoint(bin_path, expected)

    real_dump = json.dump

    def interrupted_dump(obj, fp, *args, **kwargs):
        fp.write("[")
        raise RuntimeError("simulated crash during manifest write")

    monkeypatch.setattr(json, "dump", interrupted_dump)
    with pytest.raises(RuntimeError, match="simulated crash"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="atomic-manifest",
                cache_dir=str(cache_dir),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )

    assert not (hf_folder / "np" / "weight_names.json").exists()

    monkeypatch.setattr(json, "dump", real_dump)
    loaded = dict(
        np_cache_weights_iterator(
            model_name_or_path="atomic-manifest",
            cache_dir=str(cache_dir),
            hf_folder=str(hf_folder),
            hf_weights_files=[str(bin_path)],
            use_tqdm_on_load=False,
        )
    )
    assert torch.equal(loaded["model.weight"], expected["model.weight"])
