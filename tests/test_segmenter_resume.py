from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from src.common.integrity import sha256_file
from src.training import train_segmenter
from src.training.segmenter_data import SegmentationSample

SIGNATURE = "e" * 64
TOTAL_STEPS = 5


class _Interrupted(Exception):
    pass


class _CpuTorch:
    """Expose torch unchanged, except that the trainer's CUDA device becomes the CPU."""

    cuda = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
    )

    def __getattr__(self, name: str):
        return getattr(torch, name)

    def device(self, _name: str) -> torch.device:
        return torch.device("cpu")


class _Images(torch.utils.data.Dataset):
    def __init__(self, _paths, samples, _config, **_kwargs) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, key) -> tuple[torch.Tensor, torch.Tensor, int]:
        index = key[0] if isinstance(key, tuple) else key
        return torch.full((3, 32, 32), float(index)), torch.full((1, 32, 32), float(index)), index


def _sample(name: str, has_defect: bool) -> SegmentationSample:
    return SegmentationSample(
        sample_id=name,
        object_name="pcb1",
        kind="real",
        source_name="test",
        root="visa_raw",
        image_path=f"{name}.png",
        image_sha256=name * 64,
        mask_path=f"{name}_mask.png" if has_defect else None,
        mask_sha256=name.upper() * 64 if has_defect else None,
        has_defect=has_defect,
        manifest_refs=(f"{name}.png",),
    )


def _tiny_model(_paths, _config) -> tuple[torch.nn.Module, Path]:
    torch.manual_seed(0)
    model = SegformerForSemanticSegmentation(
        SegformerConfig(
            num_labels=1,
            hidden_sizes=[4, 8, 16, 32],
            depths=[1, 1, 1, 1],
            num_attention_heads=[1, 1, 2, 4],
            sr_ratios=[8, 4, 2, 1],
            decoder_hidden_size=8,
        )
    )
    return model, Path(__file__)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(train_segmenter, "torch", _CpuTorch())
    monkeypatch.setattr(train_segmenter, "set_determinism", lambda _seed: None)
    monkeypatch.setattr(train_segmenter, "SegmentationDataset", _Images)
    monkeypatch.setattr(train_segmenter, "load_model", _tiny_model)
    samples = (_sample("a", False), _sample("b", True))
    config = {
        "pipeline_version": "test",
        "model": dict.fromkeys(("name", "repository", "revision", "sha256", "input_size"), "x"),
        "training": {
            "batch_size": 2,
            "num_workers": 0,
            "amp": False,
            "warmup_steps": 1,
            "gradient_clip_norm": 1.0,
            "eval_every_steps": 1,
            "checkpoint_every_steps": 1,
            "early_stopping_patience": 3,
        },
        "loss": {"dice_weight": 1.0, "bce_weight": 1.0, "smooth": 1.0},
        "metrics": {},
    }

    def start(mode: str, scores: list[float | None], resume: str | None = None) -> dict:
        """Train with scripted validation Dice scores; None interrupts the run."""
        remaining = iter(scores)

        def evaluate(*_args, **_kwargs) -> dict[str, float]:
            score = next(remaining)
            if score is None:
                raise _Interrupted
            return {"dice": score, "miou": score, "pixel_auroc": score, "aupro": score}

        monkeypatch.setattr(train_segmenter, "evaluate", evaluate)
        return train_segmenter.train(
            paths=SimpleNamespace(),
            config=config,
            group=SimpleNamespace(
                train=samples,
                validation=samples,
                test=samples,
                mode=mode,
                object_name="pcb1",
                requested_group="real_only",
                canonical_group="real_only",
                standard_augmentation=False,
            ),
            output_dir=tmp_path,
            seed=42,
            total_steps=TOTAL_STEPS,
            learning_rate=0.001,
            weight_decay=0.01,
            smoke=False,
            run_signature=SIGNATURE,
            resume_from_checkpoint=resume,
            drive_sync=None,
        )

    return SimpleNamespace(start=start, output=tmp_path)


def test_development_resume_keeps_the_best_score_weights_and_patience(run) -> None:
    with pytest.raises(_Interrupted):
        run.start("development", [0.9, 0.2, None])
    best_sha256 = sha256_file(run.output / "final" / "model.safetensors")
    # The interrupted run may have replaced final/ after its last checkpoint.
    shutil.rmtree(run.output / "final")

    report = run.start("development", [0.3, 0.4, 0.5], resume="latest")

    assert report["best_step"] == 1
    assert report["metrics"]["dice"] == 0.9
    assert report["model_sha256"] == best_sha256
    assert sha256_file(run.output / "final" / "model.safetensors") == best_sha256
    assert report["executed_steps"] == 4  # one stale evaluation before, two after


def test_development_resume_rejects_a_checkpoint_without_selection_state(run) -> None:
    with pytest.raises(_Interrupted):
        run.start("development", [0.9, 0.2, None])
    state_path = run.output / "checkpoint-2" / "state.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    state.pop("selection", None)
    torch.save(state, state_path)
    before = sha256_file(run.output / "final" / "model.safetensors")

    with pytest.raises(train_segmenter.SegmenterTrainingError, match="best-score state"):
        run.start("development", [0.3, 0.4, 0.5], resume="latest")

    assert sha256_file(run.output / "final" / "model.safetensors") == before


def test_final_checkpoints_and_resume_are_unchanged(run) -> None:
    with pytest.raises(_Interrupted):
        run.start("final", [None])
    checkpoint = run.output / "checkpoint-4"
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
    assert set(state) == {
        "schema_version",
        "step",
        "run_signature",
        "optimizer",
        "scheduler",
        "scaler",
    }
    assert {path.name for path in checkpoint.iterdir()} == {
        "checkpoint.json",
        "model",
        "state.pt",
    }

    report = run.start("final", [0.5], resume="latest")

    assert report["best_step"] == report["executed_steps"] == TOTAL_STEPS
    assert report["metrics"]["dice"] == 0.5
