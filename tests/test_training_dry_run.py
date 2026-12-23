from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from src.training import train_classifier, train_segmenter

FILES = ("run_config.json", "data_manifest.json")


def _group() -> SimpleNamespace:
    return SimpleNamespace(
        requested_group="real_only",
        canonical_group="real_only",
        object_name="pcb1",
        manifest_sha256="a" * 64,
        selection_sha256="b" * 64,
        payload=lambda: {"counts": {"train": {"total": 1}}},
    )


def _config() -> dict:
    return {
        "pipeline_version": "test",
        "model": {"sha256": "c" * 64},
        "training": {
            "total_steps": 500,
            "batch_size": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "warmup_steps": 1,
        },
        "loss": {},
        "metrics": {},
        "output": {"run_subdirectory": "runs"},
    }


@pytest.fixture(params=["segmenter", "classifier"])
def trainer(request, tmp_path, monkeypatch):
    module = train_segmenter if request.param == "segmenter" else train_classifier
    builder = f"build_{'segmentation' if request.param == 'segmenter' else 'classification'}_group"
    config = tmp_path / "config.yaml"
    config.write_text("{}", encoding="utf-8")
    paths = SimpleNamespace(objects=("pcb1",), runs=tmp_path / "runs")
    monkeypatch.setattr(module, "load_paths", lambda _path: paths)
    monkeypatch.setattr(module, "load_config", lambda _path: _config())
    monkeypatch.setattr(module, builder, lambda *_args, **_kwargs: _group())
    monkeypatch.setattr(module, "group_payload_sha256", lambda _group: "d" * 64)
    monkeypatch.setattr(module, "train", lambda **_kwargs: pytest.fail("training started"))

    def run(output, *extra: str) -> None:
        argv = ["train", "--config", str(config), "--object", "pcb1", "--group", "real_only"]
        argv += ["--mode", "development", "--output-dir", str(output), *extra]
        monkeypatch.setattr(sys, "argv", argv)
        module.main()

    return SimpleNamespace(run=run, name=request.param)


def test_dry_run_writes_nothing(trainer, tmp_path) -> None:
    output = tmp_path / "new"
    trainer.run(output, "--dry-run")
    assert not output.exists()


def test_a_different_dry_run_leaves_a_finished_run_untouched(trainer, tmp_path) -> None:
    output = tmp_path / "finished"
    output.mkdir()
    for name in (*FILES, "training_report.json"):
        (output / name).write_text("original", encoding="utf-8")

    if trainer.name == "segmenter":
        trainer.run(output, "--dry-run", "--total-steps", "300")
    else:
        with pytest.raises(Exception, match="not empty"):
            trainer.run(output, "--dry-run", "--total-steps", "300")

    assert {path.read_text(encoding="utf-8") for path in output.iterdir()} == {"original"}


def test_segmenter_rejects_changed_settings_before_writing(trainer, tmp_path) -> None:
    if trainer.name != "segmenter":
        pytest.skip("the classifier refuses any non-empty directory")
    output = tmp_path / "finished"
    output.mkdir()
    for name in FILES:
        (output / name).write_text("original", encoding="utf-8")
    report = '{"status": "passed", "run_signature": "other"}'
    (output / "training_report.json").write_text(report, encoding="utf-8")

    with pytest.raises(Exception, match="Existing run changed"):
        trainer.run(output)

    assert all((output / name).read_text(encoding="utf-8") == "original" for name in FILES)
