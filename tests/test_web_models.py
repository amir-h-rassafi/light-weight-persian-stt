"""Compatibility checks for the model IDs exposed by the live server."""

from persian_stt import web_models


def test_rizeh_pilot_keeps_its_backend_name(tmp_path, monkeypatch):
    monkeypatch.setattr(web_models, "CHECKPOINTS", tmp_path)
    pilot = tmp_path / "v3_rizeh_hybrid_fa_en" / "latest"
    pilot.mkdir(parents=True)
    (pilot / "model.safetensors").touch()

    models, default = web_models.build_stt_registry("cpu")

    assert default == "rizeh_v3_fa_en"
    assert models[default]["backend"] == "rizeh_v3"
