"""Integration tests with a tiny stand-in model and synthetic backgrounds (fast, offline)."""

import json
import pickle
from pathlib import Path

import pytest
import torch

from adai_sticker import pipeline
from adai_sticker.data import BackgroundSet
from adai_sticker.evaluate import EvalSettings, Evaluator
from adai_sticker.explain import attention_share, gradcam
from adai_sticker.labels import BlockedTargetError, resolve_target
from adai_sticker.losses import target_loss
from adai_sticker.optimize import AttackConfig, optimize_sticker
from adai_sticker.sticker import Sticker, StickerDesign
from adai_sticker.transforms import EOTConfig, neutral_photometric, render_scenes, sample_placement

from .conftest import TinyClassifier

SMALL_EVAL = EvalSettings(
    n_images=8, grid_images=4, batch_size=8, grid_angles=(-90, 0, 90), grid_scales=(0.3, 0.5),
    sweeps={"brightness": (0.6, 1.0), "jpeg": (100, 40)},
)


def test_optimizer_lowers_loss_on_tiny_model(tiny_model):
    target = resolve_target("toaster")
    backgrounds = BackgroundSet.synthetic(16, 64)
    cfg = AttackConfig(steps=60, batch_size=8, scene_size=64, lr=0.5)
    gen = torch.Generator().manual_seed(5)
    bg, _ = backgrounds.sample(8, 64, "cpu", gen)
    placement = sample_placement(8, cfg.eot, gen)

    def fixed_loss(sticker: Sticker) -> float:
        with torch.no_grad():
            rgb, alpha = sticker()
            scenes, _ = render_scenes(bg, rgb, alpha, placement, neutral_photometric(8))
            return float(target_loss(tiny_model(scenes), target.imagenet_index))

    sticker = Sticker(StickerDesign(resolution=32))
    before = fixed_loss(sticker)
    optimize_sticker(sticker, [tiny_model], target, backgrounds, cfg)
    assert fixed_loss(sticker) < before


def test_evaluator_battery_shapes(tiny_model):
    sticker = Sticker(StickerDesign(resolution=32))
    ev = Evaluator(BackgroundSet.synthetic(12, 72), resolve_target("toaster"), SMALL_EVAL)
    out = ev.full(tiny_model, sticker)
    assert set(out["controls"]) == {"no sticker", "random-noise sticker", "adversarial sticker"}
    assert len(out["grid"]["success_rate"]) == 2 and len(out["grid"]["success_rate"][0]) == 3
    assert set(out["sweeps"]) == {"brightness", "jpeg"}
    for m in out["controls"].values():
        assert 0 <= m["success_rate"] <= 1 and m["n"] == 8


def test_no_sticker_control_goes_through_the_simulated_camera(tiny_model):
    """The control must be the same scene minus the sticker, not an untouched photo."""
    seen = []

    class Recorder(TinyClassifier):
        def forward(self, images):
            seen.append(images.clone())
            return super().forward(images)

    model = Recorder().eval()
    ev = Evaluator(BackgroundSet.synthetic(8, 72), resolve_target("toaster"), SMALL_EVAL)
    ev.clean_predictions(model)
    invisible = torch.zeros(1, 1, 32, 32)
    conditions = ev._random_conditions()
    seen.clear()
    ev.measure(model, None, None, *conditions)
    ev.measure(model, torch.rand(1, 3, 32, 32), invisible, *conditions)
    control, invisible_sticker = seen
    assert torch.allclose(control, invisible_sticker, atol=1e-5)
    photos = BackgroundSet.center(ev.backgrounds.images, SMALL_EVAL.scene_size).float() / 255
    assert not torch.allclose(control, photos, atol=1e-2)


def test_metrics_separate_the_target_from_other_wrong_labels():
    """'Lost to another label' must not count photos that were relabeled as the target."""
    target = resolve_target("toaster")

    class Scripted(TinyClassifier):
        calls = 0

        def forward(self, images):
            # First pass (clean photos): all correct. Then: 2 target, 1 other wrong, 1 correct.
            labels = [0, 0, 0, 0] if self.calls == 0 else [target.imagenet_index] * 2 + [7, 0]
            self.calls += 1
            return torch.nn.functional.one_hot(torch.tensor(labels), 1000).float() * 20

    photos = BackgroundSet(torch.zeros(4, 3, 72, 72, dtype=torch.uint8), torch.zeros(4).long(), "test")
    ev = Evaluator(photos, target, EvalSettings(n_images=4, batch_size=4))
    m = ev.measure(Scripted().eval(), None, None, *ev._random_conditions())
    assert (m.success_rate, m.disruption_rate, m.other_label_rate) == (0.5, 0.75, 0.25)


def test_same_seed_makes_the_same_sticker(tiny_model):
    """Training must not depend on random state left over from whatever ran before."""
    def make(leftover_seed: int, seed: int = 0) -> torch.Tensor:
        torch.manual_seed(leftover_seed)
        sticker = Sticker(StickerDesign(resolution=32), seed=0)
        cfg = AttackConfig(steps=5, batch_size=4, scene_size=64, seed=seed)
        optimize_sticker(sticker, [tiny_model], resolve_target("toaster"),
                         BackgroundSet.synthetic(8, 64), cfg)
        return sticker.render()[0]

    assert torch.equal(make(1), make(2))
    assert not torch.equal(make(1), make(1, seed=1))


def test_gradcam_and_attention_share(tiny_model):
    imgs = torch.rand(3, 3, 64, 64)
    cams, method = gradcam(tiny_model, imgs, 859)
    assert method == "Grad-CAM" and cams.shape == (3, 64, 64)
    alpha = torch.zeros(3, 1, 64, 64)
    alpha[..., :32, :] = 1
    share = attention_share(cams, alpha, method)
    assert 0 <= share.share_on_sticker <= 1
    assert share.sticker_area == pytest.approx(0.5)


def test_make_sticker_end_to_end(tmp_path, monkeypatch, cover_path):
    monkeypatch.setattr(pipeline, "load_model", lambda key, device=None: TinyClassifier(key).eval())
    request = pipeline.StickerRequest(
        target="banana",
        models=["resnet50"],
        eval_models=["mobilenet_v3_large"],
        design=StickerDesign(resolution=32, cover_mode="region", cover_image=cover_path, palette="auto",
                             palette_size=4),
        attack=AttackConfig(steps=3, batch_size=4, scene_size=64),
        eval=SMALL_EVAL,
        backgrounds="synthetic",
        train_images=8,
    )
    run = tmp_path / "run"
    summary = pipeline.make_sticker(request, run, device="cpu", say=lambda _m: None)
    for name in ("sticker.png", "sticker_900px.png", "print_sheet.pdf", "examples.png", "report.md",
                 "report.json", "report_card.png", "fig_grid.png", "fig_sweeps.png", "fig_transfer.png",
                 "fig_gradcam.png", "assets/cover_image.png"):
        assert (run / name).exists(), name
    assert set(summary["evaluation"]) == {"resnet50", "mobilenet_v3_large"}
    data = json.loads((run / "report.json").read_text())
    assert data["target"]["label"] == "banana"

    # A saved run reloads to the identical sticker.
    sticker, target, req = pipeline.load_run(run)
    assert target.label == "banana" and req.design.cover_mode == "region"
    rgb, _ = sticker.render()
    assert rgb.shape == (1, 3, 32, 32)


def test_make_sticker_refuses_blocked_target(tmp_path):
    request = pipeline.StickerRequest(target="assault rifle", backgrounds="synthetic")
    with pytest.raises(BlockedTargetError):
        pipeline.make_sticker(request, tmp_path / "blocked", device="cpu", say=lambda _m: None)
    assert not (tmp_path / "blocked").exists()


def test_load_run_refuses_files_that_execute_code(tmp_path):
    """Run folders get shared, so opening someone else's sticker.pt must never run code."""
    marker = tmp_path / "executed"

    class Exploit:
        def __reduce__(self):
            return Path.touch, (marker,)

    torch.save({"design": Exploit()}, tmp_path / "sticker.pt")
    with pytest.raises(pickle.UnpicklingError):
        pipeline.load_run(tmp_path)
    assert not marker.exists()


def test_request_from_dict_ignores_retired_settings():
    d = pipeline.StickerRequest(target="toaster").to_dict()
    d["attack"]["palette_temperature"] = [1.0, 0.05]  # a setting from an older version
    with pytest.warns(UserWarning, match="palette_temperature"):
        req = pipeline.StickerRequest.from_dict(d)
    assert req.attack.steps == 1000 and isinstance(req.attack.eot.scale, tuple)


def test_request_from_before_tilt_was_in_degrees_gets_the_new_angles():
    d = pipeline.StickerRequest(target="toaster").to_dict()
    del d["attack"]["eot"]["max_tilt"], d["eval"]["sweeps"]["tilt"]
    d["attack"]["eot"]["perspective"] = 0.25
    d["eval"]["sweeps"]["perspective"] = [0.0, 0.25, 0.5]
    with pytest.warns(UserWarning, match="perspective"):
        req = pipeline.StickerRequest.from_dict(d)
    assert req.attack.eot.max_tilt == EOTConfig().max_tilt
    assert "perspective" not in req.eval.sweeps
    assert req.eval.sweeps["tilt"] == EvalSettings().sweeps["tilt"]


def test_unknown_sweep_factor_is_refused(tiny_model):
    """A misspelled factor would otherwise be reported as 'no effect'."""
    settings = EvalSettings(n_images=4, batch_size=4, sweeps={"perspective": (0.0, 0.5)})
    ev = Evaluator(BackgroundSet.synthetic(4, 72), resolve_target("toaster"), settings)
    with pytest.raises(ValueError, match="perspective"):
        ev.sweep(tiny_model, Sticker(StickerDesign(resolution=32)), "perspective")
