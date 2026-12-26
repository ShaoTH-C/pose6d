import json
import os
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pose6d.infer import load_checkpoint, predict
from pose6d.net import PoseNet
from pose6d.train import loop
from pose6d.train.augment import augment, normalise
from pose6d.train.dataset import Crops, Stream
from test_dataset import FakeCache, two_objects


@pytest.fixture
def objects():
    return two_objects()


def lots(data, size, count):
    keys = list(Stream(len(data), 0, size * count))
    return [torch.utils.data.default_collate([data[k] for k in keys[i * size:(i + 1) * size]]) for i in range(count)]


def test_shapes():
    net = PoseNet([1, 5, 6], pretrained=False).eval()
    with torch.no_grad():
        mask, q, log_b = net(torch.randn(2, 3, 192, 192), torch.tensor([2, 0]))
    assert mask.shape == (2, 1, 48, 48) and q.shape == (2, 3, 48, 48) and log_b.shape == (2, 1, 48, 48)


def test_each_object_has_its_own_channels():
    net = PoseNet([1, 5, 6], pretrained=False).eval()
    with torch.no_grad():
        net.out[-1].weight.zero_()
        net.out[-1].bias.copy_(torch.arange(15.0))
        mask, q, log_b = net(torch.randn(3, 3, 64, 64), torch.tensor([2, 0, 1]))
    assert mask[:, 0, 0, 0].tolist() == [10, 0, 5]
    assert q[:, :, 3, 5].tolist() == [[11, 12, 13], [1, 2, 3], [6, 7, 8]]
    assert log_b[:, 0, 7, 0].tolist() == [14, 4, 9]


def test_symmetric_twin_has_the_same_loss(objects):
    rng = torch.Generator().manual_seed(0)
    out = [torch.randn(4, c, 48, 48, generator=rng) for c in (1, 3, 1)]
    q, mask = 2 * torch.rand(4, 3, 48, 48, generator=rng) - 1, (torch.rand(4, 1, 48, 48, generator=rng) < 0.3).float()
    sym = torch.from_numpy(objects.sym[[1, 1, 1, 1]])
    twin = torch.einsum("bij,bjhw->bihw", sym[:, 1, :, :3], q) + sym[:, 1, :, 3, None, None]
    assert (twin - q).abs().mean() > 0.3
    assert torch.stack(loop.pose_loss(out, twin, mask, mask, sym)).tolist() == pytest.approx(torch.stack(loop.pose_loss(out, q, mask, mask, sym)).tolist(), rel=1e-5)
    plain = torch.from_numpy(objects.sym[[0, 0, 0, 0]])
    assert abs(loop.pose_loss(out, twin, mask, mask, plain)[2] - loop.pose_loss(out, q, mask, mask, plain)[2]) > 1e-3


def test_loss_value(objects):
    q, mask = torch.zeros(1, 3, 48, 48), torch.zeros(1, 1, 48, 48)
    mask[..., :10, :10] = 1
    pred = q.clone()
    pred[:, :, :10, :10] = 0.1
    pred[:, :, 20:] = 9
    total, bce, nll, l1 = loop.pose_loss((torch.zeros(1, 1, 48, 48), pred, torch.full((1, 1, 48, 48), float(np.log(0.2)))), q, mask, mask, torch.from_numpy(objects.sym[[0]]))
    assert float(l1) == pytest.approx(0.1) and float(bce) == pytest.approx(np.log(2))
    assert float(nll) == pytest.approx(0.3 / 0.2 + 3 * np.log(0.2), rel=1e-5) and float(total) == pytest.approx(float(bce + nll))


def test_coordinates_count_on_the_core_only(objects):
    rng = torch.Generator().manual_seed(1)
    out = [torch.randn(2, c, 48, 48, generator=rng) for c in (1, 3, 1)]
    q, mask, core, sym = torch.zeros(2, 3, 48, 48), torch.zeros(2, 1, 48, 48), torch.zeros(2, 1, 48, 48), torch.from_numpy(objects.sym[[0, 1]])
    mask[:, :, 10:20, 5:30] = 1
    core[:, :, 11:19, 6:29] = 1
    base = torch.stack(loop.pose_loss(out, q, mask, core, sym))
    assert torch.equal(torch.stack(loop.pose_loss(out, torch.where((mask - core).bool(), 0.7, q), mask, core, sym)), base)
    q[:, :, 11, 6] = 0.7
    changed = torch.stack(loop.pose_loss(out, q, mask, core, sym))
    assert changed[1] == base[1] and changed[2] != base[2]
    core[0] = 0
    parts, alone = loop.pose_loss(out, q, mask, core, sym), loop.pose_loss([t[1:] for t in out], q[1:], mask[1:], core[1:], sym[1:])
    assert [float(p) for p in parts[2:]] == pytest.approx([float(p) for p in alone[2:]])


def test_learning_rate_follows_the_sample_counter():
    lr = [loop.one_cycle(d, 1000) for d in range(0, 1001, 10)]
    assert lr[0] == pytest.approx(loop.PEAK_LR / 25) and max(lr) == lr[5] == pytest.approx(loop.PEAK_LR) and lr[-1] == pytest.approx(loop.PEAK_LR / 1e4)
    assert np.all(np.diff(lr[:6]) > 0) and np.all(np.diff(lr[5:]) < 0)


def test_augmentation():
    image = torch.randint(0, 256, (16, 3, 192, 192), dtype=torch.uint8)
    a, b, c = (augment(image, torch.Generator().manual_seed(s)) for s in (1, 1, 2))
    assert a.shape == image.shape and a.dtype == torch.float32 and torch.equal(a, b) and not torch.equal(a, c)
    low, high = normalise(torch.zeros(1, 3, 1, 1)), normalise(torch.full((1, 3, 1, 1), 255.0))
    assert (a >= low - 1e-4).all() and (a <= high + 1e-4).all()


def test_resumed_run_takes_the_same_step(objects, tmp_path):
    first, second, third = lots(Crops(FakeCache(8), objects), 4, 3)
    a = loop.Trainer(objects.ids, "cpu", backbone=False, total=12)
    a.fit(first)
    a.fit(second)
    loop.write(tmp_path / "ckpt_last.pt", a.full_state({}))
    b = loop.Trainer(objects.ids, "cpu", backbone=False, total=12)
    b.resume(torch.load(tmp_path / "ckpt_last.pt", weights_only=True))
    assert b.fit(third) == pytest.approx(a.fit(third), rel=1e-4)
    assert (a.step, a.done) == (b.step, b.done) == (3, 12)
    key = "out.2.weight"
    assert torch.allclose(a.ema[key], b.ema[key], atol=1e-6) and torch.allclose(a.net.state_dict()[key], b.net.state_dict()[key], atol=1e-6)


def test_segment_writes_log_and_checkpoints(objects, tmp_path):
    trainer = loop.Trainer(objects.ids, "cpu", backbone=False, total=6)
    trainer.net.centers.copy_(torch.from_numpy(objects.centers))
    trainer.net.extents.copy_(torch.from_numpy(objects.extents))
    data = Crops(FakeCache(5), objects)
    loop.segment(trainer, data, tmp_path, 2, 0, time.monotonic() - 1, loop.Duty(), {})
    assert trainer.done == 0 and (tmp_path / "ckpt_last.pt").exists() and not (tmp_path / "log.jsonl").exists()
    loop.segment(trainer, data, tmp_path, 2, 0, time.monotonic() + 600, loop.Duty(), {"batch": 2})
    line = json.loads((tmp_path / "log.jsonl").read_text())
    assert line["samples"] == 6 and {"loss", "loss_mask", "loss_xyz", "rate", "lr", "time"} <= set(line)
    net, meta = load_checkpoint(tmp_path / "ckpt_3.pt")
    assert meta["step"] == 3 and meta["obj_ids"] == [1, 10] and meta["cfg"] == {"batch": 2} and not net.training
    prob, xyz, sigma = predict(net, data[1]["image"][None], [1])
    assert prob.shape == sigma.shape == (1, 48, 48) and xyz.shape == (1, 48, 48, 3)
    with torch.no_grad():
        _, q, log_b = net(normalise(torch.from_numpy(data[1]["image"][None])), torch.tensor([1]))
    assert xyz[0, 5, 9] == pytest.approx(objects.centers[1] + q[0, :, 5, 9].numpy() * objects.extents[1] / 2, abs=1e-3)
    assert sigma[0, 5, 9] == pytest.approx(2 ** 0.5 * min(1, np.exp(log_b[0, 0, 5, 9].item())) * np.sqrt(np.mean(objects.extents[1] ** 2)) / 2, rel=1e-3)


@pytest.mark.skipif(os.environ.get("POSE6D_GPU") != "1", reason="takes the graphics card: set POSE6D_GPU=1")
def test_overfit(objects, tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "augment", lambda image, gen: normalise(image))
    data = Crops(FakeCache(32), objects)
    batch = torch.utils.data.default_collate([data[i] for i in range(32)])
    trainer = loop.Trainer(objects.ids, "cuda", backbone=False, total=150 * 32)
    trainer.net.centers.copy_(torch.from_numpy(objects.centers))
    trainer.net.extents.copy_(torch.from_numpy(objects.extents))
    history = [trainer.fit(batch) for _ in range(150)]
    assert history[-1][3] < 0.05
    loop.write(tmp_path / "ckpt_last.pt", trainer.full_state({}))
    net, _ = load_checkpoint(tmp_path / "ckpt_last.pt", "cuda")
    xyz = predict(net, batch["image"], batch["obj"])[1]
    k, seen = batch["obj"].numpy(), batch["mask"][:, 0].numpy() > 0
    true = objects.centers[k][:, None, None] + batch["q"].permute(0, 2, 3, 1).numpy() * objects.extents[k][:, None, None] / 2
    turned = (true @ np.diag([-1, -1, 1]) + [0.4, -0.6, 0]) * (k == 1)[:, None, None, None] + true * (k == 0)[:, None, None, None]
    off = np.minimum(*(np.linalg.norm(xyz - t, axis=-1)[seen] for t in (true, turned)))
    assert np.median(off) < 6
