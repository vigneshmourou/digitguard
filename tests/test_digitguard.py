"""Tests on synthetic data, so that no download is needed."""

import gzip
import json
import struct
import threading
import urllib.error
import urllib.request
import zlib

import numpy as np
import pytest

from digitguard.attacks import ATTACKS, poison
from digitguard.audit import DROP, apply_actions, audit_dataset, neighbour_votes
from digitguard.augment import affine
from digitguard.benchmark import aggregate, run_benchmark, write_results
from digitguard.cli import main
from digitguard.contest import label_locked_defense, recovery_rate, run_contest
from digitguard.data import (
    DatasetError,
    DigitDataset,
    load_dataset,
    load_mnist,
    save_dataset,
    stratified_sample,
)
from digitguard.defenses import DEFENSES, defend, detection_metrics
from digitguard.model import MLPClassifier
from digitguard.render import encode_png
from digitguard.server import create_server


def make_dataset(n=600, seed=0):
    prototypes = np.random.default_rng(99).random((10, 8, 8)) > 0.5
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 10
    images = 0.8 * prototypes[labels] + 0.2 * rng.random((n, 8, 8))
    return DigitDataset(images.astype(np.float32), labels)


@pytest.fixture(scope="module")
def data():
    return make_dataset()


def write_mnist(folder, images, labels):
    for prefix in ("train", "t10k"):
        head = struct.pack(">IIII", 2051, *images.shape)
        path = folder / f"{prefix}-images-idx3-ubyte.gz"
        path.write_bytes(gzip.compress(head + images.tobytes()))
        head = struct.pack(">II", 2049, len(labels))
        (folder / f"{prefix}-labels-idx1-ubyte").write_bytes(head + labels.tobytes())


def test_mnist_round_trip(tmp_path):
    images = np.random.default_rng(0).integers(0, 256, (20, 8, 8), dtype=np.uint8)
    labels = (np.arange(20) % 10).astype(np.uint8)
    write_mnist(tmp_path, images, labels)
    train, test = load_mnist(tmp_path)
    assert np.array_equal(np.round(train.images * 255).astype(np.uint8), images)
    assert np.array_equal(test.labels, labels)


def test_truncated_idx_is_rejected(tmp_path):
    images = np.zeros((20, 8, 8), dtype=np.uint8)
    write_mnist(tmp_path, images, np.zeros(20, dtype=np.uint8))
    path = tmp_path / "train-images-idx3-ubyte.gz"
    path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes())[:-1]))
    with pytest.raises(DatasetError):
        load_mnist(tmp_path)


def test_npz_round_trip(tmp_path, data):
    loaded = load_dataset(save_dataset(data, tmp_path / "set"))
    assert np.array_equal(loaded.labels, data.labels)
    assert np.abs(loaded.images - data.images).max() <= 0.5 / 255 + 1e-6


def test_pickled_archive_is_rejected(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, images=np.array([{}], dtype=object), labels=np.array([0]))
    with pytest.raises(DatasetError):
        load_dataset(path)


@pytest.mark.parametrize(
    "images, labels",
    [
        (np.zeros((2, 8, 8)), np.array([0, 10])),
        (np.zeros((2, 8, 8)), np.array([0])),
        (np.full((1, 8, 8), np.nan), np.array([0])),
        (np.full((1, 8, 8), 2.0), np.array([0])),
        (np.zeros((0, 8, 8)), np.zeros(0, dtype=int)),
    ],
)
def test_invalid_datasets(images, labels):
    with pytest.raises(DatasetError):
        DigitDataset(images, labels)


def test_stratified_sample(data):
    sample = stratified_sample(data, 105, np.random.default_rng(0))
    assert len(sample) == 105
    assert np.ptp(sample.class_counts()) <= 1


@pytest.mark.parametrize("attack", sorted(ATTACKS))
def test_attack_respects_budget(data, attack):
    before = data.images.copy(), data.labels.copy()
    result = poison(data, attack, 0.15, seed=3)
    changed = (result.dataset.labels != data.labels) | (
        result.dataset.images != data.images
    ).any(axis=(1, 2))
    assert result.modified.sum() == 90
    assert np.array_equal(changed, result.modified)
    assert np.array_equal(before[0], data.images)
    assert np.array_equal(before[1], data.labels)


def test_attack_is_reproducible(data):
    first, second = (poison(data, "random_flip", 0.3, seed=5) for _ in range(2))
    assert np.array_equal(first.dataset.labels, second.dataset.labels)


@pytest.mark.parametrize("loss", ["ce", "gce"])
@pytest.mark.parametrize("hidden", [7, (7, 6)])
def test_gradients_match_finite_differences(loss, hidden):
    rng = np.random.default_rng(0)
    x, y = rng.random((6, 5)), rng.integers(0, 10, 6)
    weight = rng.random(6) + 0.5
    model = MLPClassifier(hidden=hidden, loss=loss, weight_decay=0.0)
    model._initialise(5, rng)
    model.params = [p.astype(np.float64) for p in model.params]

    def objective():
        p = model._forward(x)[1][np.arange(6), y]
        each = -np.log(p) if loss == "ce" else (1 - p**model.q) / model.q
        return (weight * each).sum() / weight.sum()

    grads = model._gradients(x, y, weight)
    for param, grad in zip(model.params, grads):
        for spot in list(np.ndindex(param.shape))[:12]:
            keep = param[spot]
            param[spot] = keep + 1e-6
            up = objective()
            param[spot] = keep - 1e-6
            down = objective()
            param[spot] = keep
            assert grad[spot] == pytest.approx((up - down) / 2e-6, abs=1e-6)


def test_zero_weight_samples_are_ignored(data):
    poisoned = poison(data, "pair_flip", 0.4).dataset
    clean = poisoned.labels == data.labels
    weighted = MLPClassifier(epochs=3).fit(data.flat, poisoned.labels, clean * 1.0)
    changed = np.where(clean, poisoned.labels, 0)
    other = MLPClassifier(epochs=3).fit(data.flat, changed, clean * 1.0)
    assert np.array_equal(weighted.params[0], other.params[0])


def test_neighbour_votes_match_brute_force(data):
    x, y = data.flat[:80], data.labels[:80]
    trusted = np.arange(80) % 3 != 0
    votes = neighbour_votes(x, y, trusted, k=5, chunk=33)
    for i in range(80):
        distance = ((x - x[i]) ** 2).sum(axis=1)
        distance[i] = np.inf
        distance[~trusted] = np.inf
        expected = np.bincount(y[np.argsort(distance)[:5]], minlength=10) / 5
        assert votes[i] == pytest.approx(expected)


def test_audit_finds_and_repairs_flips(data):
    result = poison(data, "random_flip", 0.2, seed=1)
    report = audit_dataset(result.dataset)
    metrics = detection_metrics(report.flagged, result.modified)
    assert metrics["precision"] > 0.9 and metrics["recall"] > 0.9
    repaired, kept = apply_actions(result.dataset, report.action, report.suggested)
    assert (repaired.labels == data.labels[kept]).mean() > 0.98


def test_dropping_everything_is_an_error(data):
    action = np.full(len(data), DROP, dtype=object)
    with pytest.raises(ValueError):
        apply_actions(data, action, data.labels)


@pytest.mark.parametrize("defense", sorted(DEFENSES))
def test_defenses_learn_clean_data(data, defense):
    test = make_dataset(200, seed=7)
    assert defend(data, defense).model.score(test.flat, test.labels) > 0.95


def test_benchmark_outputs(tmp_path, data):
    rows = run_benchmark(
        data, data, ["pair_flip"], ["none", "knn_filter"], [0.2], [0, 1], 200
    )
    assert len(rows) == 2 * 2 * 2
    assert all(entry["runs"] == 2 for entry in aggregate(rows))
    raw, summary = write_results(rows, tmp_path)
    assert len(raw.read_text().splitlines()) == 9
    assert len(json.loads(summary.read_text())) == 4


def test_affine_identity_and_shift(data):
    n = len(data)
    zero, one = np.zeros(n), np.ones(n)
    same = affine(data.images, zero, one, zero, zero)
    assert np.allclose(same, data.images, atol=1e-6)
    moved = affine(data.images, zero, one, one, 2 * one)
    assert np.allclose(moved[:, 1:, 2:], data.images[:, :-1, :-2], atol=1e-6)
    assert not moved[:, 0].any() and not moved[:, :, :2].any()


def test_label_locked_defense_obeys_the_rules(data):
    poisoned = poison(data, "random_flip", 0.05, seed=2)
    result = label_locked_defense(poisoned.dataset, seed=0, copies=2)
    assert len(result.dataset) == 3 * len(data)
    assert np.array_equal(result.dataset.labels, np.tile(poisoned.dataset.labels, 3))
    found = detection_metrics(result.replaced, poisoned.modified)
    assert found["precision"] > 0.9 and found["recall"] > 0.9


def test_recovery_rate():
    assert recovery_rate(0.94, 0.90, 0.92) == pytest.approx(0.5)
    assert recovery_rate(0.94, 0.90, 0.95) == 1.0
    assert recovery_rate(0.94, 0.90, 0.80) == 0.0
    assert recovery_rate(0.90, 0.90, 0.95) is None


def test_contest_rows(data):
    rows = run_contest(data, data, seeds=[0], epochs=2)
    assert {row["defense"] for row in rows} == {"shift_only", "label_locked"}
    assert len(rows) == 2 * len(ATTACKS)


def test_png_encoding():
    image = np.linspace(0, 1, 12).reshape(3, 4)
    png = encode_png(image)
    start = png.index(b"IDAT")
    size = struct.unpack(">I", png[start - 4 : start])[0]
    raw = zlib.decompress(png[start + 4 : start + 4 + size])
    assert raw[1:5] == np.round(image[0] * 255).astype(np.uint8).tobytes()


def test_cli_pipeline(tmp_path, data, capsys):
    clean = str(save_dataset(data, tmp_path / "clean"))
    bad, fixed = str(tmp_path / "bad.npz"), str(tmp_path / "fixed.npz")
    page = tmp_path / "report.html"
    flip = ["--attack", "random_flip", "--budget", "0.3"]
    assert main(["poison", clean, *flip, "-o", bad]) == 0
    assert np.load(tmp_path / "bad.truth.npy").sum() == 180
    audit = ["audit", bad, "--html", str(page), "--repaired", fixed]
    assert main([*audit, "--fail-above", "0.1"]) == 3
    assert "data:image/png" in page.read_text(encoding="utf-8")
    assert main(["train", fixed, "--test", clean]) == 0
    assert "test accuracy" in capsys.readouterr().out
    assert main(["audit", str(tmp_path / "missing.npz")]) == 2


@pytest.fixture
def server(data):
    poisoned = poison(data, "random_flip", 0.1).dataset
    instance, url = create_server(poisoned, port=0)
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    yield url
    instance.shutdown()
    instance.server_close()


def request(url, path, body=None, token=None, host=None):
    base, own = url.split("/?token=")
    headers = {"X-Token": own if token is None else token}
    if host:
        headers["Host"] = host
    payload = None if body is None else json.dumps(body).encode()
    call = urllib.request.Request(base + path, payload, headers)
    try:
        with urllib.request.urlopen(call) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_server_review_flow(server, tmp_path):
    assert request(server, "/api/samples")[0] == 400
    status, body = request(server, "/api/audit", {})
    assert status == 200 and json.loads(body)["flagged"] > 0
    item = json.loads(request(server, "/api/samples?page=0")[1])["items"][0]
    choice = {"index": item["index"], "action": "drop"}
    assert json.loads(request(server, "/api/decide", choice)[1])["reviewed"] == 1
    path = tmp_path / "out.npz"
    path.write_bytes(request(server, "/api/export")[1])
    assert item["index"] not in np.load(path)["source_index"]


def test_server_rejects_bad_requests(server):
    assert request(server, "/", token="wrong")[0] == 403
    assert request(server, "/", host="evil.example")[0] == 403
    assert request(server, "/api/audit", {}, token="")[0] == 403
    request(server, "/api/audit", {})
    for bad in (
        {"index": -1, "action": "drop"},
        {"index": 0, "action": "explode"},
        {"index": 0, "action": "relabel", "label": 12},
        {"index": "0", "action": "drop"},
        [],
    ):
        assert request(server, "/api/decide", bad)[0] == 400
