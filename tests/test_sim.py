import numpy as np
import pytest

from tabby_senses.detectors import LightGBMDetector, Replay, ResidualThreshold, context_sample
from tabby_senses.features import FEATURES
from tabby_senses.metrics import summary
from tabby_senses.scene import load_model
from tabby_senses.sensors import Fault, JointSensors
from tabby_senses.sim import SHELF_SPOTS, Episode, make_episodes, plan_joints, run


def test_every_shelf_spot_is_reachable():
    plan = plan_joints(load_model(), SHELF_SPOTS)
    assert plan.shape == (8, 6)


def test_actuators_are_torque_motors():
    m = load_model()
    assert np.allclose(m.actuator_biasprm, 0.0)
    assert np.allclose(m.actuator_gainprm[:, 0], 1.0)


@pytest.mark.parametrize("kind,mag", [("drift", 0.01), ("offset", 0.02), ("stuck", 0.0), ("noise", 0.01)])
def test_faults_only_touch_the_primary_encoder_of_one_joint(kind, mag):
    rng = np.random.default_rng(0)
    s = JointSensors(Fault(kind, 2, 1.0, mag), rng)
    q = np.zeros(6)
    tau = np.zeros(6)
    p0, b0 = s.read(0.5, q, tau)
    assert np.abs(p0).max() < 1e-3
    s.read(1.1, q, tau)  # fault has started (a stuck encoder freezes here)
    q2 = q + 0.1
    p1, b1 = s.read(3.0, q2, tau)
    err = np.abs(p1 - q2)
    assert err[2] > 5e-4 or kind == "noise" and err[2] > 0
    assert np.delete(err, 2).max() < 1e-3
    assert np.abs(b1 - q2).max() < 1e-3


def test_backup_carries_backlash_bias_under_load():
    s = JointSensors(Fault(), np.random.default_rng(1))
    q = np.zeros(6)
    _, b = s.read(0.0, q, np.full(6, 20.0))
    assert np.all(b > 1e-3)


def _fault_episode(kind="stuck", joint=0, onset=1.5, mag=0.0):
    base = make_episodes(1, seed=3)[0]
    return Episode(seed=base.seed, fault=Fault(kind, joint, onset, mag), spots=base.spots[:3])


def test_healthy_arm_places_parcels_precisely():
    ep = make_episodes(1, seed=3, healthy_prob=1.0)[0]
    ep = Episode(ep.seed, ep.fault, ep.spots[:3])
    res = run([ep], mode="primary")
    assert res.reach_err.max() < 1e-3


def test_stuck_base_encoder_ruins_placement_and_oracle_saves_it():
    ep = _fault_episode("stuck", 0, 1.5)
    bad = run([ep], mode="primary").reach_err[0, -1]
    good = run([ep], mode="oracle").reach_err[0, -1]
    assert bad > 0.02
    assert good < 0.01


def test_detector_loop_makes_one_call_per_tick_and_switches():
    ep = _fault_episode("offset", 1, 1.5, 0.04)

    class Always:
        name = "always"

        def predict_proba(self, X):
            assert X.shape == (6, len(FEATURES))
            p = np.zeros(len(X))
            p[1] = 1.0
            return p

    res = run([ep], mode="detector", detector=Always(), tick_steps=50, confirm=2, log_rows=True)
    assert res.detector_calls == len(res.rows)
    assert np.isfinite(res.switch_t[0, 1])
    assert np.isinf(np.delete(res.switch_t[0], 1)).all()
    s = summary([ep], res)
    assert s["faults_caught"] == 1


def test_threshold_and_lightgbm_fit_on_logged_rows():
    eps = make_episodes(6, seed=5, healthy_prob=0.0)
    eps = [Episode(e.seed, e.fault, e.spots[:4]) for e in eps]
    res = run(eps, mode="primary", log_rows=True)
    X, y = np.concatenate(res.rows), np.concatenate(res.labels)
    assert X.shape[1] == len(FEATURES) and y.sum() > 0
    Xc, yc = context_sample(X, y, 200)
    for det in (ResidualThreshold().fit(Xc, yc), LightGBMDetector().fit(Xc, yc)):
        p = det.predict_proba(X)
        assert p.shape == (len(X),)


def test_replay_checks_row_count():
    r = Replay([np.zeros(6)])
    with pytest.raises(ValueError):
        r.predict_proba(np.zeros((12, len(FEATURES))))


def test_tabpfn_detector_waits_out_rate_limits(monkeypatch):
    from tabby_senses import detectors as D

    det = D.TabPFNAPIDetector.__new__(D.TabPFNAPIDetector)
    det.usage = D.UsageLog()
    det.MIN_INTERVAL_S = 0.0
    calls = {"n": 0}

    class Fake:
        def predict_proba(self, X):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Fail to call predict: [HTTP 429] Rate limit exceeded. Retry in 0s..")
            return np.tile([0.3, 0.7], (len(X), 1))

    det.model = Fake()
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    p = det.predict_proba(np.zeros((6, len(FEATURES))))
    assert np.allclose(p, 0.7) and calls["n"] == 2
    assert det.usage.events[0]["op"] == "retry"


def test_lightgbm_can_split_a_tiny_context():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(32, len(FEATURES)))
    X[:, 0] = np.arange(32) % 6
    y = (X[:, 2] > 0).astype(int)
    det = LightGBMDetector().fit(X, y)
    assert det.min_child_samples == 2
    trees = det.model.booster_.dump_model()["tree_info"]
    assert any(t["num_leaves"] > 1 for t in trees)
    big = LightGBMDetector().fit(np.tile(X, (32, 1)), np.tile(y, 32))
    assert big.min_child_samples == 20
