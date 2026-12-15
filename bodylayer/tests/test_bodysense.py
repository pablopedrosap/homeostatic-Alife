import numpy as np
import pytest

pytest.importorskip("mujoco_playground")
torch = pytest.importorskip("torch")

from bodylayer.bodysense import model as M  # noqa: E402
from bodylayer.bodysense import simdata as S  # noqa: E402


@pytest.fixture(scope="module")
def life():
    m, pid = S.build_model()
    rng = np.random.default_rng(0)
    body = S.sample_body(rng)._replace(strength=np.array([1, 0.5, 1, 1, 1, 1.0]), payload=0.2)
    return S.simulate(m, pid, body, 60.0, rng)


def test_record_shapes_and_physical_ranges(life):
    obs, truth = life
    assert obs["q"].shape == (60.0 / S.REC_DT, 6) == truth["temp"].shape
    assert np.all(truth["temp"] >= 17.0) and np.all(truth["temp"] < 120.0)
    assert np.all(obs["sensor_temp"] == np.round(obs["sensor_temp"]))     # whole degrees, like the servo
    assert truth["torque_limit"][:, 1].max() <= 0.5 * S.NOMINAL.tau_peak + 1e-6   # the weak motor is weak


def test_features_and_model_shapes(life):
    obs, truth = life
    batch = {k: v[None] for k, v in obs.items()}
    x = M.features(batch, np.ones(1))
    assert x.shape == (1, obs["q"].shape[0], 6 * 13 + 1) and np.isfinite(x).all()
    y = M.BodySense(x.shape[-1])(torch.from_numpy(x))
    assert y.shape == (1, obs["q"].shape[0], 19)
    assert M.targets({k: v[None] for k, v in truth.items() if k != "torque_limit"}).shape == (1, obs["q"].shape[0], 19)
