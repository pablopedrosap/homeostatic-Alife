"""Train a body variant of a Playground task with Playground's own RSL-RL trainer.

    python -m bodylayer.train --env=SO101PickCube-Body-aware --logdir=runs/aware [--overrides='{"nworld": 64}']

Same flags as `playground train rsl_rl`; this only registers the body variants first.
"""

from absl import app

import bodylayer.integrations.playground as bp

bp.register_all()

from mujoco_playground.rl.rsl_rl import train  # noqa: E402

if __name__ == "__main__":
    app.run(train.main)
