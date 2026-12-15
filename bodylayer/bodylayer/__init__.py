"""bodylayer: motor heat, derating and wear for simulated robots (JAX)."""

from bodylayer.thermal import LEGACY_NORMALISED, MotorThermal, heat_step, target_temp, torque_limit

__all__ = ["MotorThermal", "heat_step", "target_temp", "torque_limit", "LEGACY_NORMALISED"]
