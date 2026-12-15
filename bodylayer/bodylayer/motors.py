"""Parameter sets for real actuators.

Values marked UNCALIBRATED are placeholders with the right order of magnitude, to be replaced by a bench
fit (`bodylayer.calibrate`, `tools/log_sts3215.py`). Datasheet values are marked as such.
"""

from bodylayer.actuator import ActuatorParams
from bodylayer.thermal import MotorThermal
from bodylayer.wear import InsulationAging

# Feetech STS3215 (12 V), the servo in the SO-101 arm and many low-cost robots.
#   tau_peak 2.94 N m: datasheet stall torque, 30 kg cm (the same value MuJoCo Playground uses).
#   t_cutoff 70 deg C: the servo's default over-temperature protection (Max_Temperature_Limit register);
#     the real servo switches torque off there; a 5 deg C ramp before it keeps the simulation smooth.
#   tau_cont, time_const: UNCALIBRATED. Temperature is that of the servo's on-board sensor.
#   insulation: UNCALIBRATED, class B (130 deg C) winding with a 20,000 h rating.
STS3215_UNCALIBRATED = ActuatorParams(
    thermal=MotorThermal(tau_peak=2.94, tau_cont=1.0, time_const=300.0, t_ambient=25.0, t_max=70.0,
                         t_derate=65.0, t_cutoff=70.0),
    insulation=InsulationAging(life_rated=20_000 * 3600.0, t_rated=130.0, halving=10.0),
)
