# SO-101 day 1: from box to first thermal log

For one follower arm (6 × STS3215, 7.4 V or 12 V). About an afternoon for a first build.

## 0. Software (before the arm arrives)

```bash
pip install -e "bodylayer[dev,playground]"
pip install "playground[so101]==1.1.0"      # serial driver (rustypot) for the real arm
pip install "lerobot[feetech]"              # only for step 1 (assigning motor IDs)
```

## 1. Give each servo its ID, before assembly

New servos all answer to ID 1. Connect them one at a time to the controller board and assign IDs 1–6
(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper):

```bash
lerobot-find-port
lerobot-setup-motors --robot.type=so101_follower --robot.port=<port>
```

Label each servo with its number on tape. A servo mounted in the wrong joint means taking the arm apart.

## 2. Assemble

Follow the Hugging Face guide (https://huggingface.co/docs/lerobot/so101). Clean support material off
the printed parts first, and route cables before closing each joint.

## 3. Calibrate (Playground)

```bash
python -m mujoco_playground.robots.so101.real.get_ports --identify
python -m mujoco_playground.robots.so101.real.get_calibration --roles=follower
```

Middle pose: pan centred, upper arm vertical, elbow at 90° with the forearm level, wrist straight.

## 4. Watch it in simulation and for real

```bash
python examples/so101_hold.py --minutes 2          # simulated arm, motor temperatures over time
```

## 5. First thermal log (the calibration data)

Put a load in the gripper (a 200–300 g bottle), then let the logger alternate 8 min holding the middle pose
and 8 min with torque off, for an hour. It stops loading any servo that reaches 65 °C.

```bash
python tools/log_sts3215.py --port <port> --ids 1 2 3 4 5 6 --minutes 60 --out day1.csv
```

Measure a servo case with the infrared thermometer now and then and write the reading down: it checks
the servo's own sensor. Then:

```bash
python tools/fit_sts3215.py day1.csv --id 3 --stall-current <raw value from a 2-second blocked-horn test>
```

## 6. Gripper squeeze test (checks the v0 simulation finding)

In simulation, every trained pick-cube policy kept the gripper at full torque 99.8 % of the time: it
commands the jaw past the cube's width. This test asks what that costs a real STS3215.

1. Close the gripper on a cube or a wooden block by hand, with the torque off.
2. Run the squeeze for 15 minutes on and 10 minutes off. The logger stops it at 65 °C and waits for the
   servo to cool by 10 °C before loading again:

```bash
python tools/log_sts3215.py --port <port> --ids 6 --goal-offset -100 --load-min 15 --rest-min 10 \
    --minutes 50 --out squeeze.csv
```

Check the sign of the offset first: −100 raw steps must mean "more closed" on your arm. If the jaw opens,
use +100. The log shows how hot a gripper gets when held the way the simulated policies hold it, and it
is also calibration data for the gripper servo.

Playground's real-arm deployment uses the **vision** version of the task, which needs a USB wrist camera
on the SO-101's camera mount.

## Not yet verified on hardware

The logger's register names (`present_temperature`, `present_current`, `present_load`) follow rustypot's
STS3215 table and have not been run on a real servo. If a read fails, list the registers rustypot exposes
and adjust the names.
