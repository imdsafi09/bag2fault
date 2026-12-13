# bag2fault

**Find out what breaks your SLAM before a real robot does.**

Your SLAM works on your recording. But what if the laser's clock is 50 ms off, every second scan
gets lost, or a wheel slips? bag2fault takes a good ROS 2 bag and makes damaged copies of it, each
with one fault of a known strength. Run your SLAM on the copies, and get a table of what it can
take.

![Error of a small SLAM for six faults](docs/limits.png)

## Try it

No ROS 2 needed. The repository comes with a simulated recording and a very small SLAM:

```bash
git clone https://github.com/imdsafi09/bag2fault
cd bag2fault
pip install -e ".[demo]"

python -m bag2fault.demo demo/office                                    # a recording
bag2fault demo/office --standard                                        # 24 damaged copies
python examples/small_slam.py demo/office demo/office_faults results    # run a SLAM on each
bag2fault-score demo/office_faults results --truth demo/office_truth.tum
```

```
What it can take
  clock           still works at 200 ms, the strongest tried
  drop            still works at 90%, the strongest tried
  burst           still works at 8 s, the strongest tried
  block           works up to 60 deg, fails at 120 deg
  slip            still works at 100%, the strongest tried
  gyro            still works at 5 deg/s, the strongest tried
```

So this small SLAM hardly needs its wheels, because the laser corrects it ten times a second. But
cover a third of the laser, and it gets lost in the corridors. These numbers are from a simulated
building with clean scans. Expect a real robot to be harder.

## What slam_toolbox can take

The same 24 copies, run through the real [slam_toolbox](https://github.com/SteveMacenski/slam_toolbox)
2.8.5 in ROS 2 Jazzy:

![Error of slam_toolbox for five faults](docs/slam_toolbox.png)

| Fault | Result |
|---|---|
| nothing | 0.04 m off |
| laser clock ahead | works up to 100 ms, **no position at all at 200 ms** |
| scans missing | still works with 90 % lost, or with gaps of 8 s |
| laser blocked in front | works up to 60 degrees, fails at 120 (1.1 m off) |
| wheel slip | works up to 50 %, fails at 100 % (2.5 m off) |
| gyroscope | no effect, because slam_toolbox does not use an IMU |

Two things worth knowing if you use it:

- **A laser clock that is ahead can stop it completely.** Each scan waits for odometry with the same
  time stamp, and by default only one scan may wait (`scan_queue_size: 1`). The next scan then
  pushes it out, and none is ever used. With `scan_queue_size: 10`, the 200 ms copy works, at
  0.19 m off. A clock that is 200 ms *behind* works either way, at 0.21 m.
- **The front of the laser matters more than the back.** With 120 degrees blocked at the back
  instead, it is only 0.27 m off. In a corridor, the far end is what shows how far you have driven.

This is one simulated building, with standard settings apart from the robot's base frame and the
laser's range. The error is that of the live position while driving. Runs near the limit were
repeated, and gave the same result to within 1 cm. To run it yourself:

```bash
python3 examples/run_slam_toolbox.py slam_results original=demo/office demo/office_faults/*/
bag2fault-score demo/office_faults slam_results --truth demo/office_truth.tum
```

## Use your own recording and SLAM

**1. See what can be damaged, then make the copies.**

```bash
bag2fault my_bag
bag2fault my_bag --clock 20,50,100 --drop 50,80 --slip 25
```

**2. Run your SLAM on each copy** and save its path as a
[TUM file](https://github.com/MichaelGrupp/evo/wiki/Formats) with the same name. Also run it on
the undamaged bag, as `original.tum`.

```bash
for copy in my_bag_faults/*/; do
  name=$(basename "$copy")
  # start your SLAM here, with use_sim_time, and record its path
  ros2 bag play "$copy" --clock
  # save the path as results/$name.tum (evo can do this)
done
```

**3. Compare.**

```bash
bag2fault-score my_bag_faults results --truth truth.tum --limit 0.5 -o limits
```

A run fails if its path is more than `--limit` metres off, or covers less than 90 % of the drive.
No true path? Leave `--truth` out, and the copies are compared with your own `original.tum`.

## The faults

| Option | What happens | On a real robot |
|---|---|---|
| `--clock 50` | the laser's time stamps are 50 ms ahead (`--clock=-50` for behind) | no time synchronisation |
| `--jitter 10` | its time stamps are shaky, by 10 ms | stamped on arrival by a busy computer |
| `--drop 50` | 50 % of the scans go missing, one by one | poor network, full queues |
| `--burst 2` | all scans go missing for 2 s, about every 20 s | overload, bad cable |
| `--block 120` | 120 degrees of the laser's view are gone | dirt, something mounted in front |
| `--slip 25` | wheels count 25 % too much on slippery patches (3 s long, about every 12 s) | wet or smooth floor |
| `--gyro 1` | the gyroscope reads 1 deg/s too high on every axis | cheap or warm sensor |
| `--accel 0.2` | the accelerometer reads 0.2 m/s² too high on every axis | the same |
| `--gyro-noise 2` | noise of 2 deg/s on every reading | vibration |
| `--accel-noise 0.5` | noise of 0.5 m/s² on every reading | vibration |

`--on TOPIC` damages another sensor than the laser, such as a camera (not for `--block`).
`--block-at 90` moves the blocked part to the left. `--seed 2` rolls the dice again. Give several
strengths separated by commas. `bag2fault -h` lists everything.

**What you can rely on**

- Only the topics named in `faults.json` change. Every other message is copied byte for byte.
- A stronger fault is the same damage, only more of it. The scans lost at 20 % are also lost at
  50 %, so you compare strengths and not luck.
- Slip is added up as real odometry would do it, so one slip leaves a lasting mistake. `/odom` and
  `/tf` always agree.
- Your recording is only read, never changed.

## Know the limits

- **One fault at a time.** Real trouble often comes in pairs.
- **A clock error also counts as a path error.** If the laser's clock is 100 ms ahead and the robot
  drives 1 m/s, the robot is 10 cm from where your SLAM says it is. That is a real effect, not a
  scoring mistake.
- **Most SLAM systems differ a little from run to run.** When a result is close to the limit, run
  it again.
- **Blocked means "no measurement" (NaN) in scans.** An object close to the laser may give short
  readings instead.
- **Other sensors still know the truth.** `--slip` does not change `/joint_states`, and `--gyro`
  does not change an orientation that the IMU worked out itself.
- **Take out old answers first.** If the bag holds the `map` transform of an earlier SLAM run, it
  will get in the way when you play it, damaged or not.
- **Each copy is as large as the bag.** ROS 1 bags need `rosbags-convert` first.

## Part of a toolkit

- [bag2fleet](https://github.com/imdsafi09/bag2fleet) splits one robot's recording into several
  robots.
- [fleet-radio](https://github.com/imdsafi09/fleet-radio) only lets messages through when the
  robots are in range.
- [fleet-score](https://github.com/imdsafi09/fleet-score) scores a whole team of robots.

## How it is tested

Damage of a known size must come out exactly, and everything else must stay the same, on bags in
both storage formats. Slip is compared with putting the whole drive together again step by step,
and the path error with evo.

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
