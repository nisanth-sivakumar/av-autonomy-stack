# AV Autonomy Stack

[![CI](https://github.com/nisanth-sivakumar/av-autonomy-stack/actions/workflows/ci.yml/badge.svg)](https://github.com/nisanth-sivakumar/av-autonomy-stack/actions/workflows/ci.yml)
[![Offline scenarios](https://github.com/nisanth-sivakumar/av-autonomy-stack/actions/workflows/nightly.yml/badge.svg)](https://github.com/nisanth-sivakumar/av-autonomy-stack/actions/workflows/nightly.yml)

A perception → planning → control stack that drives a Tesla Model 3 in CARLA 0.9.15 through
ROS 2 Humble: three interchangeable planners (road graph, lattice, road-constrained MPPI), a
behavior layer that follows and overtakes by changing lanes, and two controllers (Python Pure
Pursuit and a C++ LTV MPC on OSQP). Unit tests run on every push, and 30 closed-loop
scenarios that run the real nodes without CARLA run nightly. The stack is validated in CARLA
against written pass criteria.

![Demo: MPPI passes a partially blocking car, then follows a lead car](media/demo.gif)

## Results

**In CARLA** (Town10HD_Opt, each run against written pass criteria):

| | Before (May 2026 bags) | Now |
|---|---|---|
| MPPI collisions | 7 of 7 runs | **0** while driving, in every validation run since 2026-11-05 |
| Junction corner-cutting, max | 0.77 m | **0.36–0.40 m** (Pure Pursuit), **0.25–0.36 m** (MPC) |
| Lane-offset estimate, mean \|error\| | 0.68 m | **0.22 m** |

| CARLA run (2026-11-07, Pure Pursuit) | road_graph | lattice | mppi |
|---|---|---|---|
| Empty road (~480 m with junction turns): CTE mean / max | 0.07 / 0.36 m | 0.07 / 0.36 m | 0.07 / 0.40 m |
| Car parked in the lane centre | stops, gap 2.9 m | stops, 3.4 m | stops, 3.2 m |
| Car 1.0 m into the lane | stops, 3.2 m | **passes**, 0.68 m body clearance | **passes**, 0.40 m |
| Lead car at 1 m/s, then parks | follows, stops ~4 m behind | same | same |
| Goal ~370 m away by A* | 1.30 m short | 1.28 m short | 1.27 m short |

Overtaking (2026-11-08, Pure Pursuit): lattice and MPPI pass a slow lead by changing lanes, stay
behind when the other lane is occupied, abort when a car closes in from behind, and never change
into an oncoming lane (8/8 runs, 0 collisions). With the MPC (2026-11-09), the car made 8 lane
changes in CARLA, past slow and parked cars, with 0 collisions while driving. **The MPC has
never aborted a lane change in CARLA**; its abort has only been tested offline (see below). The
goal stop now ends within 0.1 m offline (4.0.5; not yet re-measured in CARLA).

**MPC vs Pure Pursuit:**

In CARLA (9 runs, 2026-12-26, code in commit 718a45a):

| | Pure Pursuit, legacy (baseline) | C++ LTV MPC | Pure Pursuit, rear axle, not retuned |
|---|---|---|---|
| Mean tracking error | 0.070–0.073 m | **0.041–0.043 m** (40% lower) | 0.092–0.094 m |
| Max tracking error | 0.36–0.37 m | 0.25–0.36 m | 0.58–0.59 m |
| Steering-command rate RMS | 0.106–0.111 /s | **0.035–0.087 /s** | 0.088–0.095 /s |
| Lane invasions | 0 | 0 | 1 per run |

At a 5 m/s target (6 runs, 2026-12-26, code in commit 64ad913), next to the same planners at 3 m/s:

| | Pure Pursuit, legacy, 3 m/s | Pure Pursuit, legacy, 5 m/s | C++ LTV MPC, 3 m/s | C++ LTV MPC, 5 m/s |
|---|---|---|---|---|
| Mean tracking error | 0.070–0.073 m | 0.070–0.076 m | 0.041–0.043 m | **0.045–0.050 m** (32% lower) |
| Max tracking error | 0.36–0.37 m | 0.35 m | 0.25–0.36 m | **0.31–0.33 m** |
| Steering-command rate RMS | 0.106–0.111 /s | 0.178–0.181 /s | 0.035–0.087 /s | **0.053–0.134 /s** |
| Lane invasions | 0 | 0 | 0 | 0 |
| Speed in the turns | 2.67 m/s | 4.53 m/s | 2.67 m/s | 4.52–4.53 m/s |
| Peak lateral acceleration | 0.67–0.68 m/s² | 1.93–1.94 m/s² | 0.72–0.79 m/s² | 2.07–2.17 m/s² |

Offline:

| | Pure Pursuit (legacy) | C++ LTV MPC |
|---|---|---|
| Offline scenarios passed, CARLA geometry (5 seeds) | 25–28/30 | **30/30** in all 5 |
| Offline scenarios passed, legacy geometry (5 seeds + 1 repeat) | **30/30** in all 5 | 27–29/30, 2 collisions |
| Offline max / mean CTE vs plan | 0.60 / 0.127 m | **0.30 / 0.030 m** |
| Randomized sweep (300 runs) | 294/300, 0 collisions | 294/300, 0 collisions |
| Compute p99 (50 ms control period) | 0.09 ms | 0.38 ms |

CARLA rows: nine empty-road runs, one per planner (road_graph, lattice, MPPI) and controller,
from the same commit on the same Town10HD_Opt route: from the default spawn point to a goal at
(102.4, −65.2), 470–473 m with junction turns (R ≈ 14 m), at a 3 m/s target. All nine reached the
goal with 0 collisions. The baseline is the legacy Pure Pursuit (2.875 m, steering about the
reported centre), as tuned and validated in CARLA. The MPC's mean tracking error is 40% lower,
averaged over the three planners (38.8% with road_graph, 39.3% with lattice, 43.2% with MPPI). Its
max error is lower with road_graph and lattice (0.25 vs 0.36–0.37 m), but level with the
baseline with MPPI (0.360 vs 0.359 m), so there is no overall max-error improvement. Its steering
rate is lower with every planner; the highest, 0.087 /s, is with MPPI. The third column is Pure
Pursuit about the rear axle (`pp_model:=rear_axle`, 3.005 m, the MPC's vehicle model) with the
legacy lookahead tuning, not retuned on this route. It tracks worse than the legacy one: its max
error and its one lane invasion per run are in the last right turn before the goal. Why it does
worse in CARLA hasn't been diagnosed.

**Both controllers were tuned at 3 m/s**, and nothing was retuned for the 5 m/s runs
(`TARGET_SPEED=5.0`, which sets the controller's `target_speed` and the planner's
`behavior_target_speed` together). Same route and goal; all six reached the goal with 0
collisions. The MPC's mean error is lower with every planner, by 32% averaged over the three
(27.8% with road_graph, 27.8% with lattice, 40.4% with MPPI), down from 40% at 3 m/s: its own
mean error rose from 0.041–0.043 to 0.045–0.050 m, while Pure Pursuit's stayed at 0.070–0.076 m.
Its max error is lower with every planner at 5 m/s (0.31–0.33 vs 0.35 m), MPPI included. The
steering rate rose for both; the MPC's highest, 0.134 /s, is with MPPI. Neither controller slows
for turns: the speed in the turns is the cruise speed, which settles about 10% under the target
(2.67 m/s at 3, 4.53 m/s at 5). Turns are where the curvature from the yaw rate exceeds 1/25 m⁻¹;
lateral acceleration is speed × yaw rate, both smoothed over 0.5 s of simulated time. Both
measures skip the first 3 s of motion and the last 20 m before the car stops (here, the goal)
(`analyze_run.py`: `Speed in turns`, `Peak lateral accel`).

Tracking error is measured against the plan while moving, from 3 s after the start to the
controller's last command (`analyze_run.py`: `Mean |CTE| tracking`, `Max |CTE| tracking`). The
steering rate is in steering-command units (1.0 = 70° at the wheel) per simulated second.
Offline rows: the same plans, in the sim with CARLA's vehicle
geometry, which is also the MPC's own vehicle model. Pass counts are over five runs with
`--noise-seed 1` to `5`. The seed fixes the perception noise and MPPI's sampling, but runs
still don't repeat exactly: the sim and the nodes aren't in lockstep, so ROS timing varies.
Treat them as five samples, not reproducible results.

Each controller does best on the sim geometry its own model assumes. On Pure Pursuit's
(`legacy`: 2.875 m, steering about the reported point), the MPC failed lattice `overtake_abort`
in 5 of 6 runs, and in 2 of them (both seed 1) touched the passing car (side clearance −0.05 and
−0.02 m). The cause is overshoot after the abort. Aborts start with the car 0.7–1.0 m across,
but it keeps moving out for about 1.5 s. In reruns with event logging, the MPC with lattice on
this geometry peaked at 1.69–1.95 m (5 of 6 runs beyond 1.73 m, where it overlaps a car in the
next lane) around when the passing car came alongside, and collided in 2 more runs (both seed
1). Pure Pursuit on the same geometry peaked at 1.17–1.31 m, and the MPC on its own geometry at
0.91–1.42 m. The other failures are `partial` (stopped beside the parked car instead of passing
it) and, for Pure Pursuit on CARLA geometry, `tight` (max CTE 0.60–0.62 m, limit 0.6 m).

## Architecture

```mermaid
flowchart LR
    CARLA[CARLA 0.9.15<br/>Windows host] <-->|carla-ros-bridge| B((ROS 2))
    B -->|odometry, segmentation image, /clock| P[perception_node<br/>objects + velocity,<br/>lane offset]
    P -->|/perception/objects| PL[planner_node<br/>A* route · behavior layer ·<br/>road_graph / lattice / MPPI]
    B -->|odometry| PL
    PL -->|/planning/trajectory| C[controller<br/>Pure Pursuit (Python)<br/>or LTV MPC (C++)]
    P -->|/perception/objects| C
    C -->|vehicle_control_cmd| B
```

Each node is a thin ROS wrapper around a ROS-free module, and the unit tests target those
modules. All nodes run on simulated time.

## Bugs found by validation

- **MPPI's obstacle cost was discontinuous** at the clearance radius and only looked at the
  closest waypoint: the optimum sat on the boundary and the swerve came too late for the car to
  follow (an offline collision). One of several MPPI bugs behind the early CARLA collisions.
- **A bridge exception froze the whole world.** The DVS camera used `numpy.bool` (removed in
  NumPy 1.24); the exception killed the bridge's synchronous tick thread, and nothing else ticks
  CARLA in synchronous mode.
- **The lattice planner walked the car onto the kerb** in junction turns: each plan restarted
  from the car's tracking error, so cutting the corner compounded. Fixed with plan continuity.
- **The CTE metric overstated corner-cutting by ~0.7 m** by extrapolating the plan's first
  segment backwards; the "1.4 m" junction error was really 0.77 m.
- **The MPC's reference was wrong at every curve entry and exit** (23° heading error on a car
  that was on the path): it extrapolated the road behind from the road ahead. The offline
  scenarios passed regardless; only CARLA showed it.
- **Stopping a run let the car drive on** into a wall: CARLA keeps applying the last command,
  the stop brake was published before discovery matched and never arrived, and scripted runs
  inherited SIGINT *ignored*. Both controllers now brake on shutdown.

## Setup

Needs Ubuntu 22.04 (or WSL2) with [ROS 2 Humble](https://docs.ros.org/en/humble/Installation.html).
CARLA is only needed to drive in the simulator, not to build, test or run the offline scenarios.

```bash
git clone https://github.com/nisanth-sivakumar/av-autonomy-stack.git ~/av-autonomy-stack
cd ~/av-autonomy-stack
./scripts/setup.sh              # ros-bridge submodule + local patch + rosdep (add --analysis for analyze_run.py)
./scripts/check.sh              # build + unit tests + 30 offline scenarios, both controllers (~9 min; --quick: build + tests)
```

`patches/ros-bridge-local.patch` relaxes the bridge's exact-CARLA-version check (client and
server are 0.9.15, the bridge commit targets 0.9.13), fixes the `pcl_recorder` build and the
DVS camera's `numpy.bool`, and keeps the synchronous tick loop alive on exceptions.

## Running in CARLA

Install the CARLA 0.9.15 Python client (`pip3 install --user carla==0.9.15`) and start
`CarlaUE4.exe` (0.9.15). The CARLA host address (`172.25.80.1`, the Windows host seen from
WSL2) is set in the perception and planner launch files.

```bash
source /opt/ros/humble/setup.bash && source carla_ros_ws/install/setup.bash
# terminal 1: the bridge
ros2 launch carla_ros_bridge carla_ros_bridge.launch.py host:=172.25.80.1 port:=2000 town:=Town10HD_Opt
# terminal 2 (any directory): spawn, perception, planner, controller, bag recording
./scripts/reset_run.sh mppi                       # road_graph | lattice | mppi; Ctrl+C to stop
./scripts/reset_run.sh mppi 30 -28.2              # ...and drive to a goal (x, y, ROS map frame)
CONTROLLER=mpc ./scripts/reset_run.sh lattice     # the C++ MPC instead of Pure Pursuit
TARGET_SPEED=5.0 ./scripts/reset_run.sh lattice   # cruise speed for planner and controller (tuned at 3.0)
python3 scripts/spawn_scenario.py partial --keep  # parked-car scenarios (spawn before the run)
python3 scripts/analyze_run.py bags/<run_dir>     # CTE, collisions, lane invasions, plots
```

## Testing without CARLA

```bash
./scripts/check.sh                                       # the full check (also runs nightly in CI)
python3 scripts/offline_sim/run_scenarios.py --rate 4    # the 30 closed-loop scenarios alone
python3 scripts/offline_sim/run_scenarios.py --rate 4 --noise-seed 1   # seeded noise (not fully repeatable)
python3 scripts/offline_sim/run_scenarios.py --sweep 100 --seed 2026 --rate 4 --jobs 3 --workdir /tmp/sw
```

The offline simulation runs the real nodes and launch files against a stub `carla` module
(a synthetic road with one or two lanes, parked and moving cars) and a kinematic vehicle with a
rendered segmentation camera. The scenarios cover curves, a tight junction-like turn, blocked and
partially blocked lanes, lead-car following, overtaking (free, blocked and aborted lane changes,
never into oncoming traffic) and stopping at a goal, for all three planners. The randomized
sweep draws variants of them and checks invariants (no collision, clearances, no oncoming lane
change).

| Scenario | road_graph | lattice | mppi |
|---|---|---|---|
| curve (R 30 m) / tight turn (R 10 m): max CTE | 0.16 / 0.36 m | 0.16 / 0.36 m | 0.17 / 0.37 m |
| car parked in the lane | stops, gap 3.0 m | stops, 3.4 m | stops, 3.1 m |
| car 1.0 m into the lane, on the curve | stops | **passes** | **passes** |
| lead at 1.5 m/s | follows at the 1 s gap | same | same |
| slow lead, free left lane | follows | **changes lanes, passes** | **changes lanes, passes** |
| ... other lane occupied / car closing in from behind | follows | no change / **aborts** | no change / **aborts** |
| slow lead, neighbour lane oncoming | follows | no change | no change |
| goal on the curve: stop error | +0.0 m | −0.1 m | +0.0 m |

## Key design decisions

- **Road-constrained MPPI.** Sampling steering sequences through a bicycle model failed on
  turns: most samples go straight, so the optimiser converged to "mostly straight". Optimising
  lateral offsets along the road-graph centre line keeps every sample on the road by construction.
- **Simulated perception with controlled noise.** Objects come from CARLA's ground truth plus
  Gaussian noise on position and velocity, so the planners and controllers are tested against
  noisy inputs without a detector in the loop. Lane offset is real vision on the segmentation
  camera.
- **Planner/controller separation.** Controllers follow `/planning/trajectory` and know nothing
  about the planner; the obstacle stop in the controller is the safety net if a plan is wrong.
- **Margins ordered on purpose:** ego half-width 1.08 m < controller corridor 1.35 m < lattice
  1.75 m < MPPI 1.95 m. If a planner's margin drops to the corridor, perception noise makes the
  controller brake beside obstacles the planner routes around.
- **Simulated time everywhere.** CARLA in synchronous mode runs about 2× real time; wall-clock
  timers made the planner and perception run at half rate.

## Known limitations

- **An abort late in a lane change has no lateral margin.** The behavior layer may abort until
  `abort_progress_max` = 0.5 of the way across, when the plan is already 1.75 m out. A car
  alongside in the target lane overlaps the ego from 1.73 m in the offline sim (about 1.34 m for
  two Model 3-sized cars in CARLA), before any overshoot after the abort. In every run so far,
  aborts started at 0.19–0.32 of the way across (offline); only Pure Pursuit has aborted in CARLA.
