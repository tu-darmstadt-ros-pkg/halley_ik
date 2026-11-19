# halley_ik_moveit

`halley_ik_moveit` provides the MoveIt kinematics plugin `halley_ik_moveit/HalleyIkPlugin`.
It runs the QuIK solver of [`halley_ik`](../halley_ik) with restart search, consistency
limits, solution callbacks, approximate solutions and FK. Solutions always lie within the
joint limits. The plugin does not check self-collision and can be called concurrently.

## Comparison

`searchPositionIK` with a 5 ms timeout on five robots: a kinematic-only model of the Athena
arm, open_manipulator_p, kuka_iiwa7, kuka_kr6 and kinova_jaco. Values are means over the
robots, the unreachable max is the largest over them.

| Plugin | Success % | Mean µs | Seed distance rad | Unreachable max µs | Tracking mean µs | Tracking jumps % |
|---|---|---|---|---|---|---|
| HalleyIkPlugin | 100.0 | 25 | 4.39 | 5049 | 1 | 0.21 |
| HalleyIkPlugin closest | 100.0 | 5005 | 3.54 | 5050 | 24 | 0.08 |
| HalleyIkPlugin auto | 100.0 | 190 | 3.69 | 5055 | 2 | 0.11 |
| KDL | 84.4 | 1969 | 4.88 | 8742 | 163 | 0.29 |
| TRAC-IK | 99.9 | 224 | 4.53 | 5178 | 29 | 0.22 |
| TRAC-IK Distance | 100.0 | 5031 | 3.57 | 5042 | 5028 | 0.06 |
| pick_ik | 69.1 | 3619 | 4.63 | 7347 | 1023 | 0.48 |

- Success, mean time and seed distance: 1000 reachable FK targets per robot from random seeds.
  A success lies within the joint limits and within 1 mm and 1 mrad of the target. Seed
  distance is the joint space norm from seed to solution, continuous joints over their
  shortest turn.
- Unreachable: 200 targets per robot at 1.2 times the reach. No plugin returned a solution.
- Tracking: 20 joint space paths per robot of 200 steps of about 5 mm, seeded with the
  previous solution. A jump moves a joint by more than 0.25 rad in one step.
- HalleyIkPlugin closest sets `search.closest_to_seed_time` to the timeout. When tracking it
  returns after one solve near the seed, in 25 µs instead of 5 ms.
- HalleyIkPlugin auto sets `search.closest_to_seed_patience` to 20. The ik_bench README
  has a sweep over the patience.
- KDL is `kdl_kinematics_plugin/KDLKinematicsPlugin` (moveit_kinematics 2.15.2), TRAC-IK is
  `trac_ik_kinematics_plugin/TRAC_IKKinematicsPlugin` 2.2.0 with `solve_type` Speed or
  Distance, pick_ik is `pick_ik/PickIkPlugin` 1.1.3 in global mode with 1 mm and 1 mrad
  thresholds. Each runs with its defaults otherwise.

Measured 2026-11-19 on ROS 2 Lyrical and an AMD Ryzen 9 9950X, pinned to 4 CPUs. Times vary by about 20%
under load.

## Configuration

`kinematics.yaml`, with the defaults:

```yaml
arm:
  kinematics_solver: halley_ik_moveit/HalleyIkPlugin
  kinematics_solver_timeout: 0.05
  search:
    max_restarts: -1              # -1 restarts until the timeout
    closest_to_seed_time: 0.0     # s, 0 returns the first accepted solution
    closest_to_seed_radius: 0.1   # rad, joint distance that ends the search early
    closest_to_seed_patience: 0   # solves without a closer solution that end the search, 0 off
  quik:
    exit_tolerance: 1.0e-5
    max_consecutive_grad_fails: 2
    lambda_squared: 0.0
    weighted_pseudoinverse: false
    optimize_manipulability: false
```

Every [`SolverOptions`](../halley_ik/README.md#options) field except `algorithm`,
`free_rotation_axis` and the dynamic limits is a `quik.*` parameter with the same default.
The exception is `max_consecutive_grad_fails`, which is 2 instead of 10 because a restart
beats waiting out a stalled solve. An integer is accepted for a double parameter. Any other
type mismatch fails `initialize`.

## Behaviour

- `getPositionIK` runs one local solve from the seed.
- `searchPositionIK` solves from the seed, then from restart seeds until the timeout or
  `max_restarts`. Restart k starts at `seed + a_k (random - seed)`, with `a_k` growing from
  0.1 to 1 over the first eleven restarts, so early restarts stay near the seed.
- A solution is accepted when every joint is within `consistency_limits` of the seed and the
  solution callback returns `SUCCESS`. With `consistency_limits`, every solve and restart
  seed stays inside `seed ± limit`, intersected with the joint limits. A seed outside the
  joint limits then fails at once with `NO_IK_SOLUTION`.
- With `search.closest_to_seed_time` or `search.closest_to_seed_patience` above 0, the
  search continues after the first accepted solution and returns the accepted solution
  nearest the seed. It ends when `closest_to_seed_time` has passed since the call, or after
  `closest_to_seed_patience` solves in a row without a closer solution. Without a time it
  ends at the timeout at the latest. A solution within `search.closest_to_seed_radius` (Euclidean, rad) ends
  the search at once, so Cartesian path waypoints return after one solve.
- With `return_approximate_solution`, a failed solve or search returns the configuration
  with the lowest twist error if that error is below 0.1. Among those within 1e-3 of it,
  the one nearest the seed wins. It must still pass the consistency limits and the callback.
- A continuous joint comes back in the turn nearest the seed,
  `seed + remainder(q - seed, 2 pi)`. Consistency limits and the callback see that value.
- The joint bounds are MoveIt's, including `joint_limits.yaml` overrides.
- Group joints off the base to tip chain, such as gripper fingers, return at their seed
  values. Configure IK on the arm group, not on an arm plus gripper group: MoveIt takes the
  group's last link as the tip, so a gripper joint above it would move with the arm.
- An uninitialized plugin and wrong size or non-finite seeds and consistency limits, or negative consistency limits, give
  `INVALID_ROBOT_STATE`, a non-finite pose `INVALID_GOAL_CONSTRAINTS` and a non-finite
  timeout `FAILURE`. A failed `getPositionIK` leaves `solution` untouched.

## Limits

- One tip frame. Every movable joint between base and tip must be a single variable, non-mimic
  joint of the group.
- 6D pose targets only. `position_only_ik` is not supported.
- No `IKCostFn` support. MoveIt's default overload logs an error and fails.
- `setRedundantJoints` logs an error and returns false.
- `getPositionFK` uses Pinocchio for the tip and a `moveit::core::RobotState` per call for
  other links.

## Tests

```bash
colcon test --packages-select halley_ik_moveit
```

`test_moveit_plugin` runs on Panda and on `athena_arm_simplified.urdf` from halley_ik. It
checks FK against MoveIt's `RobotState`, IK against plugin FK, concurrent search, input
validation, singular and joint limit targets, and the search parameters.
`test_moveit_integration` loads the plugin through `RobotModelLoader` and drives it through
`RobotState::setFromIK`, `computeCartesianPath`, `IKConstraintSampler` and cached solver
instances used from 4 threads. The tests need `moveit_resources_panda_description`,
`moveit_resources_panda_moveit_config` and `moveit_ros_planning`.
