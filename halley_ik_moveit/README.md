# halley_ik_moveit

`halley_ik_moveit` provides the MoveIt kinematics plugin `halley_ik_moveit/HalleyIkPlugin`.
It runs the QuIK solver of [`halley_ik`](../halley_ik) (Halley's method) with
restart search, consistency limits, solution callbacks, approximate solutions and FK.
Joint limits hold by projection. It does not check self-collision.

## Comparison

`searchPositionIK` with a 5 ms timeout on five robots: a kinematic-only model of the Athena
arm, open_manipulator_p, kuka_iiwa7, kuka_kr6 and kinova_jaco. Values are means over the
robots, the unreachable max is the largest over them.

| Plugin | Success % | Mean µs | Seed distance rad | Unreachable max µs | Tracking mean µs | Tracking jumps % |
|---|---|---|---|---|---|---|
| HalleyIkPlugin | 100.0 | 26 | 4.40 | 5068 | 2 | 0.20 |
| HalleyIkPlugin closest | 100.0 | 5006 | 3.54 | 5065 | 23 | 0.08 |
| KDL | 80.7 | 2141 | 4.86 | 8848 | 159 | 0.30 |
| TRAC-IK | 99.9 | 259 | 4.54 | 6700 | 38 | 0.19 |
| TRAC-IK Distance | 100.0 | 5048 | 3.58 | 8659 | 5044 | 0.06 |
| pick_ik | 68.0 | 3711 | 4.58 | 6253 | 1069 | 0.51 |

- Success, mean time and seed distance: 1000 reachable FK targets per robot from random seeds.
  A success lies within the joint limits and within 1 mm and 1 mrad of the target. Seed
  distance is the joint space norm from seed to solution, continuous joints over their
  shortest turn.
- Unreachable: 200 targets per robot at 1.2 times the reach. No plugin returned a solution.
- Tracking: 20 joint space paths per robot of 200 steps of about 5 mm, seeded with the
  previous solution. A jump moves a joint by more than 0.25 rad in one step.
- HalleyIkPlugin closest sets `search.closest_to_seed_time` to the timeout. It matches the
  seed distance of TRAC-IK Distance. When tracking it returns after one solve near the seed,
  in 23 µs instead of 5 ms.
- KDL is `kdl_kinematics_plugin/KDLKinematicsPlugin` (moveit_kinematics 2.12.4), TRAC-IK is
  `trac_ik_kinematics_plugin/TRAC_IKKinematicsPlugin` 2.0.2 with `solve_type` Speed or
  Distance, pick_ik is `pick_ik/PickIkPlugin` 1.1.2 in global mode with 1 mm and 1 mrad
  thresholds. Each runs with its defaults otherwise.

Measured 2026-11-18 on an AMD Ryzen 9 9950X, pinned to 4 CPUs. Times vary by about 20%
under load.

## Configuration

`kinematics.yaml`:

```yaml
arm:
  kinematics_solver: halley_ik_moveit/HalleyIkPlugin
  kinematics_solver_timeout: 0.05
  search:
    max_restarts: -1              # -1 restarts until the timeout
    closest_to_seed_time: 0.0     # s, 0 returns the first accepted solution
    closest_to_seed_radius: 0.1   # rad, joint distance that ends the search early
  quik:
    exit_tolerance: 1.0e-5
    max_consecutive_grad_fails: 2
    lambda_squared: 0.0
    weighted_pseudoinverse: false
    optimize_manipulability: false
```

The `search` and `quik` values above are the defaults. Unset parameters
keep the defaults of `halley_ik::SolverOptions`, except `max_consecutive_grad_fails`, which is
2 instead of 10 because a restart beats waiting out a stalled solve.
An integer is accepted for a double parameter. Any other type mismatch fails `initialize`.

`quik.*` parameters: `max_iterations`, `exit_tolerance`, `minimum_step_size`,
`lambda_squared`, `max_linear_step_size`, `max_angular_step_size`,
`relative_improvement_tolerance`, `max_consecutive_grad_fails`,
`max_gradient_fails`, `weighted_pseudoinverse`, `optimize_manipulability`,
`max_refinement_iterations`, `manipulability_threshold`, `manipulability_gain`,
`nullspace_steering`, `nullspace_steering_max_step`, `nullspace_steering_fd_epsilon`.

## Behaviour

- `getPositionIK` runs one local solve from the seed. With
  `return_approximate_solution` it reports `SUCCESS` when the twist error norm
  of the final configuration is below 0.1.
- `searchPositionIK` solves from the seed, then from restart seeds until the
  timeout. Restart k starts at `seed + a_k (random - seed)` with `a_k` growing from 0.1 to 1
  over the first eleven restarts, so early restarts stay near the seed. A `max_restarts` of 0
  or more stops earlier, which fails unreachable poses faster. A solution is accepted when
  every joint is within `consistency_limits` of the seed and the solution callback returns
  `SUCCESS`. With `consistency_limits`, every solve and restart seed stays inside
  `seed ± limit`, intersected with the joint limits for bounded joints. A window that is
  empty because the seed lies outside the joint limits fails at once with `NO_IK_SOLUTION`.
- With `return_approximate_solution`, a search without an accepted solution
  returns the solve with the lowest twist error norm if it is below 0.1. Among solves within
  1e-3 of that error, the one nearest the seed wins. It must pass the consistency limits and
  the solution callback.
- With `search.closest_to_seed_time` above 0, the search goes on after the first
  accepted solution until that time since the call started has passed. It returns the
  accepted solution with the smallest joint distance to the seed. A solution within
  `search.closest_to_seed_radius` (Euclidean, rad) of the seed ends the search at once,
  so Cartesian path waypoints seeded with the previous waypoint return after one solve.
- An uninitialized plugin, a seed of the wrong size or with a non-finite value
  and `consistency_limits` of the wrong size or with a negative or non-finite
  value fail with `INVALID_ROBOT_STATE`. A non-finite pose fails with
  `INVALID_GOAL_CONSTRAINTS`. A non-finite search timeout fails with `FAILURE`.
  A failed `getPositionIK` leaves `solution` untouched.
- A continuous joint comes back in the turn nearest the seed, `seed + remainder(q - seed, 2 pi)`,
  for any seed value. Consistency limits and the callback see that value.
- The solver uses MoveIt's joint bounds, including `joint_limits.yaml` overrides.
- A group may hold joints off the base to tip chain, such as gripper fingers in a group made of
  an arm group and a gripper group. `getJointNames` lists every group joint, so MoveIt maps the
  whole group. The solver moves the chain and returns the other joints at their seed values.
  Configure IK on the arm group, not on an arm plus gripper group, because MoveIt takes the
  group's last link as the tip, and a gripper joint above that link then moves with the arm.

## Thread safety

The plugin can be called concurrently.

## Limits

- One tip frame. Every movable joint between base and tip must be a single variable, non-mimic
  joint of the group.
- 6D pose targets only. `position_only_ik` is not supported.
- No `IKCostFn` support. MoveIt's default overload logs an error and fails.
- `setRedundantJoints` logs an error and returns false, since the solver does not discretize
  redundant joints.
- `getPositionFK` for the tip uses Pinocchio. Other links go through a
  `moveit::core::RobotState` per call.

## Tests

```bash
colcon test --packages-select halley_ik_moveit
```

`test_moveit_plugin` runs on Panda and on the kinematic-only Athena arm
`athena_arm_simplified.urdf`, which halley_ik installs to `share/halley_ik/test/urdf`. It checks plugin FK against MoveIt's
`RobotState`, IK solutions against plugin FK, concurrent search, input validation, targets at
the stretched singular pose and at the panda_joint4 limits, and the search parameters.
`test_moveit_integration` loads the plugin through
`RobotModelLoader` on both robots and drives it through `RobotState::setFromIK`, a validity
callback, `CartesianInterpolator::computeCartesianPath`, `IKConstraintSampler` and two cached
solver instances used interleaved and from 4 threads. The last three are smoke tests of the
MoveIt integration. The tests need
`moveit_resources_panda_description`, `moveit_resources_panda_moveit_config` and
`moveit_ros_planning`.
