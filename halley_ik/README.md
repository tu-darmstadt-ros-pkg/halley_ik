# halley_ik

halley_ik is a local inverse kinematics solver for serial chains loaded from URDF.
It runs the QuIK iteration (Halley's method with the analytical geometric Hessian) on
Pinocchio kinematics. [`halley_ik_moveit`](../halley_ik_moveit) wraps `HalleySolver` as
the MoveIt plugin `halley_ik_moveit/HalleyIkPlugin`.

## Features

- Halley step `dq = (J + H(J^+ e) / 2)^+ e`, or plain Newton-Raphson and Levenberg-Marquardt
- Joints are clamped to their limits after every step, so solutions never violate them
- Optional joint limit avoidance by directional weighting (Chan and Dubey 1995)
- Optional post-convergence manipulability refinement for redundant arms
- One free rotation axis (5-DOF task) via `free_rotation_axis`
- Per-solve joint limits via `dynamic_joint_lower` and `dynamic_joint_upper`, for velocity windows
- Fixed-size specializations for 5, 6 and 7 DOF plus `Eigen::Dynamic`
- `solve` is const and keeps its state on the stack, so concurrent solves on one instance are safe

## Contents

The CMake target `halley_ik::halley_ik` holds everything below.

- `core/pinocchio_model.hpp`: `PinocchioModel` with FK, Jacobians in the base frame, joint
  limits, continuous joint flags and static gravity torque. Chain angles are unwrapped
  scalars, so a step integrates as `q + dq`. Const calls are thread-safe because every
  thread gets its own `pinocchio::Data` and configuration buffers.
- `core/geometric_hessian.hpp`: analytic geometric Hessian times a joint vector in O(DOF).
- `core/manipulability.hpp`: Yoshikawa manipulability `w = sqrt(det(J Jᵀ))` and the
  gradient of `log w`.
- `core/twist_error.hpp`: `computeTwistError(T_target, T_current)` and `clampTwistError`.
- `solver/damped_least_squares.hpp`: damped and weighted least squares, SVD and
  compensated nullspace projection.
- `solver/joint_limit_weights.hpp`: directional joint limit weights after Chan and Dubey (1995).
- `solver/solver_options.hpp`: `SolverOptions`, `SolverResult`, `BreakReason`,
  `RefinementOptions` and `RefinementResult`.
- `solver/halley_solver.hpp`: `HalleySolver`.

## Build

Dependencies are Eigen and Pinocchio.

```bash
colcon build --packages-select halley_ik
colcon test --packages-select halley_ik && colcon test-result --verbose
```

```cmake
find_package(halley_ik REQUIRED)
target_link_libraries(your_target halley_ik::halley_ik)
```

## Usage

```cpp
#include "halley_ik/core/pinocchio_model.hpp"
#include "halley_ik/solver/halley_solver.hpp"

auto model = std::make_shared<halley_ik::PinocchioModel>();
model->loadFromURDF(urdf_string, "base_link", "tool0");

halley_ik::HalleySolver<7> solver(model);

halley_ik::SolverOptions opts;
opts.lambda_squared = 1e-6;
opts.weighted_pseudoinverse = true;
opts.optimize_manipulability = true;  // DOF > 6 only

auto result = solver.solve(target_pose, seed, opts);
if (result.success()) {
  use(result.solution);
}
```

`solve` returns `INVALID_INPUT` for a seed of the wrong size, non-finite input or
inconsistent dynamic limits. `dynamic_joint_lower/upper` carries a per-cycle motion window
from an external controller, intersected with the model limits.

`refine(target, q, RefinementOptions)` maximizes manipulability of an existing solution in
the nullspace and holds the end-effector pose with Newton corrections. It returns `q`
unchanged for invalid input, which includes dynamic limits of the wrong size or with a lower
limit above the upper one.

## Algorithm

Each iteration computes the twist error `e` (position difference and axis angle of
`R_target R_current^T`), clamps it to `max_linear_step_size` and `max_angular_step_size`,
and solves the damped least squares step.

The solve stops with `TOLERANCE` when `||e|| < exit_tolerance`, with `MIN_STEP` when the
step is shorter than `minimum_step_size`. An iteration whose error drops by less than
`relative_improvement_tolerance` is a gradient fail. The solve stops with `GRADIENT_FAILS` at
the `max_consecutive_grad_fails`-th consecutive fail or when the total exceeds
`max_gradient_fails`. With the defaults that is the 10th consecutive or the 41st fail.

### Joint limits

After each step the joints are clamped to their limits, wrapped for joints whose range
spans 2 pi, and left free for continuous joints. Clamping keeps the step direction of the
free joints instead of shrinking the whole step.

With `weighted_pseudoinverse`, joints that move toward a near limit get a larger weight in
the pseudo-inverse. QUIK reuses its Newton step as direction reference. NR solves one extra
trial step.

### Manipulability refinement

With `optimize_manipulability` on a redundant arm, a converged solution with
`w = sqrt(det(J J^T)) < manipulability_threshold` is moved along the self-motion manifold.
Each refinement iteration projects the gradient of `log w` into the nullspace, tries both
directions with backtracking from `manipulability_gain`, and corrects back onto the task
with Newton steps. A step is kept only if the error stays below `exit_tolerance` and `w`
grows. Refinement stops after 60 FK calls or at the first iteration without progress.

`nullspace_steering` replaces the initial step with the maximizer of a quadratic model
`f(t) = (g . n) t + 0.5 (n . H_w n) t^2` along the nullspace basis vector `n`. The Hessian
vector product `H_w n` is a central difference over two extra Jacobian evaluations.

## Options

Defaults from `include/halley_ik/solver/solver_options.hpp`.

| Option | Default | Meaning |
|--------|---------|---------|
| `algorithm` | `QUIK` | `QUIK` or `NR` |
| `max_iterations` | 100 | |
| `exit_tolerance` | 1e-5 | error norm for success |
| `minimum_step_size` | 1e-10 | step norm for `MIN_STEP` |
| `lambda_squared` | 0.0 | damping, 0 is undamped |
| `max_linear_step_size` | 0.3 | error clamp per iteration in m |
| `max_angular_step_size` | 1.0 | error clamp per iteration in rad |
| `relative_improvement_tolerance` | 0.05 | decrease that counts as progress |
| `max_consecutive_grad_fails` | 10 | |
| `max_gradient_fails` | 40 | |
| `weighted_pseudoinverse` | false | directional joint limit weighting |
| `nullspace_steering` | false | quadratic step model in refinement |
| `nullspace_steering_max_step` | 0.1 | bound on the steering step in rad |
| `nullspace_steering_fd_epsilon` | 1e-5 | central difference step |
| `optimize_manipulability` | false | post-convergence refinement |
| `max_refinement_iterations` | 100 | |
| `manipulability_threshold` | 0.1 | refine while `w` is below |
| `manipulability_gain` | 0.3 | initial refinement step in rad |
| `free_rotation_axis` | zero | unit axis in the EEF frame, zero for 6-DOF |
| `dynamic_joint_lower`, `dynamic_joint_upper` | empty | per-solve limits, bound continuous joints too |

## Tests

`test_pinocchio_model` checks the base-frame Jacobian, the gravity torque derivative, the
`log w` gradient and the geometric Hessian product against finite differences, and the pose
and Jacobian against a rotated base frame. `test_dynamic_limits`,
`test_joint_limits_performance` and `test_nullspace_steering` cover the solver. They load
`test/urdf/athena_arm_simplified.urdf` and `test/urdf/open_manipulator_p.urdf`.

## Troubleshooting

- `loadFromURDF` fails: check that the base and tip frames exist and the chain has movable joints.
- Low success from random seeds is expected for a local solver. Restart from several seeds,
  as `searchPositionIK` in `halley_ik_moveit` does.
- Near singularities, raise `lambda_squared`.

## References

- S. Lloyd, R. A. Irani, M. Ahmadi, "Fast and Robust Inverse Kinematics of Serial Robots
  Using Halley's Method", IEEE T-RO 38(5), 2022, doi 10.1109/TRO.2022.3162954
- T. F. Chan, R. V. Dubey, "A weighted least-norm solution based scheme for avoiding joint
  limits for redundant joint manipulators", IEEE TRA, 1995
- [Pinocchio](https://github.com/stack-of-tasks/pinocchio)

## Related packages

- [`halley_ik_moveit`](../halley_ik_moveit) is the MoveIt kinematics plugin.

## License

BSD-3-Clause
