# halley_ik

halley_ik is a MoveIt kinematics plugin based on QuIK (Lloyd et al., IEEE T-RO 2022),
implemented with Pinocchio. It solves inverse kinematics for serial arms with Halley's
method and also works standalone without MoveIt.

| Package | Content |
|---|---|
| [`halley_ik`](halley_ik) | the solver library, independent of MoveIt |
| [`halley_ik_moveit`](halley_ik_moveit) | the MoveIt plugin `halley_ik_moveit/HalleyIkPlugin` |

## Features

- Halley iteration with the analytical geometric Hessian, plus Newton-Raphson and
  Levenberg-Marquardt
- Solutions always lie within the joint limits
- Restart search along interpolated paths, and a closest-to-seed mode that stops once more
  restarts stop finding closer solutions
- MoveIt consistency limits, solution callbacks, approximate solutions and continuous joints
- Optional joint limit avoidance, manipulability refinement for redundant arms and one free
  rotation axis
- Thread-safe const `solve`, with fixed-size versions for 5, 6 and 7 DOF

## Performance

`searchPositionIK` with a 5 ms timeout, mean over five robots and 1000 random targets each.
The [halley_ik_moveit README](halley_ik_moveit/README.md#comparison) has the setup and the
full table.

| Plugin | Success % | Mean µs | Seed distance rad |
|---|---|---|---|
| HalleyIkPlugin | 100.0 | 25 | 4.39 |
| HalleyIkPlugin auto | 100.0 | 190 | 3.69 |
| TRAC-IK | 99.9 | 224 | 4.53 |
| TRAC-IK Distance | 100.0 | 5031 | 3.57 |
| KDL | 84.4 | 1969 | 4.88 |
| pick_ik | 69.1 | 3619 | 4.63 |

## Quick start

```yaml
# kinematics.yaml of your MoveIt config
arm:
  kinematics_solver: halley_ik_moveit/HalleyIkPlugin
  kinematics_solver_timeout: 0.05
```

```bash
colcon build --packages-up-to halley_ik_moveit --cmake-args -DCMAKE_BUILD_TYPE=Release
```

The package READMEs list all parameters and the C++ API.

## Reference

S. Lloyd, R. A. Irani, M. Ahmadi, "Fast and Robust Inverse Kinematics of Serial Robots Using
Halley's Method", IEEE Transactions on Robotics 38(5), 2022,
[doi 10.1109/TRO.2022.3162954](https://doi.org/10.1109/TRO.2022.3162954)

## License

BSD-3-Clause
