/**
 * @file solver_options.hpp
 * @brief Options, results and termination reasons of the IK solvers
 */

#pragma once

#include <array>
#include <string>

#include <Eigen/Core>

namespace halley_ik
{

/// Reasons for IK solver termination
enum class BreakReason
{
  TOLERANCE,              ///< Error norm below exit tolerance (success)
  MIN_STEP,               ///< Step size below minimum threshold
  MAX_ITERATIONS,         ///< Maximum iterations reached
  GRADIENT_FAILS,         ///< Too many iterations without improvement
  INVALID_INPUT,          ///< Invalid input (e.g., NaN)
  JOINT_LIMITS_VIOLATED   ///< Solution violates joint limits
};

inline std::string breakReasonToString(BreakReason reason)
{
  switch (reason) {
    case BreakReason::TOLERANCE:             return "TOLERANCE";
    case BreakReason::MIN_STEP:              return "MIN_STEP";
    case BreakReason::MAX_ITERATIONS:        return "MAX_ITERATIONS";
    case BreakReason::GRADIENT_FAILS:        return "GRADIENT_FAILS";
    case BreakReason::INVALID_INPUT:         return "INVALID_INPUT";
    case BreakReason::JOINT_LIMITS_VIOLATED: return "JOINT_LIMITS_VIOLATED";
    default:                                 return "UNKNOWN";
  }
}

/// Result of an IK solve
struct SolverResult
{
  Eigen::VectorXd solution;

  /// Residual twist error at the solution
  Eigen::Vector<double, 6> final_error = Eigen::Vector<double, 6>::Zero();

  int iterations = 0;

  BreakReason break_reason = BreakReason::MAX_ITERATIONS;

  bool success() const {return break_reason == BreakReason::TOLERANCE;}
};

/// Options for the nullspace refinement after a solve
struct RefinementOptions
{
  /// FK evaluation budget
  int max_fk_calls = 60;

  /// Task error a refinement step may reach, 0 selects max(10 * exit_tolerance, 1e-6)
  double max_task_error = 0.0;

  /// Task error the corrections aim for
  double exit_tolerance = 1e-5;

  /// Damping for DLS corrections
  double lambda_squared = 1e-6;

  /// Nullspace step size (rad)
  double step_size = 0.3;

  /// Weight for manipulability gradient (0 = off)
  double manipulability_weight = 1.0;

  /// Active task components in [vx, vy, vz, wx, wy, wz] order along the columns of
  /// task_mask_frame, given in the target end-effector frame
  std::array<bool, 6> task_mask = {true, true, true, true, true, true};
  Eigen::Matrix3d task_mask_frame = Eigen::Matrix3d::Identity();

  /// Dynamic lower joint limits (empty = use model limits)
  Eigen::VectorXd dynamic_joint_lower;

  /// Dynamic upper joint limits (empty = use model limits)
  Eigen::VectorXd dynamic_joint_upper;
};

/// Result of nullspace refinement
struct RefinementResult
{
  Eigen::VectorXd solution;

  int fk_calls = 0;

  /// Manipulability before and after refinement
  double manipulability_before = 0.0;
  double manipulability_after = 0.0;
};


/// Step rule of the IK iteration
enum class Algorithm
{
  QUIK = 0,  ///< Halley step with the geometric Hessian
  NR         ///< Newton-Raphson, Levenberg-Marquardt when lambda_squared > 0
};

struct SolverOptions
{
  Algorithm algorithm = Algorithm::QUIK;

  int max_iterations = 100;

  /// Error norm below which the solve succeeds, 1e-5 matches the KDL and TRAC-IK defaults
  double exit_tolerance = 1e-5;

  /// Step norm below which the solve stops with MIN_STEP
  double minimum_step_size = 1e-10;

  /// Damping lambda^2 of the damped least squares solve
  double lambda_squared = 0.0;

  /// Clamp of the linear error per iteration in meters
  double max_linear_step_size = 0.3;

  /// Clamp of the angular error per iteration in radians
  double max_angular_step_size = 1.0;

  /// Relative error decrease below which an iteration counts as a gradient fail
  double relative_improvement_tolerance = 0.05;

  /// This many consecutive gradient fails stop with GRADIENT_FAILS, high enough to cross
  /// near-singular regions
  int max_consecutive_grad_fails = 10;

  /// More than this many gradient fails in total stop with GRADIENT_FAILS
  int max_gradient_fails = 40;

  /// Weight joints that move toward a near limit (Chan and Dubey 1995).
  /// QUIK reuses its Newton step as direction reference, NR solves one extra trial step.
  bool weighted_pseudoinverse = false;

  /// Size the refinement step from a quadratic model of log manipulability along the
  /// nullspace. Costs two extra Jacobian evaluations per refinement iteration.
  bool nullspace_steering = false;

  /// Bound on the absolute steering step |t*| in radians
  double nullspace_steering_max_step = 0.1;

  /// Central difference step of the Hessian vector product
  double nullspace_steering_fd_epsilon = 1e-5;

  /// Maximize manipulability w = sqrt(det(J J^T)) along the self-motion manifold after
  /// convergence. Redundant robots only, stops after 60 FK calls or an iteration without gain.
  bool optimize_manipulability = false;

  /// Upper bound on refinement iterations, the FK budget usually stops refinement first
  int max_refinement_iterations = 100;

  /// Refine only while w is below this value
  double manipulability_threshold = 0.1;

  /// Initial refinement step in radians without steering, shortened to stay inside the limits
  double manipulability_gain = 0.3;

  /// Unit axis in the end-effector frame whose rotation stays free, zero for a 6-DOF task.
  /// The error and Jacobian lose their component along this axis, which gives a 7-DOF arm
  /// a 2D nullspace.
  Eigen::Vector3d free_rotation_axis = Eigen::Vector3d::Zero();

  /// Per-solve lower joint limits replacing the model limits, empty to use the model.
  /// A velocity window is max(pos_lower, q - v_max dt). Set limits bound continuous joints too.
  Eigen::VectorXd dynamic_joint_lower;

  /// Per-solve upper joint limits, see dynamic_joint_lower
  Eigen::VectorXd dynamic_joint_upper;
};

}  // namespace halley_ik
