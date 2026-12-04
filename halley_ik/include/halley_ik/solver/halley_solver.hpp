/**
 * @file halley_solver.hpp
 * @brief QuIK inverse kinematics with Halley's method
 *
 * Each iteration solves dq = (J + H(J^+ e) / 2)^+ e with the damped pseudo-inverse.
 * H is the geometric Hessian, built analytically from Jacobian cross products as in
 * QuIK (Lloyd et al., IEEE T-RO 2022, doi 10.1109/TRO.2022.3162954).
 */

#pragma once

#include <memory>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "halley_ik/core/pinocchio_model.hpp"
#include "halley_ik/solver/solver_options.hpp"

namespace halley_ik
{

/// Nullspace steering step t that maximizes slope * t + curvature * t^2 within +-max_step
double steeringStep( double slope, double curvature, double max_step );

/**
 * @brief QuIK solver on a Pinocchio chain with an SE3 log error
 *
 * DOF 5, 6 or 7 uses fixed-size Eigen types, Eigen::Dynamic sizes at runtime.
 */
template<int DOF = Eigen::Dynamic>
class HalleySolver
{
public:
  using Scalar = double;
  using VectorD = Eigen::Matrix<Scalar, DOF, 1>;
  using Matrix6D = Eigen::Matrix<Scalar, 6, DOF>;

  explicit HalleySolver( std::shared_ptr<PinocchioModel> model );

  HalleySolver( const HalleySolver & ) = delete;
  HalleySolver &operator=( const HalleySolver & ) = delete;

  HalleySolver( HalleySolver && ) = default;
  HalleySolver &operator=( HalleySolver && ) = default;

  /// INVALID_INPUT for a wrong seed size, non-finite input or inconsistent dynamic limits
  SolverResult solve( const Eigen::Isometry3d &target_pose, const Eigen::VectorXd &seed_state,
                      const SolverOptions &options ) const;

  Eigen::Isometry3d forwardKinematics( const Eigen::VectorXd &q ) const;

  /// Maximize manipulability in the nullspace, Newton corrections hold the end-effector pose.
  /// Returns q_start unchanged for invalid input such as inconsistent dynamic limits.
  RefinementResult refine( const Eigen::Isometry3d &target_pose, const Eigen::VectorXd &q_start,
                           const RefinementOptions &options ) const;

  /// Hessian of log manipulability times n, as (grad(q + eps n) - grad(q - eps n)) / (2 eps)
  void computeManipHessianVecProduct( const VectorD &q, const VectorD &n, double epsilon,
                                      VectorD &Hw_n ) const;

private:
  /// Joint bounds of one solve, passed down so concurrent solves never share them
  struct JointBounds {
    VectorD lower;
    VectorD upper;
    std::vector<bool> continuous;
    std::vector<bool> wrappable;
  };

  SolverResult solveImpl( const Eigen::Isometry3d &target_pose, const VectorD &seed_state,
                          const SolverOptions &options, const JointBounds &bounds ) const;

  /// Wraps joints whose range spans 2 pi, clamps the others, skips continuous joints
  void clampToLimits( VectorD &q, const JointBounds &bounds ) const;

  bool isWithinLimits( const VectorD &q, const JointBounds &bounds, double margin = 0.0 ) const;

  /// Longest step along dir up to max_step that keeps the bounded joints 1e-3 inside the limits
  double maxFeasibleStep( const VectorD &q, const VectorD &dir, const JointBounds &bounds,
                          double max_step ) const;

  std::shared_ptr<PinocchioModel> model_;

  /// Model joint bounds, used when a solve brings no dynamic limits
  JointBounds model_bounds_;
};

extern template class HalleySolver<5>;
extern template class HalleySolver<6>;
extern template class HalleySolver<7>;
extern template class HalleySolver<Eigen::Dynamic>;

} // namespace halley_ik
