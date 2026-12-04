/**
 * @file halley_solver.cpp
 * @brief QuIK solver using Halley's method
 */

#include "halley_ik/solver/halley_solver.hpp"
#include "halley_ik/core/geometric_hessian.hpp"
#include "halley_ik/core/manipulability.hpp"
#include "halley_ik/core/twist_error.hpp"
#include "halley_ik/solver/damped_least_squares.hpp"
#include "halley_ik/solver/joint_limit_weights.hpp"

#include <algorithm>
#include <cmath>

namespace halley_ik
{

double steeringStep( double slope, double curvature, double max_step )
{
  // w is maximized, so a convex or flat model steps to the bound along the gradient
  double t = 0.0;
  if ( curvature < -1e-15 ) {
    t = -slope / ( 2.0 * curvature );
  } else if ( std::abs( slope ) > 1e-15 ) {
    t = std::copysign( max_step, slope );
  }
  return std::clamp( t, -max_step, max_step );
}

namespace
{

/// Weight of the Hessian term, 0.5 is Halley's method as in QuIK
constexpr double kHalleyAlpha = 0.5;

/// Both empty turns dynamic limits off, otherwise they need the chain size and lower <= upper
bool validDynamicLimits( const Eigen::VectorXd &lower, const Eigen::VectorXd &upper, int dof )
{
  if ( lower.size() == 0 && upper.size() == 0 ) {
    return true;
  }
  return lower.size() == dof && upper.size() == dof && !( lower.array() > upper.array() ).any();
}

} // namespace

template<int DOF>
HalleySolver<DOF>::HalleySolver( std::shared_ptr<PinocchioModel> model )
    : model_( std::move( model ) )
{
  model_bounds_.lower = model_->getJointLowerLimits();
  model_bounds_.upper = model_->getJointUpperLimits();
  model_bounds_.continuous = model_->getJointContinuousFlags();
  model_bounds_.wrappable = model_->getJointWrappableFlags();
}

template<int DOF>
Eigen::Isometry3d HalleySolver<DOF>::forwardKinematics( const Eigen::VectorXd &q ) const
{
  return model_->forwardKinematics( q );
}

template<int DOF>
void HalleySolver<DOF>::clampToLimits( VectorD &q, const JointBounds &bounds ) const
{
  const int dof = model_->getDof();
  for ( int i = 0; i < dof; ++i ) {
    if ( bounds.continuous[i] ) {
      continue;
    }
    if ( bounds.wrappable[i] ) {
      const double center = ( bounds.lower( i ) + bounds.upper( i ) ) * 0.5;
      q( i ) = center + std::remainder( q( i ) - center, bounds.upper( i ) - bounds.lower( i ) );
    } else {
      q( i ) = std::max( bounds.lower( i ), std::min( bounds.upper( i ), q( i ) ) );
    }
  }
}

template<int DOF>
bool HalleySolver<DOF>::isWithinLimits( const VectorD &q, const JointBounds &bounds,
                                        double margin ) const
{
  const int dof = model_->getDof();
  for ( int i = 0; i < dof; ++i ) {
    if ( bounds.continuous[i] ) {
      continue;
    }
    if ( q( i ) < bounds.lower( i ) + margin || q( i ) > bounds.upper( i ) - margin ) {
      return false;
    }
  }
  return true;
}

template<int DOF>
double HalleySolver<DOF>::maxFeasibleStep( const VectorD &q, const VectorD &dir,
                                           const JointBounds &bounds, double max_step ) const
{
  for ( int i = 0; i < q.size(); ++i ) {
    if ( bounds.continuous[i] || std::abs( dir( i ) ) < 1e-12 ) {
      continue;
    }
    const double margin = dir( i ) > 0 ? bounds.upper( i ) - q( i ) : q( i ) - bounds.lower( i );
    max_step = std::min( max_step, std::max( 0.0, std::abs( margin / dir( i ) ) - 1e-3 ) );
  }
  return max_step;
}

template<int DOF>
SolverResult HalleySolver<DOF>::solve( const Eigen::Isometry3d &target_pose,
                                       const Eigen::VectorXd &seed_state,
                                       const SolverOptions &options ) const
{
  const int dof = model_->getDof();
  if ( seed_state.size() != dof || !seed_state.allFinite() || !target_pose.matrix().allFinite() ||
       !validDynamicLimits( options.dynamic_joint_lower, options.dynamic_joint_upper, dof ) ) {
    SolverResult result;
    result.break_reason = BreakReason::INVALID_INPUT;
    return result;
  }
  const VectorD seed_typed = seed_state;

  if ( options.dynamic_joint_lower.size() == 0 ) {
    return solveImpl( target_pose, seed_typed, options, model_bounds_ );
  }

  // With dynamic limits every joint is bounded, continuous ones included
  JointBounds dynamic_bounds{ options.dynamic_joint_lower, options.dynamic_joint_upper,
                              std::vector<bool>( dof, false ), std::vector<bool>( dof, false ) };
  return solveImpl( target_pose, seed_typed, options, dynamic_bounds );
}

template<int DOF>
void HalleySolver<DOF>::computeManipHessianVecProduct( const VectorD &q, const VectorD &n,
                                                       double epsilon, VectorD &Hw_n ) const
{
  const Matrix6D J_plus = model_->computeJacobian( q + epsilon * n );
  const Matrix6D J_minus = model_->computeJacobian( q - epsilon * n );

  VectorD grad_plus, grad_minus;
  computeLogManipulabilityGradient<DOF>( J_plus, grad_plus );
  computeLogManipulabilityGradient<DOF>( J_minus, grad_minus );

  Hw_n = ( grad_plus - grad_minus ) / ( 2.0 * epsilon );
}

template<int DOF>
SolverResult HalleySolver<DOF>::solveImpl( const Eigen::Isometry3d &target_pose,
                                           const VectorD &seed_state, const SolverOptions &options,
                                           const JointBounds &bounds ) const
{
  const int dof = model_->getDof();
  Eigen::MatrixXd J_full_buffer( 6, dof );

  SolverResult result;

  VectorD q = seed_state;
  clampToLimits( q, bounds );

  Eigen::Isometry3d T_current;
  Matrix6D J, J_full, A;
  Eigen::Vector<double, 6> e;
  VectorD dq, dq_newton, dq_halley, weights;
  LLTCache llt_cache;

  auto set_result = [&]( BreakReason reason, int iterations, const Eigen::Vector<double, 6> &error ) {
    result.break_reason = reason;
    result.iterations = iterations;
    result.final_error = error;
    result.solution = q;
  };

  const bool use_5dof = options.free_rotation_axis.norm() > 0.5;
  // The target frame fixes the free axis because a moving frame makes the projection oscillate
  const Eigen::Vector3d free_axis =
      use_5dof ? Eigen::Vector3d( target_pose.rotation() * options.free_rotation_axis.normalized() )
               : Eigen::Vector3d::Zero();
  auto project_rows = [&]( Matrix6D &M ) {
    if ( !use_5dof ) {
      return;
    }
    for ( int j = 0; j < dof; ++j ) {
      M.col( j ).template tail<3>() -= M.col( j ).template tail<3>().dot( free_axis ) * free_axis;
    }
  };
  // Fixed-size q would bind to the model's VectorXd parameter through a heap temporary
  Eigen::VectorXd q_eval( dof );
  // Pose, Jacobian and projected task error at q_at
  auto evaluate = [&]( const VectorD &q_at ) {
    q_eval = q_at;
    model_->computeKinematics( q_eval, T_current, J_full_buffer );
    J = J_full_buffer;
    e = computeTwistError( target_pose, T_current );
    if ( use_5dof ) {
      e.template tail<3>() -= e.template tail<3>().dot( free_axis ) * free_axis;
      project_rows( J );
    }
  };

  const bool use_weights = options.weighted_pseudoinverse;
  const bool use_nullspace_steering = options.nullspace_steering && dof > 6;
  const bool use_refinement =
      options.optimize_manipulability && dof > 6 && options.max_refinement_iterations > 0;

  int grad_fail_counter = 0;
  int grad_fail_total = 0;
  double e_prev_norm = 1e10;

  for ( int iter = 0; iter < options.max_iterations; ++iter ) {
    evaluate( q );
    const double e_norm = e.norm();

    if ( e_norm < options.exit_tolerance ) {
      if ( !isWithinLimits( q, bounds, -1e-6 ) ) {
        set_result( BreakReason::JOINT_LIMITS_VIOLATED, iter, e );
        return result;
      }
      set_result( BreakReason::TOLERANCE, iter, e );
      if ( !use_refinement ) {
        return result;
      }
      break;
    }

    if ( e_prev_norm > 0 ) {
      const double rel_improvement = ( e_prev_norm - e_norm ) / e_prev_norm;
      if ( rel_improvement < options.relative_improvement_tolerance ) {
        ++grad_fail_counter;
        ++grad_fail_total;
        if ( grad_fail_counter >= options.max_consecutive_grad_fails ||
             grad_fail_total > options.max_gradient_fails ) {
          set_result( BreakReason::GRADIENT_FAILS, iter, e );
          return result;
        }
      } else {
        grad_fail_counter = 0;
      }
    }
    e_prev_norm = e_norm;

    const Eigen::Vector<double, 6> e_unclamped = e;
    clampTwistError( e, options.max_linear_step_size, options.max_angular_step_size );

    switch ( options.algorithm ) {
    case Algorithm::QUIK:
      // The unweighted Newton step sets the Hessian direction of the Halley correction
      dampedLeastSquaresWithCache<DOF>( J, e, options.lambda_squared, dq_newton, llt_cache );
      dq_halley = kHalleyAlpha * dq_newton;
      // The Hessian needs the true joint twists, the projection then masks the whole model
      J_full = J_full_buffer;
      computeGeometricHessianProduct<DOF>( J_full, dq_halley, A );
      project_rows( A );
      A += J;
      if ( use_weights ) {
        computeDirectionalJointLimitWeights<DOF>( q, dq_newton, bounds.lower, bounds.upper,
                                                  bounds.continuous, weights );
        weightedDampedLeastSquares<DOF>( A, e, weights, options.lambda_squared, dq );
      } else {
        dampedLeastSquares<DOF>( A, e, options.lambda_squared, dq );
      }
      break;

    case Algorithm::NR:
      dampedLeastSquaresWithCache<DOF>( J, e, options.lambda_squared, dq, llt_cache );
      if ( use_weights ) {
        // The directional weights need the unweighted step as direction reference
        computeDirectionalJointLimitWeights<DOF>( q, dq, bounds.lower, bounds.upper,
                                                  bounds.continuous, weights );
        weightedDampedLeastSquares<DOF>( J, e, weights, options.lambda_squared, dq );
      }
      break;
    }

    if ( dq.squaredNorm() < options.minimum_step_size * options.minimum_step_size ) {
      set_result( BreakReason::MIN_STEP, iter, e_unclamped );
      return result;
    }

    q += dq;
    clampToLimits( q, bounds );
  }

  // Post-convergence refinement steps along the nullspace, corrects back onto the task
  // manifold and keeps the best configuration so w never decreases
  if ( use_refinement && result.break_reason == BreakReason::TOLERANCE ) {
    // Uses the full Jacobian because the 5-DOF projection has rank 5 and w would vanish
    double w = computeManipulability( J_full_buffer );

    if ( w < options.manipulability_threshold ) {
      VectorD q_best = q;
      double w_best = w;
      Eigen::Vector<double, 6> e_best = e;

      // The result keeps TOLERANCE, so a refined step must meet the exit tolerance too
      const double max_refinement_error = options.exit_tolerance;

      int fk_calls = 0;
      constexpr int max_fk_calls = 60;

      // An accepted step leaves J, e and T valid for q, which saves one FK call
      bool have_valid_kinematics = false;

      VectorD manip_grad, dq_null, null_dir, search_dir, q_next, steer_n, steer_Hw_n;

      for ( int ref_iter = 0; ref_iter < options.max_refinement_iterations; ++ref_iter ) {
        if ( !have_valid_kinematics ) {
          evaluate( q );
          ++fk_calls;
        }
        have_valid_kinematics = false;

        computeLogManipulabilityGradient<DOF>( J_full_buffer, manip_grad, &w );
        if ( w >= options.manipulability_threshold ) {
          if ( w > w_best ) {
            q_best = q;
            w_best = w;
            e_best = e;
          }
          break;
        }

        // Steering needs the nullspace basis from an SVD, the plain projection reuses the LLT cache
        int null_dim = 0;
        if ( use_nullspace_steering ) {
          null_dim = projectAndExtractNullspaceSVD<DOF>( J, manip_grad, dq_null, steer_n );
        } else {
          dampedLeastSquaresWithCache<DOF>( J, e, options.lambda_squared, dq, llt_cache );
          projectToNullspaceCompensated<DOF>( J, manip_grad, llt_cache, dq_null );
        }

        double dq_null_norm = dq_null.norm();
        if ( dq_null_norm < 1e-15 ) {
          break;
        }

        null_dir = dq_null / dq_null_norm;

        // The quadratic model f(t) = a t + b t^2 along the basis vector picks the step t*
        if ( use_nullspace_steering && null_dim > 0 ) {
          computeManipHessianVecProduct( q, steer_n, options.nullspace_steering_fd_epsilon,
                                         steer_Hw_n );

          const double gn = manip_grad.dot( steer_n );
          const double b_coeff = 0.5 * steer_n.dot( steer_Hw_n );

          double t_star = steeringStep( gn, b_coeff, options.nullspace_steering_max_step );

          if ( std::abs( t_star ) > 1e-15 ) {
            null_dir = steer_n;
            if ( t_star < 0 ) {
              null_dir = -steer_n;
              t_star = -t_star;
            }
            dq_null_norm = t_star;
          }
        }

        // The steered direction is usually right, so it gets fewer halvings per direction
        bool step_accepted = false;
        double w_accepted = w;
        const int max_bt = use_nullspace_steering ? 2 : 3;

        for ( int dir = 0; dir < 2 && !step_accepted; ++dir ) {
          if ( dir == 0 ) {
            search_dir = null_dir;
          } else {
            search_dir = -null_dir;
          }

          double step =
              maxFeasibleStep( q, search_dir, bounds,
                               use_nullspace_steering ? dq_null_norm : options.manipulability_gain );
          if ( step < 1e-6 ) {
            continue;
          }

          for ( int bt = 0; bt < max_bt && fk_calls < max_fk_calls; ++bt ) {
            q_next = q + step * search_dir;
            clampToLimits( q_next, bounds );

            // The first correction drops its component along the step so it does not undo it
            bool corr_converged = false;
            for ( int corr = 0; corr < 2 && fk_calls < max_fk_calls; ++corr ) {
              evaluate( q_next );
              ++fk_calls;
              if ( e.norm() < options.exit_tolerance ) {
                corr_converged = true;
                break;
              }

              dampedLeastSquaresWithCache<DOF>( J, e, options.lambda_squared, dq, llt_cache );
              if ( corr == 0 ) {
                dq -= search_dir.dot( dq ) * search_dir;
              }
              q_next += dq;
              clampToLimits( q_next, bounds );
            }

            if ( !corr_converged ) {
              // A step whose last correction cannot be evaluated is not accepted
              if ( fk_calls >= max_fk_calls ) {
                break;
              }
              evaluate( q_next );
              ++fk_calls;
            }

            if ( e.norm() > max_refinement_error ) {
              step *= 0.5;
              continue;
            }

            const double w_after = computeManipulability( J_full_buffer );
            if ( w_after > w + 1e-8 ) {
              step_accepted = true;
              q = q_next;
              w_accepted = w_after;
              break;
            }

            step *= 0.5;
          }
        }

        // The search is deterministic, so retrying from the same q repeats the rejection
        if ( !step_accepted ) {
          break;
        }
        have_valid_kinematics = true;
        if ( w_accepted > w_best ) {
          q_best = q;
          w_best = w_accepted;
          e_best = e;
        }
        if ( fk_calls >= max_fk_calls ) {
          break;
        }
      }

      result.final_error = e_best;
      result.solution = q_best;
    }
  }

  if ( result.break_reason == BreakReason::MAX_ITERATIONS ) {
    // The last step moved q, so e still belongs to the previous iterate
    evaluate( q );
    set_result( BreakReason::MAX_ITERATIONS, options.max_iterations, e );
  }
  return result;
}

template<int DOF>
RefinementResult HalleySolver<DOF>::refine( const Eigen::Isometry3d &target_pose,
                                            const Eigen::VectorXd &q_start,
                                            const RefinementOptions &options ) const
{
  const int dof = model_->getDof();

  RefinementResult result;
  result.solution = q_start;

  // Refinement has no break reason, so invalid input returns q_start unchanged
  if ( dof <= 6 || q_start.size() != dof || !q_start.allFinite() ||
       !target_pose.matrix().allFinite() ||
       !validDynamicLimits( options.dynamic_joint_lower, options.dynamic_joint_upper, dof ) ) {
    return result;
  }

  // With a dynamic window every joint is bounded, continuous ones included, as in solve()
  JointBounds dynamic_bounds;
  const bool window = options.dynamic_joint_lower.size() > 0;
  if ( window ) {
    dynamic_bounds = JointBounds{ options.dynamic_joint_lower, options.dynamic_joint_upper,
                                  std::vector<bool>( dof, false ), std::vector<bool>( dof, false ) };
  }
  const JointBounds &bounds = window ? dynamic_bounds : model_bounds_;

  const auto &mask = options.task_mask;

  const double max_task_error = ( options.max_task_error > 0.0 )
                                    ? options.max_task_error
                                    : std::max( 10.0 * options.exit_tolerance, 1e-6 );

  VectorD q = q_start;

  Eigen::Isometry3d T_current;
  Eigen::MatrixXd J_full_buffer( 6, dof );
  model_->computeKinematics( q, T_current, J_full_buffer );
  Matrix6D J = J_full_buffer;
  int fk_calls = 1;

  const bool masked = std::find( mask.begin(), mask.end(), false ) != mask.end();
  const Eigen::Matrix3d mask_axes = target_pose.rotation() * options.task_mask_frame;
  auto applyMask = [&]( Eigen::Vector<double, 6> &e ) {
    if ( !masked ) {
      return;
    }
    Eigen::Vector<double, 6> e_mask;
    e_mask.head<3>().noalias() = mask_axes.transpose() * e.head<3>();
    e_mask.tail<3>().noalias() = mask_axes.transpose() * e.tail<3>();
    for ( int i = 0; i < 6; ++i ) {
      if ( !mask[i] ) {
        e_mask( i ) = 0.0;
      }
    }
    e.head<3>().noalias() = mask_axes * e_mask.head<3>();
    e.tail<3>().noalias() = mask_axes * e_mask.tail<3>();
  };

  Eigen::Vector<double, 6> e = computeTwistError( target_pose, T_current );
  applyMask( e );

  result.manipulability_before = computeManipulability( J_full_buffer );

  VectorD q_best = q;
  double error_best = e.norm();
  double w_current = result.manipulability_before;

  auto computeScore = [&]( double manip ) -> double {
    if ( options.manipulability_weight > 0.0 && manip > 1e-10 ) {
      return options.manipulability_weight * std::log( manip );
    }
    return 0.0;
  };

  double score_best = computeScore( w_current );

  LLTCache llt_cache;
  VectorD grad, dq_null, null_dir, search_dir, q_next, dq_corr;

  while ( fk_calls < options.max_fk_calls ) {
    if ( options.manipulability_weight > 0.0 ) {
      computeLogManipulabilityGradient<DOF>( J, grad, &w_current );
      grad *= options.manipulability_weight;
    } else {
      grad.setZero( dof );
    }

    projectToNullspaceSVD<DOF>( J, grad, dq_null );

    const double dq_norm = dq_null.norm();
    if ( dq_norm < 1e-15 ) {
      break;
    }
    null_dir = dq_null / dq_norm;

    bool step_accepted = false;

    for ( int dir = 0; dir < 2 && !step_accepted; ++dir ) {
      if ( dir == 0 ) {
        search_dir = null_dir;
      } else {
        search_dir = -null_dir;
      }

      double step = maxFeasibleStep( q, search_dir, bounds, options.step_size );
      if ( step < 1e-6 ) {
        continue;
      }

      for ( int bt = 0; bt < 4 && fk_calls < options.max_fk_calls; ++bt ) {
        q_next = q + step * search_dir;
        clampToLimits( q_next, bounds );

        bool evaluated = false;
        for ( int corr = 0; fk_calls < options.max_fk_calls; ++corr ) {
          model_->computeKinematics( q_next, T_current, J_full_buffer );
          ++fk_calls;
          J = J_full_buffer;
          e = computeTwistError( target_pose, T_current );
          applyMask( e );
          evaluated = true;

          if ( e.norm() < options.exit_tolerance || corr == 5 ) {
            break;
          }

          dampedLeastSquaresWithCache<DOF>( J, e, options.lambda_squared, dq_corr, llt_cache );
          q_next += dq_corr;
          clampToLimits( q_next, bounds );
          evaluated = false;
        }
        if ( !evaluated ) {
          break;
        }

        if ( e.norm() > max_task_error ) {
          step *= 0.5;
          continue;
        }

        const double w_new = computeManipulability( J_full_buffer );
        const double score_new = computeScore( w_new );

        if ( score_new > score_best + 1e-10 ) {
          step_accepted = true;
          q = q_next;
          w_current = w_new;
          score_best = score_new;
          q_best = q;
          error_best = e.norm();
          break;
        }
        step *= 0.5;
      }
    }

    // J is still at the last trial, and from q the same search would repeat
    if ( !step_accepted ) {
      break;
    }
  }

  if ( error_best > options.exit_tolerance ) {
    q_next = q_best;
    for ( int corr = 0; corr < 10; ++corr ) {
      model_->computeKinematics( q_next, T_current, J_full_buffer );
      J = J_full_buffer;
      e = computeTwistError( target_pose, T_current );
      applyMask( e );
      if ( e.norm() < options.exit_tolerance ) {
        q_best = q_next;
        break;
      }
      dampedLeastSquaresWithCache<DOF>( J, e, options.lambda_squared, dq_corr, llt_cache );
      q_next += dq_corr;
      clampToLimits( q_next, bounds );
    }
    model_->computeKinematics( q_next, T_current, J_full_buffer );
    e = computeTwistError( target_pose, T_current );
    applyMask( e );
    if ( e.norm() < error_best ) {
      q_best = q_next;
    }
  }

  result.solution = q_best;
  result.fk_calls = fk_calls;
  model_->computeKinematics( q_best, T_current, J_full_buffer );
  result.manipulability_after = computeManipulability( J_full_buffer );
  return result;
}

template class HalleySolver<5>;
template class HalleySolver<6>;
template class HalleySolver<7>;
template class HalleySolver<Eigen::Dynamic>;

} // namespace halley_ik
