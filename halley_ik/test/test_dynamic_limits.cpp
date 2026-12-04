/**
 * @file test_dynamic_limits.cpp
 * @brief Dynamic joint limits, refinement and the free rotation axis of HalleySolver
 */

// Pinocchio fwd header must be first
#include <pinocchio/fwd.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "halley_ik/core/manipulability.hpp"
#include "halley_ik/core/pinocchio_model.hpp"
#include "halley_ik/core/twist_error.hpp"
#include "halley_ik/solver/halley_solver.hpp"
#include "test_utils.hpp"

using namespace Eigen;

namespace
{

/// Velocity window [max(pos_lower, q - v_max dt), min(pos_upper, q + v_max dt)]
void computeDynamicLimits( const VectorXd &q_current, const VectorXd &vel_limits, double dt,
                           const VectorXd &pos_lower, const VectorXd &pos_upper,
                           VectorXd &dyn_lower, VectorXd &dyn_upper )
{
  const int dof = q_current.size();
  dyn_lower.resize( dof );
  dyn_upper.resize( dof );
  for ( int i = 0; i < dof; ++i ) {
    double max_step = vel_limits( i ) * dt;
    dyn_lower( i ) = std::max( pos_lower( i ), q_current( i ) - max_step );
    dyn_upper( i ) = std::min( pos_upper( i ), q_current( i ) + max_step );
  }
}

/// Configuration inside the velocity window of q_current, so its pose is reachable
VectorXd perturbConfigWithinVelBox( const VectorXd &q_current, const VectorXd &vel_limits,
                                    double dt, const VectorXd &pos_lower, const VectorXd &pos_upper,
                                    std::mt19937 &rng )
{
  const int dof = q_current.size();
  VectorXd q_target( dof );
  for ( int j = 0; j < dof; ++j ) {
    double max_step = vel_limits( j ) * dt;
    double lo = std::max( pos_lower( j ), q_current( j ) - max_step );
    double hi = std::min( pos_upper( j ), q_current( j ) + max_step );
    std::uniform_real_distribution<double> dist( lo, hi );
    q_target( j ) = dist( rng );
  }
  return q_target;
}

struct RobotConfig {
  std::string urdf_name;
  std::string base_link;
  std::string tip_link;
  VectorXd vel_limits; // rad/s per joint
};

RobotConfig makeAthena()
{
  RobotConfig r;
  r.urdf_name = "athena_arm_simplified";
  r.base_link = "base_link";
  r.tip_link = "arm_end_link";
  r.vel_limits.resize( 7 );
  r.vel_limits << M_PI / 4, M_PI / 4, M_PI / 3, M_PI / 3, M_PI / 3, M_PI / 2, M_PI / 2;
  return r;
}

} // anonymous namespace

class DynamicLimitsUnit : public ::testing::Test
{
protected:
  void SetUp() override
  {
    auto robot = makeAthena();
    std::string urdf = readUrdfFile( getUrdfPath( robot.urdf_name ) );
    model_ = std::make_shared<halley_ik::PinocchioModel>();
    model_->loadFromURDF( urdf, robot.base_link, robot.tip_link );
    solver_ = std::make_unique<halley_ik::HalleySolver<Eigen::Dynamic>>( model_ );
    vel_limits_ = robot.vel_limits;
    pos_lower_ = model_->getJointLowerLimits();
    pos_upper_ = model_->getJointUpperLimits();
    dof_ = model_->getDof();
  }

  std::shared_ptr<halley_ik::PinocchioModel> model_;
  std::unique_ptr<halley_ik::HalleySolver<Eigen::Dynamic>> solver_;
  VectorXd vel_limits_;
  VectorXd pos_lower_;
  VectorXd pos_upper_;
  int dof_;
};

TEST_F( DynamicLimitsUnit, DynamicLimitsRespected )
{
  const auto &continuous = model_->getJointContinuousFlags();
  ASSERT_TRUE( std::find( continuous.begin(), continuous.end(), true ) != continuous.end() )
      << "the window must bound continuous joints too, so Athena needs some";

  std::mt19937 rng( 42 );
  const double dt = 0.01;

  halley_ik::SolverOptions opts;
  opts.algorithm = halley_ik::Algorithm::QUIK;
  opts.weighted_pseudoinverse = true;
  opts.exit_tolerance = 1e-10;
  opts.lambda_squared = 1e-10;

  int total = 0;
  int success = 0;
  int violations = 0;

  for ( int i = 0; i < 200; ++i ) {
    VectorXd q_current = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );

    VectorXd dyn_lower, dyn_upper;
    computeDynamicLimits( q_current, vel_limits_, dt, pos_lower_, pos_upper_, dyn_lower, dyn_upper );

    opts.dynamic_joint_lower = dyn_lower;
    opts.dynamic_joint_upper = dyn_upper;

    VectorXd q_target =
        perturbConfigWithinVelBox( q_current, vel_limits_, dt, pos_lower_, pos_upper_, rng );
    Isometry3d target = model_->forwardKinematics( q_target );

    auto result = solver_->solve( target, q_current, opts );
    total++;

    if ( result.success() ) {
      success++;
      for ( int j = 0; j < dof_; ++j ) {
        if ( result.solution( j ) < dyn_lower( j ) - 1e-6 ||
             result.solution( j ) > dyn_upper( j ) + 1e-6 ) {
          violations++;
          EXPECT_GE( result.solution( j ), dyn_lower( j ) - 1e-6 )
              << "Joint " << j << " below dynamic lower limit";
          EXPECT_LE( result.solution( j ), dyn_upper( j ) + 1e-6 )
              << "Joint " << j << " above dynamic upper limit";
        }
      }
    }
  }

  std::cout << "DynamicLimitsRespected: " << success << "/" << total << " success, " << violations
            << " violations" << std::endl;
  EXPECT_EQ( violations, 0 ) << "Dynamic limits were violated";
  EXPECT_GT( success, total / 2 ) << "Too few successes";
}

TEST_F( DynamicLimitsUnit, ConcurrentSolvesKeepOwnLimits )
{
  halley_ik::SolverOptions opts;
  opts.weighted_pseudoinverse = true;
  opts.exit_tolerance = 1e-10;
  opts.lambda_squared = 1e-10;

  std::atomic<int> violations{ 0 };
  std::atomic<int> wrong_solutions{ 0 };
  auto worker = [&]( unsigned seed ) {
    std::mt19937 rng( seed );
    halley_ik::SolverOptions o = opts;
    for ( int i = 0; i < 2000; ++i ) {
      VectorXd q_current = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
      computeDynamicLimits( q_current, vel_limits_, 0.01, pos_lower_, pos_upper_,
                            o.dynamic_joint_lower, o.dynamic_joint_upper );
      VectorXd q_target =
          perturbConfigWithinVelBox( q_current, vel_limits_, 0.01, pos_lower_, pos_upper_, rng );
      const Isometry3d target = model_->forwardKinematics( q_target );
      auto result = solver_->solve( target, q_current, o );
      for ( int j = 0; j < dof_; ++j ) {
        if ( result.solution( j ) < o.dynamic_joint_lower( j ) - 1e-6 ||
             result.solution( j ) > o.dynamic_joint_upper( j ) + 1e-6 ) {
          violations++;
          break;
        }
      }
      if ( result.success() &&
           !model_->forwardKinematics( result.solution ).isApprox( target, 1e-6 ) ) {
        wrong_solutions++;
      }
    }
  };
  std::thread a( worker, 1 );
  std::thread b( worker, 2 );
  a.join();
  b.join();

  EXPECT_EQ( violations.load(), 0 );
  EXPECT_EQ( wrong_solutions.load(), 0 );

  // A solver that ran windowed solves must match a fresh one on unwindowed solves
  std::mt19937 rng( 3 );
  halley_ik::HalleySolver<Eigen::Dynamic> fresh( model_ );
  for ( int i = 0; i < 20; ++i ) {
    VectorXd seed = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
    const Isometry3d target =
        model_->forwardKinematics( randomConfigWithinLimits( pos_lower_, pos_upper_, rng ) );
    auto shared_result = solver_->solve( target, seed, opts );
    auto fresh_result = fresh.solve( target, seed, opts );
    EXPECT_EQ( shared_result.break_reason, fresh_result.break_reason );
    EXPECT_TRUE( shared_result.solution.isApprox( fresh_result.solution, 1e-9 ) );
  }
}

TEST_F( DynamicLimitsUnit, FreeRotationAxisLeavesOnlyThatRotation )
{
  std::mt19937 rng( 17 );
  halley_ik::SolverOptions opts;
  opts.free_rotation_axis = Eigen::Vector3d::UnitX();
  int converged = 0;
  int turned = 0;
  for ( int i = 0; i < 100; ++i ) {
    const Isometry3d target =
        model_->forwardKinematics( randomConfigWithinLimits( pos_lower_, pos_upper_, rng ) );
    const VectorXd seed = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
    const auto r = solver_->solve( target, seed, opts );
    if ( !r.success() ) {
      continue;
    }
    ++converged;
    const Eigen::AngleAxisd turn( target.rotation().transpose() *
                                  model_->forwardKinematics( r.solution ).rotation() );
    const Eigen::Vector3d w = turn.angle() * turn.axis();
    EXPECT_LT( std::abs( w.y() ), 1e-4 ) << "sample " << i;
    EXPECT_LT( std::abs( w.z() ), 1e-4 ) << "sample " << i;
    turned += std::abs( w.x() ) > 1e-2;
  }
  EXPECT_GT( converged, 30 );
  EXPECT_GT( turned, 10 ) << "too few samples use the free axis";
}

TEST_F( DynamicLimitsUnit, FiveDofConvergesInATightWindow )
{
  // A controller cycle, the target lies within half the 1 mrad window
  std::mt19937 rng( 23 );
  halley_ik::SolverOptions opts;
  opts.free_rotation_axis = Eigen::Vector3d::UnitZ();
  for ( int i = 0; i < 100; ++i ) {
    const VectorXd seed =
        randomConfigWithinLimits( pos_lower_.array() + 1e-3, pos_upper_.array() - 1e-3, rng );
    const Isometry3d target = model_->forwardKinematics(
        randomConfigWithinLimits( seed.array() - 5e-4, seed.array() + 5e-4, rng ) );
    opts.dynamic_joint_lower = ( seed.array() - 1e-3 ).max( pos_lower_.array() );
    opts.dynamic_joint_upper = ( seed.array() + 1e-3 ).min( pos_upper_.array() );
    const auto r = solver_->solve( target, seed, opts );
    EXPECT_EQ( r.break_reason, halley_ik::BreakReason::TOLERANCE ) << "sample " << i;
    EXPECT_LE( r.iterations, 3 ) << "sample " << i;
  }
}

TEST_F( DynamicLimitsUnit, RefineMasksInTheMaskFrame )
{
  std::mt19937 rng( 19 );
  halley_ik::RefinementOptions opts;
  opts.task_mask = { true, true, true, true, true, false };
  opts.task_mask_frame = Eigen::AngleAxisd( M_PI / 2, Eigen::Vector3d::UnitY() ).toRotationMatrix();
  int changed = 0;
  for ( int i = 0; i < 20; ++i ) {
    const VectorXd q = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
    const Isometry3d target = model_->forwardKinematics( q );
    const auto r = solver_->refine( target, q, opts );
    const Eigen::AngleAxisd turn( target.rotation().transpose() *
                                  model_->forwardKinematics( r.solution ).rotation() );
    const Eigen::Vector3d w = turn.angle() * turn.axis();
    EXPECT_LT( std::abs( w.y() ), 1e-4 ) << "sample " << i;
    EXPECT_LT( std::abs( w.z() ), 1e-4 ) << "sample " << i;
    changed += ( r.solution - q ).norm() > 1e-2;
  }
  EXPECT_GT( changed, 10 ) << "refine must move the configuration";
}

TEST_F( DynamicLimitsUnit, RefinementRespectsLimits )
{
  std::mt19937 rng( 42 );
  const double dt = 0.02;

  halley_ik::SolverOptions opts;
  opts.algorithm = halley_ik::Algorithm::QUIK;
  opts.weighted_pseudoinverse = true;
  opts.optimize_manipulability = true;
  opts.nullspace_steering = true;
  opts.exit_tolerance = 1e-10;
  opts.lambda_squared = 1e-10;

  int violations = 0;
  int successes = 0;

  for ( int i = 0; i < 200; ++i ) {
    VectorXd q_current = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );

    VectorXd dyn_lower, dyn_upper;
    computeDynamicLimits( q_current, vel_limits_, dt, pos_lower_, pos_upper_, dyn_lower, dyn_upper );

    opts.dynamic_joint_lower = dyn_lower;
    opts.dynamic_joint_upper = dyn_upper;

    VectorXd q_target =
        perturbConfigWithinVelBox( q_current, vel_limits_, dt, pos_lower_, pos_upper_, rng );
    Isometry3d target = model_->forwardKinematics( q_target );

    auto result = solver_->solve( target, q_current, opts );
    if ( !result.success() )
      continue;
    successes++;

    for ( int j = 0; j < dof_; ++j ) {
      if ( result.solution( j ) < dyn_lower( j ) - 1e-6 ||
           result.solution( j ) > dyn_upper( j ) + 1e-6 ) {
        violations++;
      }
    }
  }

  std::cout << "RefinementRespectsLimits: " << successes << " successes, " << violations
            << " violations" << std::endl;
  EXPECT_EQ( violations, 0 );
  EXPECT_GT( successes, 50 );
}

TEST_F( DynamicLimitsUnit, InvalidInputIsRejected )
{
  const VectorXd seed = 0.5 * ( pos_lower_ + pos_upper_ );
  const Eigen::Isometry3d target = solver_->forwardKinematics( seed );
  halley_ik::SolverOptions opts;
  auto reason = [&]( const Eigen::Isometry3d &t, const VectorXd &q ) {
    return solver_->solve( t, q, opts ).break_reason;
  };
  EXPECT_EQ( reason( target, VectorXd::Zero( dof_ + 1 ) ), halley_ik::BreakReason::INVALID_INPUT );
  VectorXd nan_seed = seed;
  nan_seed( 1 ) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ( reason( target, nan_seed ), halley_ik::BreakReason::INVALID_INPUT );
  Eigen::Isometry3d nan_target = target;
  nan_target.translation().x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ( reason( nan_target, seed ), halley_ik::BreakReason::INVALID_INPUT );
  opts.dynamic_joint_lower = seed.array() + 0.1;
  opts.dynamic_joint_upper = seed.array() - 0.1;
  EXPECT_EQ( reason( target, seed ), halley_ik::BreakReason::INVALID_INPUT ) << "inverted window";
}

TEST_F( DynamicLimitsUnit, RefineStopsAfterAFullyRejectedIteration )
{
  std::mt19937 rng( 11 );
  halley_ik::RefinementOptions opts;
  opts.max_fk_calls = 1000;
  opts.max_task_error = 1e-300; // no corrected step gets this close, so every trial is rejected
  for ( int i = 0; i < 10; ++i ) {
    const VectorXd q = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
    const auto r = solver_->refine( solver_->forwardKinematics( q ), q, opts );
    // One iteration tries two directions with four step sizes
    EXPECT_LE( r.fk_calls, 1 + 2 * 4 * 6 ) << "sample " << i;
  }
}

TEST_F( DynamicLimitsUnit, RefineKeepsContinuousJointsInTheWindow )
{
  VectorXd q( dof_ );
  q << 0.3, 0.9, 0.5, -1.4, 0.4, 0.2, 0.0;
  halley_ik::RefinementOptions opts;
  opts.lambda_squared = 1e-6;
  opts.dynamic_joint_lower = q.array() - 0.02;
  opts.dynamic_joint_upper = q.array() + 0.02;
  const auto r = solver_->refine( solver_->forwardKinematics( q ), q, opts );
  for ( int i = 0; i < dof_; ++i ) {
    EXPECT_GE( r.solution( i ), opts.dynamic_joint_lower( i ) - 1e-9 ) << "joint " << i;
    EXPECT_LE( r.solution( i ), opts.dynamic_joint_upper( i ) + 1e-9 ) << "joint " << i;
  }
}

TEST_F( DynamicLimitsUnit, RefineReturnsTheStartForInvalidDynamicLimits )
{
  std::mt19937 rng( 13 );
  const VectorXd q = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
  const Isometry3d target = solver_->forwardKinematics( q );
  halley_ik::RefinementOptions valid;
  valid.dynamic_joint_lower = pos_lower_;
  valid.dynamic_joint_upper = pos_upper_;
  ASSERT_FALSE( solver_->refine( target, q, valid ).solution.isApprox( q ) )
      << "q must be refinable";

  halley_ik::RefinementOptions wrong_size = valid;
  wrong_size.dynamic_joint_lower = pos_lower_.head( dof_ - 1 );
  halley_ik::RefinementOptions inverted = valid;
  inverted.dynamic_joint_lower = q.array() + 0.1;
  inverted.dynamic_joint_upper = q.array() - 0.1;
  for ( const auto &opts : { wrong_size, inverted } ) {
    const auto r = solver_->refine( target, q, opts );
    EXPECT_TRUE( r.solution == q );
    EXPECT_EQ( r.fk_calls, 0 );
  }
}

TEST_F( DynamicLimitsUnit, FinalErrorBelongsToTheReturnedSolution )
{
  std::mt19937 rng( 3 );
  halley_ik::SolverOptions max_iterations;
  max_iterations.max_iterations = 1;
  halley_ik::SolverOptions min_step;
  min_step.minimum_step_size = 10.0;
  for ( const auto &opts : { max_iterations, min_step } ) {
    for ( int i = 0; i < 20; ++i ) {
      const Eigen::Isometry3d target =
          solver_->forwardKinematics( randomConfigWithinLimits( pos_lower_, pos_upper_, rng ) );
      const VectorXd seed = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
      const auto r = solver_->solve( target, seed, opts );
      ASSERT_NE( r.break_reason, halley_ik::BreakReason::TOLERANCE );
      const Eigen::Vector<double, 6> error =
          halley_ik::computeTwistError( target, solver_->forwardKinematics( r.solution ) );
      EXPECT_NEAR( ( r.final_error - error ).norm(), 0.0, 1e-9 ) << "sample " << i;
    }
  }
}

TEST_F( DynamicLimitsUnit, RefinedSolutionsMeetTheExitTolerance )
{
  std::mt19937 rng( 5 );
  halley_ik::SolverOptions opts;
  // Tight enough that the refinement's Newton corrections do not always reach it
  opts.exit_tolerance = 1e-8;
  opts.optimize_manipulability = true;
  opts.manipulability_threshold = 1.0; // refine every solution
  int checked = 0;
  for ( int i = 0; i < 100; ++i ) {
    const VectorXd q_target = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
    const VectorXd seed = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
    const Eigen::Isometry3d target = solver_->forwardKinematics( q_target );
    const auto r = solver_->solve( target, seed, opts );
    if ( r.break_reason != halley_ik::BreakReason::TOLERANCE ) {
      continue;
    }
    ++checked;
    const double error =
        halley_ik::computeTwistError( target, solver_->forwardKinematics( r.solution ) ).norm();
    EXPECT_LE( error, opts.exit_tolerance ) << "sample " << i;
  }
  EXPECT_GT( checked, 50 );
}

TEST_F( DynamicLimitsUnit, FiveDofRefinementImprovesManipulability )
{
  std::mt19937 rng( 9 );
  halley_ik::SolverOptions opts;
  opts.free_rotation_axis = Eigen::Vector3d::UnitZ();
  halley_ik::SolverOptions refined = opts;
  refined.optimize_manipulability = true;
  refined.manipulability_threshold = 1.0;
  double gain = 0.0;
  for ( int i = 0; i < 200; ++i ) {
    const VectorXd q_target = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
    const VectorXd seed = randomConfigWithinLimits( pos_lower_, pos_upper_, rng );
    const Eigen::Isometry3d target = solver_->forwardKinematics( q_target );
    const auto plain = solver_->solve( target, seed, opts );
    const auto better = solver_->solve( target, seed, refined );
    if ( plain.break_reason != halley_ik::BreakReason::TOLERANCE ||
         better.break_reason != halley_ik::BreakReason::TOLERANCE ) {
      continue;
    }
    Eigen::Isometry3d T;
    Eigen::MatrixXd J;
    model_->computeKinematics( plain.solution, T, J );
    const double w_plain = halley_ik::computeManipulability( J );
    model_->computeKinematics( better.solution, T, J );
    gain += halley_ik::computeManipulability( J ) - w_plain;
  }
  // The full Jacobian gains about 0.36 here, the rank 5 projected one about 0.08
  EXPECT_GT( gain, 0.2 ) << "refinement does not use the full Jacobian in 5-DOF mode";
}
