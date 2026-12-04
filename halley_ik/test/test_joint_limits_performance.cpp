/**
 * @file test_joint_limits_performance.cpp
 * @brief HalleySolver on restrictive joint limits
 *
 * The Open Manipulator P limits every joint to +-pi/2.
 */

// Pinocchio fwd header must be first
#include <pinocchio/fwd.hpp>

#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "halley_ik/core/pinocchio_model.hpp"
#include "halley_ik/solver/halley_solver.hpp"
#include "test_utils.hpp"

using namespace Eigen;

namespace
{

class JointLimitTest : public ::testing::Test
{
protected:
  static constexpr int max_iterations = 100;
  static constexpr double exit_tolerance = 1e-10;
  static constexpr double minimum_step_size = 1e-14;
  static constexpr double relative_improvement_tolerance = 0.05;
  static constexpr int max_consecutive_grad_fails = 5;
  static constexpr int max_gradient_fails = 20;
  static constexpr double lambda_squared = 1e-10;
  static constexpr double max_angular_step_size = 1.0;
  static constexpr double max_linear_step_size = 0.1;

  static constexpr int num_random_tests = 1000;

  std::mt19937 rng{ 42 };
};

/// Continuous joints beyond +-pi stay on the seed's turn instead of jumping by 2 pi
TEST_F( JointLimitTest, AthenaArm_ContinuousJointsStayNearSeed )
{
  std::vector<std::string> joint_names = { "arm_joint_1", "arm_joint_2", "arm_joint_3",
                                           "arm_joint_4", "arm_joint_5", "arm_joint_6",
                                           "arm_joint_7" };
  auto model = std::make_shared<halley_ik::PinocchioModel>();
  ASSERT_TRUE( model->loadFromURDF( readUrdfFile( getUrdfPath( "athena_arm_simplified" ) ),
                                    "base_link", "arm_end_link", joint_names ) );
  halley_ik::HalleySolver<7> solver( model );

  VectorXd q_target( 7 );
  q_target << 4.0, 0.48, 0.05, -0.93, 3.2, 1.2, 7.0;
  VectorXd seed = q_target;
  seed( 0 ) += 0.1;
  seed( 4 ) += 0.1;
  seed( 6 ) += 0.1;

  halley_ik::SolverOptions options;
  options.max_iterations = max_iterations;
  options.exit_tolerance = exit_tolerance;
  options.minimum_step_size = minimum_step_size;
  options.relative_improvement_tolerance = relative_improvement_tolerance;
  options.max_consecutive_grad_fails = max_consecutive_grad_fails;
  options.max_gradient_fails = max_gradient_fails;
  options.lambda_squared = lambda_squared;
  options.max_linear_step_size = max_linear_step_size;
  options.max_angular_step_size = max_angular_step_size;
  auto result = solver.solve( solver.forwardKinematics( q_target ), seed, options );

  ASSERT_TRUE( result.success() );
  EXPECT_LT( ( result.solution - seed ).cwiseAbs().maxCoeff(), 0.5 ) << result.solution.transpose();
}

/// Reports per-joint limit violations of successful solutions
TEST_F( JointLimitTest, ValidateJointLimitViolations )
{
  std::string urdf_path = getUrdfPath( "open_manipulator_p" );
  std::cout << "Loading URDF from: " << urdf_path << std::endl;
  std::string urdf = readUrdfFile( urdf_path );

  std::vector<std::string> joint_names = { "joint1", "joint2", "joint3",
                                           "joint4", "joint5", "joint6" };

  auto model = std::make_shared<halley_ik::PinocchioModel>();
  ASSERT_TRUE( model->loadFromURDF( urdf, "base_link", "end_link", joint_names ) );

  halley_ik::HalleySolver<6> solver( model );

  VectorXd lower = model->getJointLowerLimits();
  VectorXd upper = model->getJointUpperLimits();

  halley_ik::SolverOptions options;
  options.max_iterations = max_iterations;
  options.exit_tolerance = exit_tolerance;
  options.minimum_step_size = minimum_step_size;
  options.relative_improvement_tolerance = relative_improvement_tolerance;
  options.max_consecutive_grad_fails = max_consecutive_grad_fails;
  options.max_gradient_fails = max_gradient_fails;
  options.lambda_squared = lambda_squared;
  options.max_linear_step_size = max_linear_step_size;
  options.max_angular_step_size = max_angular_step_size;
  options.algorithm = halley_ik::Algorithm::QUIK;
  options.weighted_pseudoinverse = true;

  std::vector<int> violations_per_joint( 6, 0 );
  std::vector<double> max_violation_per_joint( 6, 0.0 );
  int total_successes = 0;
  int solutions_with_violations = 0;

  std::cout << "\n=== Joint Limit Violation Analysis ===" << std::endl;

  for ( int test_idx = 0; test_idx < num_random_tests; ++test_idx ) {
    VectorXd q_target = randomConfigWithinLimits( lower, upper, rng );
    Isometry3d T_target = solver.forwardKinematics( q_target );

    VectorXd q_seed = randomConfigWithinLimits( lower, upper, rng );

    auto result = solver.solve( T_target, q_seed, options );

    if ( result.success() ) {
      total_successes++;
      bool has_violation = false;

      for ( int j = 0; j < 6; ++j ) {
        double violation = 0.0;
        if ( result.solution( j ) < lower( j ) ) {
          violation = lower( j ) - result.solution( j );
        } else if ( result.solution( j ) > upper( j ) ) {
          violation = result.solution( j ) - upper( j );
        }

        if ( violation > 1e-6 ) {
          has_violation = true;
          violations_per_joint[j]++;
          max_violation_per_joint[j] = std::max( max_violation_per_joint[j], violation );
        }
      }

      if ( has_violation ) {
        solutions_with_violations++;
      }
    }
  }

  std::cout << "\nSuccessful IK solutions: " << total_successes << "/" << num_random_tests
            << std::endl;
  std::cout << "Solutions with limit violations: " << solutions_with_violations << " ("
            << std::fixed << std::setprecision( 1 )
            << ( 100.0 * solutions_with_violations / std::max( 1, total_successes ) ) << "%)"
            << std::endl;

  std::cout << "\nPer-joint violation statistics:" << std::endl;
  for ( int j = 0; j < 6; ++j ) {
    std::cout << "  " << joint_names[j] << ": " << violations_per_joint[j] << " violations";
    if ( violations_per_joint[j] > 0 ) {
      std::cout << ", max violation: " << std::fixed << std::setprecision( 4 )
                << max_violation_per_joint[j] << " rad ("
                << max_violation_per_joint[j] * 180.0 / M_PI << " deg)";
    }
    std::cout << std::endl;
  }

  EXPECT_EQ( solutions_with_violations, 0 ) << "solutions outside the joint limits";

  // Single-shot success from random seeds at 1e-10 within +-pi/2 limits is 643 of 1000 here
  EXPECT_GE( total_successes, num_random_tests * 0.3 ) << "Success rate should be at least 30%";

  RecordProperty( "TotalSuccesses", total_successes );
  RecordProperty( "SolutionsWithViolations", solutions_with_violations );
}

} // namespace

int main( int argc, char **argv )
{
  ::testing::InitGoogleTest( &argc, argv );
  return RUN_ALL_TESTS();
}
