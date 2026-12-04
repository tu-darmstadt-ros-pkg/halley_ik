/**
 * @file test_nullspace_steering.cpp
 * @brief Accuracy of the Hessian vector product and the quadratic model of nullspace steering
 */

// Pinocchio fwd header must be first
#include <pinocchio/fwd.hpp>

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

#include "halley_ik/core/manipulability.hpp"
#include "halley_ik/core/pinocchio_model.hpp"
#include "halley_ik/solver/damped_least_squares.hpp"
#include "halley_ik/solver/halley_solver.hpp"
#include "test_utils.hpp"

using namespace Eigen;

namespace
{

using Vector7d = Eigen::Matrix<double, 7, 1>;
using Matrix67d = Eigen::Matrix<double, 6, 7>;

class NullspaceSteeringUnit : public ::testing::Test
{
protected:
  void SetUp() override
  {
    std::string urdf_content = readUrdfFile( getUrdfPath( "athena_arm_simplified" ) );
    model = std::make_shared<halley_ik::PinocchioModel>();
    model->loadFromURDF( urdf_content, "base_link", "arm_end_link" );
    solver = std::make_unique<halley_ik::HalleySolver<7>>( model );
  }

  /// First nullspace basis vector of J, false at full rank
  static bool nullspaceBasis( const Matrix67d &J, Vector7d &n )
  {
    Vector7d dq_null;
    return halley_ik::projectAndExtractNullspaceSVD<7>( J, Vector7d::Zero(), dq_null, n ) > 0;
  }

  std::shared_ptr<halley_ik::PinocchioModel> model;
  std::unique_ptr<halley_ik::HalleySolver<7>> solver;
  std::mt19937 rng{ 42 };
};

TEST_F( NullspaceSteeringUnit, HessianVecProductAccuracy )
{
  // The directional difference must match the full numerical Hessian times n

  const auto &lower = model->getJointLowerLimits();
  const auto &upper = model->getJointUpperLimits();
  const int dof = model->getDof();
  const double eps = 1e-5;

  int pass_count = 0;
  const int num_tests = 20;

  std::cout << "\nHessian-vector product accuracy test (" << num_tests << " configs):\n";
  std::cout << std::left << std::setw( 6 ) << "test" << std::setw( 12 ) << "w" << std::setw( 12 )
            << "||Hw_n_fd||" << std::setw( 12 ) << "||H*n||" << std::setw( 12 ) << "rel_err"
            << std::setw( 8 ) << "pass" << std::endl;
  std::cout << std::string( 60, '-' ) << std::endl;

  for ( int t = 0; t < num_tests; ++t ) {
    VectorXd q = randomConfigWithinLimits( lower, upper, rng );

    const Matrix67d J = model->computeJacobian( q );
    Vector7d n;
    if ( !nullspaceBasis( J, n ) )
      continue;

    Eigen::Matrix<double, 7, 1> Hw_n_fd;
    solver->computeManipHessianVecProduct( Eigen::Matrix<double, 7, 1>( q ), n, eps, Hw_n_fd );

    Eigen::MatrixXd H_full( dof, dof );
    for ( int j = 0; j < dof; ++j ) {
      const Matrix67d Jp = model->computeJacobian( q + eps * VectorXd::Unit( dof, j ) );
      const Matrix67d Jm = model->computeJacobian( q - eps * VectorXd::Unit( dof, j ) );
      Eigen::Matrix<double, 7, 1> gp, gm;
      halley_ik::computeLogManipulabilityGradient<7>( Jp, gp );
      halley_ik::computeLogManipulabilityGradient<7>( Jm, gm );

      H_full.col( j ) = ( gp - gm ) / ( 2.0 * eps );
    }

    Eigen::VectorXd Hn_full = H_full * VectorXd( n );

    double norm_fd = Hw_n_fd.norm();
    double norm_full = Hn_full.norm();
    double diff = ( Hw_n_fd - Eigen::Matrix<double, 7, 1>( Hn_full ) ).norm();
    double rel_err = diff / std::max( norm_full, 1e-10 );

    double w = halley_ik::computeManipulability( J );

    bool pass = rel_err < 0.01;
    if ( pass )
      pass_count++;

    std::cout << std::fixed << std::setw( 6 ) << t << std::setw( 12 ) << std::setprecision( 4 ) << w
              << std::setw( 12 ) << std::setprecision( 4 ) << norm_fd << std::setw( 12 )
              << std::setprecision( 4 ) << norm_full << std::setw( 12 ) << std::setprecision( 6 )
              << rel_err << std::setw( 8 ) << ( pass ? "OK" : "FAIL" ) << std::endl;
  }

  std::cout << "\nPassed: " << pass_count << "/" << num_tests << std::endl;
  EXPECT_GE( pass_count, num_tests - 2 ); // Allow 2 near-singular failures
}

TEST_F( NullspaceSteeringUnit, SteeringStepRaisesManipulability )
{
  // The step from the quadratic model of log w along the basis vector must raise w
  const auto &lower = model->getJointLowerLimits();
  const auto &upper = model->getJointUpperLimits();
  const double max_step = 0.1;

  int checked = 0;
  int raised = 0;
  for ( int t = 0; t < 20; ++t ) {
    const VectorXd q = randomConfigWithinLimits( lower, upper, rng );
    const Matrix67d J = model->computeJacobian( q );
    Vector7d n;
    if ( !nullspaceBasis( J, n ) )
      continue;

    Vector7d g;
    double w;
    halley_ik::computeLogManipulabilityGradient<7>( J, g, &w );
    if ( w < 1e-8 )
      continue;

    Vector7d Hw_n;
    solver->computeManipHessianVecProduct( Vector7d( q ), n, 1e-5, Hw_n );
    const double t_star = halley_ik::steeringStep( g.dot( n ), 0.5 * n.dot( Hw_n ), max_step );

    const double w_stepped =
        halley_ik::computeManipulability( model->computeJacobian( q + t_star * VectorXd( n ) ) );
    ++checked;
    if ( w_stepped > w )
      ++raised;
  }

  std::cout << "Steering raised w on " << raised << "/" << checked << " samples" << std::endl;
  EXPECT_EQ( checked, 20 );
  // The full step overshoots on 3 of these samples, the solver halves such steps
  EXPECT_GE( raised, 16 );
}

TEST( SteeringStepTest, ClimbsTheModel )
{
  // Concave model, the maximum lies at -slope / (2 curvature)
  EXPECT_DOUBLE_EQ( halley_ik::steeringStep( 0.1, -1.0, 1.0 ), 0.05 );
  // Convex or flat model, the bound along the gradient
  EXPECT_DOUBLE_EQ( halley_ik::steeringStep( 0.1, 1.0, 0.2 ), 0.2 );
  EXPECT_DOUBLE_EQ( halley_ik::steeringStep( -0.1, 1.0, 0.2 ), -0.2 );
  EXPECT_DOUBLE_EQ( halley_ik::steeringStep( 0.1, 0.0, 0.2 ), 0.2 );
  EXPECT_DOUBLE_EQ( halley_ik::steeringStep( 0.0, 0.0, 0.2 ), 0.0 );
  // A far concave maximum is clamped
  EXPECT_DOUBLE_EQ( halley_ik::steeringStep( 1.0, -0.1, 0.2 ), 0.2 );
}

} // namespace

int main( int argc, char **argv )
{
  ::testing::InitGoogleTest( &argc, argv );
  return RUN_ALL_TESTS();
}
