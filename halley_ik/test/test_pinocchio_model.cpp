#include <pinocchio/fwd.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>

#include "halley_ik/core/geometric_hessian.hpp"
#include "halley_ik/core/manipulability.hpp"
#include "halley_ik/core/pinocchio_model.hpp"
#include "halley_ik/core/twist_error.hpp"

#include "test_utils.hpp"

namespace
{

// Three revolute joints on a base that is rotated against the root
const char *kRotatedBaseUrdf = R"(
<robot name="rotated_base">
  <link name="world"/>
  <link name="base"/>
  <joint name="mount" type="fixed">
    <parent link="world"/><child link="base"/>
    <origin xyz="0.1 0.2 0.3" rpy="0.4 -0.7 1.2"/>
  </joint>
  <link name="l1"><inertial><mass value="1"/><origin xyz="0 0 0.2"/>
    <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="l2"><inertial><mass value="1"/><origin xyz="0.2 0 0"/>
    <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="tip"><inertial><mass value="0.5"/><origin xyz="0 0.1 0"/>
    <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
    <axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.4"/><axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="tip"/>
    <origin xyz="0.4 0 0"/><axis xyz="1 0 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
</robot>)";

std::string athenaArm() { return readUrdfFile( getUrdfPath( "athena_arm_simplified" ) ); }

} // namespace

TEST( PinocchioModel, JacobianIsExpressedInTheBaseFrame )
{
  halley_ik::PinocchioModel model;
  ASSERT_TRUE( model.loadFromURDF( kRotatedBaseUrdf, "base", "tip" ) );
  const Eigen::VectorXd q = ( Eigen::VectorXd( 3 ) << 0.3, -0.5, 0.8 ).finished();
  const Eigen::MatrixXd J = model.computeJacobian( q );
  const Eigen::Isometry3d T = model.forwardKinematics( q );

  constexpr double h = 1e-7;
  for ( int i = 0; i < 3; ++i ) {
    Eigen::VectorXd q_h = q;
    q_h( i ) += h;
    // Base-frame twist of the tip, the same convention as computeTwistError
    const Eigen::Vector<double, 6> fd =
        halley_ik::computeTwistError( model.forwardKinematics( q_h ), T ) / h;
    EXPECT_LT( ( fd - J.col( i ) ).norm(), 1e-5 ) << "joint " << i;
  }
}

TEST( PinocchioModel, PoseAndJacobianAreRelativeToTheBaseFrame )
{
  halley_ik::PinocchioModel in_base, in_world;
  ASSERT_TRUE( in_base.loadFromURDF( kRotatedBaseUrdf, "base", "tip" ) );
  ASSERT_TRUE( in_world.loadFromURDF( kRotatedBaseUrdf, "world", "tip" ) );
  Eigen::Isometry3d mount = Eigen::Isometry3d::Identity();
  mount.translation() << 0.1, 0.2, 0.3;
  mount.linear() = ( Eigen::AngleAxisd( 1.2, Eigen::Vector3d::UnitZ() ) *
                     Eigen::AngleAxisd( -0.7, Eigen::Vector3d::UnitY() ) *
                     Eigen::AngleAxisd( 0.4, Eigen::Vector3d::UnitX() ) )
                       .toRotationMatrix();
  const Eigen::VectorXd q = ( Eigen::VectorXd( 3 ) << 0.3, -0.5, 0.8 ).finished();
  EXPECT_TRUE(
      in_world.forwardKinematics( q ).isApprox( mount * in_base.forwardKinematics( q ), 1e-12 ) );
  const Eigen::MatrixXd J_base = in_base.computeJacobian( q );
  const Eigen::MatrixXd J_world = in_world.computeJacobian( q );
  EXPECT_TRUE( J_world.topRows<3>().isApprox( mount.linear() * J_base.topRows<3>(), 1e-12 ) );
  EXPECT_TRUE( J_world.bottomRows<3>().isApprox( mount.linear() * J_base.bottomRows<3>(), 1e-12 ) );
}

TEST( PinocchioModel, BaseFrameAfterAMovingJointKeepsItsPlacement )
{
  // l1 sits at the identity of j1, so only its moving parent tells it apart from the world
  halley_ik::PinocchioModel in_l1, world_to_l1, in_world;
  ASSERT_TRUE( in_l1.loadFromURDF( kRotatedBaseUrdf, "l1", "tip" ) );
  ASSERT_TRUE( world_to_l1.loadFromURDF( kRotatedBaseUrdf, "world", "l1" ) );
  ASSERT_TRUE( in_world.loadFromURDF( kRotatedBaseUrdf, "world", "tip" ) );
  ASSERT_EQ( in_l1.getDof(), 2 );
  const Eigen::Vector2d q( -0.5, 0.8 );
  const Eigen::Isometry3d l1 = world_to_l1.forwardKinematics( Eigen::VectorXd::Zero( 1 ) );
  const Eigen::VectorXd q_world = ( Eigen::VectorXd( 3 ) << 0.0, q( 0 ), q( 1 ) ).finished();
  EXPECT_TRUE(
      in_world.forwardKinematics( q_world ).isApprox( l1 * in_l1.forwardKinematics( q ), 1e-12 ) );
  const Eigen::MatrixXd J_l1 = in_l1.computeJacobian( q );
  const Eigen::MatrixXd J_world = in_world.computeJacobian( q_world ).rightCols<2>();
  EXPECT_TRUE( J_world.topRows<3>().isApprox( l1.linear() * J_l1.topRows<3>(), 1e-12 ) );
  EXPECT_TRUE( J_world.bottomRows<3>().isApprox( l1.linear() * J_l1.bottomRows<3>(), 1e-12 ) );
}

TEST( PinocchioModel, GravityDerivativeMatchesFiniteDifferences )
{
  halley_ik::PinocchioModel model;
  ASSERT_TRUE( model.loadFromURDF( kRotatedBaseUrdf, "base", "tip" ) );
  const Eigen::VectorXd q = ( Eigen::VectorXd( 3 ) << 0.3, -0.5, 0.8 ).finished();
  Eigen::VectorXd tau, tau_h;
  Eigen::MatrixXd dtau, unused;
  model.computeGravity( q, tau, dtau );
  EXPECT_GT( tau.norm(), 0.1 );

  constexpr double h = 1e-7;
  for ( int i = 0; i < 3; ++i ) {
    Eigen::VectorXd q_h = q;
    q_h( i ) += h;
    model.computeGravity( q_h, tau_h, unused );
    EXPECT_LT( ( ( tau_h - tau ) / h - dtau.col( i ) ).norm(), 1e-4 ) << "joint " << i;
  }
}

TEST( Manipulability, LogGradientMatchesFiniteDifferences )
{
  halley_ik::PinocchioModel model;
  ASSERT_TRUE( model.loadFromURDF( athenaArm(), "base_link", "arm_end_link" ) );
  auto log_w = [&]( const Eigen::VectorXd &q ) {
    return std::log( halley_ik::computeManipulability( model.computeJacobian( q ) ) );
  };
  std::mt19937 rng( 3 );
  std::uniform_real_distribution<double> angle( -2.0, 2.0 );
  for ( int sample = 0; sample < 20; ++sample ) {
    Eigen::VectorXd q( 7 );
    for ( int i = 0; i < 7; ++i ) { q( i ) = angle( rng ); }
    const auto [gradient, w] =
        halley_ik::computeLogManipulabilityGradient( model.computeJacobian( q ) );
    if ( w < 1e-3 ) {
      continue;
    }
    constexpr double h = 1e-6;
    for ( int i = 0; i < 7; ++i ) {
      Eigen::VectorXd q_p = q, q_m = q;
      q_p( i ) += h;
      q_m( i ) -= h;
      EXPECT_NEAR( gradient( i ), ( log_w( q_p ) - log_w( q_m ) ) / ( 2.0 * h ), 1e-4 )
          << "sample " << sample << " joint " << i;
    }
  }
}

TEST( GeometricHessian, ProductMatchesFiniteDifferences )
{
  halley_ik::PinocchioModel model;
  ASSERT_TRUE( model.loadFromURDF( athenaArm(), "base_link", "arm_end_link" ) );
  std::mt19937 rng( 5 );
  std::uniform_real_distribution<double> angle( -2.0, 2.0 );
  for ( int sample = 0; sample < 20; ++sample ) {
    Eigen::Vector<double, 7> q, dq;
    for ( int i = 0; i < 7; ++i ) {
      q( i ) = angle( rng );
      dq( i ) = angle( rng );
    }
    const Eigen::Matrix<double, 6, 7> J = model.computeJacobian( q );
    Eigen::Matrix<double, 6, 7> A;
    halley_ik::computeGeometricHessianProduct<7>( J, dq, A );
    constexpr double h = 1e-6;
    const Eigen::MatrixXd fd =
        ( model.computeJacobian( q + h * dq ) - model.computeJacobian( q - h * dq ) ) / ( 2.0 * h );
    EXPECT_LT( ( A - fd ).norm(), 1e-6 ) << "sample " << sample;
  }
}

TEST( PinocchioModel, SetJointPositionLimitsKeepsContinuousJoints )
{
  halley_ik::PinocchioModel model;
  ASSERT_TRUE( model.loadFromURDF( athenaArm(), "base_link", "arm_end_link" ) );
  const auto &continuous = model.getJointContinuousFlags();
  const Eigen::VectorXd lower_before = model.getJointLowerLimits();
  const Eigen::VectorXd lower = Eigen::VectorXd::Constant( model.getDof(), -0.5 );
  const Eigen::VectorXd upper = Eigen::VectorXd::Constant( model.getDof(), 0.5 );
  EXPECT_FALSE( model.setJointPositionLimits( upper, lower ) );
  EXPECT_FALSE( model.setJointPositionLimits( lower.head( 1 ), upper.head( 1 ) ) );
  ASSERT_TRUE( model.setJointPositionLimits( lower, upper ) );
  ASSERT_TRUE( std::find( continuous.begin(), continuous.end(), true ) != continuous.end() );
  for ( int i = 0; i < model.getDof(); ++i ) {
    const double expected = continuous[i] ? lower_before( i ) : -0.5;
    EXPECT_DOUBLE_EQ( model.getJointLowerLimits()( i ), expected ) << "joint " << i;
  }
}
