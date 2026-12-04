/**
 * @file test_moveit_integration.cpp
 * @brief HalleyIkPlugin loaded by RobotModelLoader and used through MoveIt's IK clients
 *
 * Runs on Panda and on the kinematic-only Athena arm of the halley_ik tests.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <typeinfo>
#include <vector>

#include <ament_index_cpp/get_package_share_path.hpp>
#include <moveit/constraint_samplers/default_constraint_samplers.hpp>
#include <moveit/kinematic_constraints/kinematic_constraint.hpp>
#include <moveit/kinematic_constraints/utils.hpp>
#include <moveit/kinematics_plugin_loader/kinematics_plugin_loader.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/robot_model_loader/robot_model_loader.hpp>
#include <moveit/robot_state/cartesian_interpolator.hpp>
#include <moveit/robot_state/robot_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

namespace
{

constexpr double kTimeout = 0.02;
constexpr double kTolerance = 1e-4;

std::string readFile( const std::string &path )
{
  std::ifstream file( path );
  std::stringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

struct Robot {
  std::string name;
  std::string urdf;
  std::string srdf;
  std::string group;
  /// Start and offset of a Cartesian line that stays away from singularities
  std::vector<double> line_start;
  Eigen::Vector3d line;
};

void PrintTo( const Robot &robot, std::ostream *os ) { *os << robot.name; }

Robot panda()
{
  const std::string description =
      ament_index_cpp::get_package_share_path( "moveit_resources_panda_description" ).string();
  const std::string config =
      ament_index_cpp::get_package_share_path( "moveit_resources_panda_moveit_config" ).string();
  return { "panda",
           readFile( description + "/urdf/panda.urdf" ),
           readFile( config + "/config/panda.srdf" ),
           "panda_arm",
           { 0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785 },
           { 0.0, 0.0, -0.2 } };
}

Robot athena()
{
  return { "athena",
           readFile( ament_index_cpp::get_package_share_path( "halley_ik" ).string() +
                     "/test/urdf/athena_arm_simplified.urdf" ),
           R"(<robot name="athena_arm"><group name="arm">
      <chain base_link="base_link" tip_link="arm_end_link"/></group></robot>)",
           "arm",
           { 0.0, 0.8, 0.4, 1.6, 0.4, 0.8, 0.0 },
           { 0.2, 0.0, 0.0 } };
}

/// The Athena arm with two fingers in a group of the arm group and a finger group, like a
/// MoveIt config's arm_with_gripper. MoveIt takes the last link, finger_b_link, as tip.
Robot athenaWithFingers()
{
  Robot robot = athena();
  robot.name = "athena_with_fingers";
  std::string fingers;
  for ( const std::string f : { "a", "b" } ) {
    fingers += "<joint name=\"finger_" + f +
               "\" type=\"revolute\"><parent link=\"arm_end_link\"/>"
               "<child link=\"finger_" +
               f + "_link\"/><origin xyz=\"0 " + ( f == "a" ? "0.03" : "-0.03" ) +
               " 0.1\"/><axis xyz=\"1 0 0\"/><limit effort=\"1\" lower=\"0\" upper=\"0.5\" "
               "velocity=\"1\"/></joint><link name=\"finger_" +
               f + "_link\"/>";
  }
  robot.urdf.insert( robot.urdf.rfind( "</robot>" ), fingers );
  robot.srdf = R"(<robot name="athena_arm"><group name="arm">
      <chain base_link="base_link" tip_link="arm_end_link"/></group>
    <group name="fingers"><joint name="finger_a"/><joint name="finger_b"/></group>
    <group name="arm_with_fingers"><group name="arm"/><group name="fingers"/></group></robot>)";
  robot.group = "arm_with_fingers";
  robot.line_start.insert( robot.line_start.end(), { 0.2, 0.2 } );
  return robot;
}

bool near( const Eigen::Isometry3d &a, const Eigen::Isometry3d &b )
{
  return ( a.translation() - b.translation() ).norm() < kTolerance &&
         Eigen::AngleAxisd( a.linear().transpose() * b.linear() ).angle() < kTolerance;
}

class MoveItIntegration : public ::testing::TestWithParam<Robot>
{
protected:
  void SetUp() override
  {
    loader_ = load( {} );
    model_ = loader_->getModel();
    ASSERT_TRUE( model_ );
    jmg_ = model_->getJointModelGroup( GetParam().group );
    ASSERT_NE( jmg_, nullptr );
    ASSERT_TRUE( jmg_->getSolverInstance() );
    tip_ = jmg_->getSolverInstance()->getTipFrame();
    state_ = std::make_shared<moveit::core::RobotState>( model_ );
    state_->setToDefaultValues();
  }

  std::unique_ptr<robot_model_loader::RobotModelLoader>
  load( const std::vector<rclcpp::Parameter> &extra )
  {
    static int nodes = 0;
    const std::string group = "robot_description_kinematics." + GetParam().group + ".";
    std::vector<rclcpp::Parameter> params = {
        { "robot_description", GetParam().urdf },
        { "robot_description_semantic", GetParam().srdf },
        { group + "kinematics_solver", "halley_ik_moveit/HalleyIkPlugin" },
        { group + "kinematics_solver_timeout", kTimeout },
        { group + "search.closest_to_seed_time", 0.002 },
        { group + "search.closest_to_seed_radius", 0.1 } };
    params.insert( params.end(), extra.begin(), extra.end() );
    node_ = std::make_shared<rclcpp::Node>(
        "moveit_integration_" + std::to_string( nodes++ ),
        rclcpp::NodeOptions().parameter_overrides( params ).automatically_declare_parameters_from_overrides(
            true ) );
    return std::make_unique<robot_model_loader::RobotModelLoader>( node_, "robot_description" );
  }

  /// Random reachable tip pose in the model frame, and a random seed state
  Eigen::Isometry3d randomTarget( moveit::core::RobotState &seed )
  {
    seed.setToDefaultValues();
    seed.setToRandomPositions( jmg_ );
    seed.updateLinkTransforms();
    const Eigen::Isometry3d target = seed.getGlobalLinkTransform( tip_ );
    seed.setToRandomPositions( jmg_ );
    return target;
  }

  /// Group variables of joints off the path from the root to the tip
  std::vector<int> offChainVariables() const
  {
    std::vector<int> off;
    for ( const auto *joint : jmg_->getActiveJointModels() ) {
      bool on_chain = false;
      for ( const auto *link = model_->getLinkModel( tip_ ); link;
            link = link->getParentLinkModel() ) {
        on_chain |= link->getParentJointModel() == joint;
      }
      if ( !on_chain ) {
        off.push_back( jmg_->getVariableGroupIndex( joint->getName() ) );
      }
    }
    return off;
  }

  /// IK request in the solver's base frame, as KinematicsBase expects it
  geometry_msgs::msg::Pose inBase( const kinematics::KinematicsBase &solver,
                                   const Eigen::Isometry3d &target )
  {
    return tf2::toMsg( state_->getFrameTransform( solver.getBaseFrame() ).inverse() * target );
  }

  rclcpp::Node::SharedPtr node_;
  std::unique_ptr<robot_model_loader::RobotModelLoader> loader_;
  moveit::core::RobotModelPtr model_;
  const moveit::core::JointModelGroup *jmg_ = nullptr;
  std::string tip_;
  moveit::core::RobotStatePtr state_;
};

TEST_P( MoveItIntegration, LoaderCreatesHalleyIkWithTheOverrides )
{
  const auto &solver = *jmg_->getSolverInstance();
  EXPECT_NE( std::string( typeid( solver ).name() ).find( "HalleyIkPlugin" ), std::string::npos )
      << typeid( solver ).name();
  EXPECT_DOUBLE_EQ( jmg_->getDefaultIKTimeout(), kTimeout );

  // A search parameter the plugin rejects shows it reads the group's overrides
  const auto rejected =
      load( { { "robot_description_kinematics." + GetParam().group + ".search.closest_to_seed_radius",
                -1.0 } } );
  EXPECT_FALSE( rejected->getModel()->getJointModelGroup( GetParam().group )->getSolverInstance() );
}

TEST_P( MoveItIntegration, SetFromIKReachesTheTarget )
{
  int solved = 0;
  for ( int i = 0; i < 50; ++i ) {
    const Eigen::Isometry3d target = randomTarget( *state_ );
    std::vector<double> seed, solution;
    state_->copyJointGroupPositions( jmg_, seed );
    if ( !state_->setFromIK( jmg_, target, tip_, kTimeout ) ) {
      continue;
    }
    ++solved;
    state_->copyJointGroupPositions( jmg_, solution );
    for ( const int v : offChainVariables() ) { EXPECT_EQ( solution[v], seed[v] ) << i; }
    state_->updateLinkTransforms();
    EXPECT_TRUE( near( state_->getGlobalLinkTransform( tip_ ), target ) ) << i;
    EXPECT_TRUE( state_->satisfiesBounds( jmg_ ) ) << i;
  }
  EXPECT_GE( solved, 49 );
}

TEST_P( MoveItIntegration, SetFromIKRetriesWhenTheValidityCallbackRejects )
{
  int calls = 0;
  const moveit::core::GroupStateValidityCallbackFn reject_five =
      [&calls]( moveit::core::RobotState *, const moveit::core::JointModelGroup *,
                const double * ) { return ++calls > 5; };
  const Eigen::Isometry3d target = randomTarget( *state_ );
  ASSERT_TRUE( state_->setFromIK( jmg_, target, tip_, 1.0, reject_five ) );
  // The closest to seed search goes on validating nearer solutions after the sixth
  EXPECT_GE( calls, 6 );
  state_->updateLinkTransforms();
  EXPECT_TRUE( near( state_->getGlobalLinkTransform( tip_ ), target ) );
}

TEST_P( MoveItIntegration, CartesianLineWithoutJumps )
{
  state_->setJointGroupPositions( jmg_, GetParam().line_start );
  state_->updateLinkTransforms();
  Eigen::Isometry3d goal = state_->getGlobalLinkTransform( tip_ );
  goal.translation() += GetParam().line;
  std::vector<moveit::core::RobotStatePtr> path;
  const double fraction = moveit::core::CartesianInterpolator::computeCartesianPath(
      state_.get(), jmg_, path, model_->getLinkModel( tip_ ), goal, true,
      moveit::core::MaxEEFStep( 0.005 ), moveit::core::CartesianPrecision{},
      moveit::core::GroupStateValidityCallbackFn(), kinematics::KinematicsQueryOptions() );
  EXPECT_DOUBLE_EQ( fraction, 1.0 );
  ASSERT_GE( path.size(), 2u );
  for ( size_t i = 1; i < path.size(); ++i ) {
    std::vector<double> a, b;
    path[i - 1]->copyJointGroupPositions( jmg_, a );
    path[i]->copyJointGroupPositions( jmg_, b );
    for ( size_t j = 0; j < a.size(); ++j ) {
      EXPECT_LT( std::abs( b[j] - a[j] ), 0.1 ) << "waypoint " << i << " joint " << j << " of "
                                                << path.size() << " from " << a[j] << " to " << b[j];
    }
  }
}

TEST_P( MoveItIntegration, IKConstraintSamplerMeetsAPoseConstraint )
{
  const auto scene = std::make_shared<planning_scene::PlanningScene>( model_ );
  constraint_samplers::IKConstraintSampler sampler( scene, GetParam().group );
  moveit::core::RobotState seed( model_ );
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id = model_->getModelFrame();
  pose.pose = tf2::toMsg( randomTarget( seed ) );
  seed.updateLinkTransforms();
  const auto constraints = kinematic_constraints::constructGoalConstraints( tip_, pose );
  ASSERT_TRUE( sampler.configure( constraints ) );
  ASSERT_TRUE( sampler.sample( seed, seed, 10 ) );

  kinematic_constraints::KinematicConstraintSet check( model_ );
  ASSERT_TRUE( check.add( constraints, scene->getTransforms() ) );
  seed.updateLinkTransforms();
  EXPECT_TRUE( check.decide( seed ).satisfied );
}

TEST_P( MoveItIntegration, TwoCachedInstancesInterleavedAndConcurrent )
{
  const auto alloc = loader_->getKinematicsPluginLoader()->getLoaderFunction( loader_->getSRDF() );
  const kinematics::KinematicsBasePtr a = alloc( jmg_ );
  const kinematics::KinematicsBasePtr b = alloc( jmg_ );
  ASSERT_TRUE( a && b );
  ASSERT_NE( a, b );

  std::vector<geometry_msgs::msg::Pose> poses;
  std::vector<Eigen::Isometry3d> targets;
  std::vector<std::vector<double>> seeds;
  for ( int i = 0; i < 200; ++i ) {
    moveit::core::RobotState seed( model_ );
    targets.push_back( randomTarget( seed ) );
    poses.push_back( inBase( *a, targets.back() ) );
    seeds.emplace_back();
    seed.copyJointGroupPositions( jmg_, seeds.back() );
  }

  std::atomic<int> solved{ 0 };
  std::atomic<int> wrong{ 0 };
  // Every thread alternates the instances, so each switch hits the other model's workspace
  auto run = [&]( size_t first, size_t step ) {
    moveit::core::RobotState state( model_ );
    state.setToDefaultValues();
    for ( size_t i = first; i < poses.size(); i += step ) {
      const auto &solver = i % 2 ? a : b;
      std::vector<double> solution;
      moveit_msgs::msg::MoveItErrorCodes code;
      if ( !solver->searchPositionIK( poses[i], seeds[i], kTimeout, solution, code ) ) {
        continue;
      }
      ++solved;
      state.setJointGroupPositions( jmg_, solution );
      state.updateLinkTransforms();
      wrong += !near( state.getGlobalLinkTransform( tip_ ), targets[i] );
    }
  };

  run( 0, 1 );
  EXPECT_GE( solved.load(), 196 );
  EXPECT_EQ( wrong.load(), 0 );

  solved = 0;
  std::vector<std::thread> threads;
  for ( size_t t = 0; t < 4; ++t ) { threads.emplace_back( run, t, 4 ); }
  for ( auto &t : threads ) { t.join(); }
  EXPECT_GE( solved.load(), 196 );
  EXPECT_EQ( wrong.load(), 0 );
}

INSTANTIATE_TEST_SUITE_P( Robots, MoveItIntegration,
                          ::testing::Values( panda(), athena(), athenaWithFingers() ),
                          []( const ::testing::TestParamInfo<Robot> &info ) {
                            return info.param.name;
                          } );

} // namespace

int main( int argc, char **argv )
{
  rclcpp::init( argc, argv );
  testing::InitGoogleTest( &argc, argv );
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
