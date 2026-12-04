/**
 * @file test_moveit_plugin.cpp
 * @brief Correctness tests for the halley_ik_moveit kinematics plugin
 *
 * Every test runs on Panda. Plugin FK is checked against MoveIt's RobotState,
 * IK solutions against plugin FK, in ConcurrentSearchIK against RobotState.
 */

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <sstream>
#include <thread>
#include <tuple>

#include <ament_index_cpp/get_package_share_path.hpp>
#include <moveit/kinematics_base/kinematics_base.hpp>
#include <moveit/robot_model/robot_model.hpp>
#include <moveit/robot_state/robot_state.hpp>
#include <pluginlib/class_loader.hpp>
#include <random_numbers/random_numbers.h>
#include <rclcpp/rclcpp.hpp>
#include <srdfdom/model.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <urdf_parser/urdf_parser.h>

namespace
{

constexpr char kPlugin[] = "halley_ik_moveit/HalleyIkPlugin";
constexpr double POSITION_TOLERANCE = 1e-4;    // m
constexpr double ORIENTATION_TOLERANCE = 1e-4; // rad
constexpr int kAthenaContinuous[] = { 0, 2, 4, 6 };

moveit::core::RobotModelPtr loadRobotModel( const std::string &urdf_path,
                                            const std::string &srdf_path )
{
  urdf::ModelInterfaceSharedPtr urdf_model = urdf::parseURDFFile( urdf_path );
  if ( !urdf_model ) {
    std::cerr << "Failed to parse URDF: " << urdf_path << std::endl;
    return nullptr;
  }

  auto srdf_model = std::make_shared<srdf::Model>();
  if ( !srdf_model->initFile( *urdf_model, srdf_path ) ) {
    std::cerr << "Failed to parse SRDF: " << srdf_path << std::endl;
    return nullptr;
  }

  return std::make_shared<moveit::core::RobotModel>( urdf_model, srdf_model );
}

double positionError( const geometry_msgs::msg::Pose &p1, const geometry_msgs::msg::Pose &p2 )
{
  double dx = p1.position.x - p2.position.x;
  double dy = p1.position.y - p2.position.y;
  double dz = p1.position.z - p2.position.z;
  return std::sqrt( dx * dx + dy * dy + dz * dz );
}

double orientationError( const geometry_msgs::msg::Pose &p1, const geometry_msgs::msg::Pose &p2 )
{
  Eigen::Quaterniond q1( p1.orientation.w, p1.orientation.x, p1.orientation.y, p1.orientation.z );
  Eigen::Quaterniond q2( p2.orientation.w, p2.orientation.x, p2.orientation.y, p2.orientation.z );
  return q1.angularDistance( q2 );
}

class MoveItPluginTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    node_ = makeNode( {} );

    try {
      std::string panda_description_path =
          ament_index_cpp::get_package_share_path( "moveit_resources_panda_description" ).string();
      std::string panda_moveit_config_path =
          ament_index_cpp::get_package_share_path( "moveit_resources_panda_moveit_config" ).string();
      urdf_path_ = panda_description_path + "/urdf/panda.urdf";
      srdf_path_ = panda_moveit_config_path + "/config/panda.srdf";
    } catch ( const std::exception &e ) {
      GTEST_SKIP() << "moveit_resources packages not found: " << e.what();
      return;
    }

    if ( !std::filesystem::exists( urdf_path_ ) || !std::filesystem::exists( srdf_path_ ) ) {
      GTEST_SKIP() << "Panda URDF/SRDF files not found. Skipping test.";
      return;
    }

    robot_model_ = loadRobotModel( urdf_path_, srdf_path_ );
    ASSERT_NE( robot_model_, nullptr ) << "Failed to load Panda robot model";

    group_name_ = "panda_arm";
    joint_model_group_ = robot_model_->getJointModelGroup( group_name_ );
    ASSERT_NE( joint_model_group_, nullptr ) << "Failed to get joint model group";

    tip_frame_ = joint_model_group_->getLinkModelNames().back();
    base_frame_ = robot_model_->getRootLinkName();

    robot_state_ = std::make_shared<moveit::core::RobotState>( robot_model_ );
    robot_state_->setToDefaultValues();

    rng_ = std::make_unique<random_numbers::RandomNumberGenerator>( 42 );
  }

  /// Switches the fixture to the kinematic-only Athena arm with one chain group "arm"
  void useAthena()
  {
    const auto urdf =
        urdf::parseURDFFile( ament_index_cpp::get_package_share_path( "halley_ik" ).string() +
                             "/test/urdf/athena_arm_simplified.urdf" );
    ASSERT_TRUE( urdf );
    auto srdf = std::make_shared<srdf::Model>();
    ASSERT_TRUE( srdf->initString( *urdf, R"(<robot name="athena_arm"><group name="arm">
      <chain base_link="base_link" tip_link="arm_end_link"/></group></robot>)" ) );
    robot_model_ = std::make_shared<moveit::core::RobotModel>( urdf, srdf );
    group_name_ = "arm";
    joint_model_group_ = robot_model_->getJointModelGroup( group_name_ );
    tip_frame_ = "arm_end_link";
    base_frame_ = "base_link";
    robot_state_ = std::make_shared<moveit::core::RobotState>( robot_model_ );
    robot_state_->setToDefaultValues();
  }

  static rclcpp::Node::SharedPtr makeNode( const std::vector<rclcpp::Parameter> &params,
                                           bool auto_declare = true )
  {
    static int counter = 0;
    return std::make_shared<rclcpp::Node>(
        "test_moveit_plugin_" + std::to_string( counter++ ),
        rclcpp::NodeOptions().parameter_overrides( params ).automatically_declare_parameters_from_overrides(
            auto_declare ) );
  }

  static std::string readFile( const std::string &path )
  {
    std::ifstream file( path );
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
  }

  void TearDown() override
  {
    kinematics_solver_.reset();
    robot_state_.reset();
    robot_model_.reset();
    node_.reset();
  }

  /// Initializes with `tips`, or with the fixture's tip frame if empty
  bool loadPlugin( const std::string &plugin_name, std::vector<std::string> tips = {} )
  {
    if ( tips.empty() ) {
      tips = { tip_frame_ };
    }
    try {
      kinematics_loader_ = std::make_unique<pluginlib::ClassLoader<kinematics::KinematicsBase>>(
          "moveit_core", "kinematics::KinematicsBase" );

      kinematics_solver_ = kinematics_loader_->createUniqueInstance( plugin_name );
      if ( !kinematics_solver_ ) {
        std::cerr << "Failed to create instance of " << plugin_name << std::endl;
        return false;
      }

      bool success = kinematics_solver_->initialize( node_, *robot_model_, group_name_, base_frame_,
                                                     tips, 0.005 );

      if ( !success ) {
        std::cerr << "Failed to initialize " << plugin_name << std::endl;
        return false;
      }

      return true;
    } catch ( const pluginlib::PluginlibException &e ) {
      std::cerr << "Plugin loading error: " << e.what() << std::endl;
      return false;
    }
  }

  void generateRandomPose( std::vector<double> &config, geometry_msgs::msg::Pose &pose )
  {
    robot_state_->setToRandomPositions( joint_model_group_, *rng_ );
    robot_state_->copyJointGroupPositions( joint_model_group_, config );

    robot_state_->updateLinkTransforms();
    const Eigen::Isometry3d &transform = robot_state_->getGlobalLinkTransform( tip_frame_ );
    pose = tf2::toMsg( transform );
  }

  /// Checks the solution with the plugin's own FK
  bool verifyIKSolution( const std::vector<double> &solution,
                         const geometry_msgs::msg::Pose &target_pose, double &pos_error,
                         double &ori_error )
  {
    std::vector<geometry_msgs::msg::Pose> fk_poses;
    bool fk_success = kinematics_solver_->getPositionFK( { tip_frame_ }, solution, fk_poses );
    if ( !fk_success || fk_poses.empty() ) {
      return false;
    }

    pos_error = positionError( target_pose, fk_poses[0] );
    ori_error = orientationError( target_pose, fk_poses[0] );

    return pos_error < POSITION_TOLERANCE && ori_error < ORIENTATION_TOLERANCE;
  }

  rclcpp::Node::SharedPtr node_;
  moveit::core::RobotModelPtr robot_model_;
  const moveit::core::JointModelGroup *joint_model_group_ = nullptr;
  moveit::core::RobotStatePtr robot_state_;
  std::string group_name_;
  std::string tip_frame_;
  std::string base_frame_;
  std::string urdf_path_;
  std::string srdf_path_;

  std::unique_ptr<pluginlib::ClassLoader<kinematics::KinematicsBase>> kinematics_loader_;
  pluginlib::UniquePtr<kinematics::KinematicsBase> kinematics_solver_;

  std::unique_ptr<random_numbers::RandomNumberGenerator> rng_;
};

TEST_F( MoveItPluginTest, Load )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );

  EXPECT_EQ( kinematics_solver_->getGroupName(), group_name_ );
  EXPECT_EQ( kinematics_solver_->getTipFrame(), tip_frame_ );
  EXPECT_EQ( kinematics_solver_->getBaseFrame(), base_frame_ );
}

TEST_F( MoveItPluginTest, ForwardKinematicsCorrectness )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );

  const int num_tests = 100;
  int num_matches = 0;

  for ( int i = 0; i < num_tests; ++i ) {
    std::vector<double> config;
    geometry_msgs::msg::Pose expected_pose;
    generateRandomPose( config, expected_pose );

    std::vector<geometry_msgs::msg::Pose> fk_poses;
    bool success = kinematics_solver_->getPositionFK( { tip_frame_ }, config, fk_poses );
    ASSERT_TRUE( success ) << "FK failed for test " << i;
    ASSERT_EQ( fk_poses.size(), 1u );

    double pos_error = positionError( expected_pose, fk_poses[0] );
    double ori_error = orientationError( expected_pose, fk_poses[0] );

    if ( pos_error < POSITION_TOLERANCE && ori_error < ORIENTATION_TOLERANCE ) {
      num_matches++;
    } else {
      std::cout << "FK mismatch at test " << i << ": pos_error=" << pos_error
                << ", ori_error=" << ori_error << std::endl;
    }
  }

  double match_rate = 100.0 * num_matches / num_tests;
  std::cout << "FK match rate: " << match_rate << "% (" << num_matches << "/" << num_tests << ")"
            << std::endl;
  EXPECT_GE( match_rate, 99.0 ) << "FK match rate too low";
}

TEST_F( MoveItPluginTest, InverseKinematicsCorrectness )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );

  const int num_tests = 100;
  int num_success = 0;
  int num_verified = 0;

  double total_pos_error = 0.0;
  double total_ori_error = 0.0;
  double max_pos_error = 0.0;
  double max_ori_error = 0.0;

  for ( int i = 0; i < num_tests; ++i ) {
    std::vector<double> target_config;
    geometry_msgs::msg::Pose target_pose;
    generateRandomPose( target_config, target_pose );

    std::vector<double> seed_config;
    geometry_msgs::msg::Pose dummy_pose;
    generateRandomPose( seed_config, dummy_pose );

    std::vector<double> solution;
    moveit_msgs::msg::MoveItErrorCodes error_code;
    bool success =
        kinematics_solver_->getPositionIK( target_pose, seed_config, solution, error_code );

    if ( success && error_code.val == moveit_msgs::msg::MoveItErrorCodes::SUCCESS ) {
      num_success++;

      double pos_error, ori_error;
      bool verified = verifyIKSolution( solution, target_pose, pos_error, ori_error );

      if ( verified ) {
        num_verified++;
        total_pos_error += pos_error;
        total_ori_error += ori_error;
        max_pos_error = std::max( max_pos_error, pos_error );
        max_ori_error = std::max( max_ori_error, ori_error );
      } else {
        std::cout << "IK solution failed verification at test " << i << ": pos_error=" << pos_error
                  << ", ori_error=" << ori_error << std::endl;
      }
    }
  }

  double success_rate = 100.0 * num_success / num_tests;
  double verify_rate = num_success > 0 ? 100.0 * num_verified / num_success : 0.0;

  std::cout << "\n=== IK Correctness Results ===" << std::endl;
  std::cout << "Success rate: " << success_rate << "% (" << num_success << "/" << num_tests << ")"
            << std::endl;
  std::cout << "Verification rate: " << verify_rate << "% (" << num_verified << "/" << num_success
            << ")" << std::endl;

  if ( num_verified > 0 ) {
    std::cout << "Average position error: " << ( total_pos_error / num_verified ) * 1000.0 << " mm"
              << std::endl;
    std::cout << "Average orientation error: " << ( total_ori_error / num_verified ) * 180.0 / M_PI
              << " deg" << std::endl;
    std::cout << "Max position error: " << max_pos_error * 1000.0 << " mm" << std::endl;
    std::cout << "Max orientation error: " << max_ori_error * 180.0 / M_PI << " deg" << std::endl;
  }

  // A single local solve from a random seed often fails, searchPositionIK covers that
  EXPECT_GE( success_rate, 10.0 ) << "IK success rate too low";
  EXPECT_GE( verify_rate, 99.0 ) << "IK verification rate too low";
}

TEST_F( MoveItPluginTest, SearchIKCorrectness )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );

  const int num_tests = 50;
  const double timeout = 0.1;
  int num_success = 0;
  int num_verified = 0;

  for ( int i = 0; i < num_tests; ++i ) {
    std::vector<double> target_config;
    geometry_msgs::msg::Pose target_pose;
    generateRandomPose( target_config, target_pose );

    std::vector<double> seed_config;
    geometry_msgs::msg::Pose dummy_pose;
    generateRandomPose( seed_config, dummy_pose );

    std::vector<double> solution;
    moveit_msgs::msg::MoveItErrorCodes error_code;
    bool success = kinematics_solver_->searchPositionIK( target_pose, seed_config, timeout,
                                                         solution, error_code );

    if ( success && error_code.val == moveit_msgs::msg::MoveItErrorCodes::SUCCESS ) {
      num_success++;

      double pos_error, ori_error;
      bool verified = verifyIKSolution( solution, target_pose, pos_error, ori_error );
      if ( verified ) {
        num_verified++;
      }
    }
  }

  double success_rate = 100.0 * num_success / num_tests;
  double verify_rate = num_success > 0 ? 100.0 * num_verified / num_success : 0.0;

  std::cout << "\n=== Search IK Results ===" << std::endl;
  std::cout << "Success rate: " << success_rate << "% (" << num_success << "/" << num_tests << ")"
            << std::endl;
  std::cout << "Verification rate: " << verify_rate << "% (" << num_verified << "/" << num_success
            << ")" << std::endl;

  EXPECT_GE( success_rate, 70.0 ) << "Search IK success rate too low";
  EXPECT_GE( verify_rate, 95.0 ) << "Search IK verification rate too low";
}

TEST_F( MoveItPluginTest, ForwardKinematicsOfIntermediateLink )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  const std::string mid_link = joint_model_group_->getLinkModelNames()[3];

  std::vector<double> config;
  geometry_msgs::msg::Pose tip_pose;
  generateRandomPose( config, tip_pose );
  const Eigen::Isometry3d expected = robot_state_->getGlobalLinkTransform( base_frame_ ).inverse() *
                                     robot_state_->getGlobalLinkTransform( mid_link );

  std::vector<geometry_msgs::msg::Pose> fk_poses;
  ASSERT_TRUE( kinematics_solver_->getPositionFK( { mid_link, tip_frame_ }, config, fk_poses ) );
  ASSERT_EQ( fk_poses.size(), 2u );
  EXPECT_LT( positionError( tf2::toMsg( expected ), fk_poses[0] ), POSITION_TOLERANCE );
  EXPECT_LT( orientationError( tf2::toMsg( expected ), fk_poses[0] ), ORIENTATION_TOLERANCE );
  EXPECT_LT( positionError( tip_pose, fk_poses[1] ), POSITION_TOLERANCE );

  EXPECT_FALSE( kinematics_solver_->getPositionFK( { "no_such_link" }, config, fk_poses ) );
}

TEST_F( MoveItPluginTest, ConcurrentSearchIK )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );

  std::vector<std::vector<double>> seeds, targets;
  std::vector<geometry_msgs::msg::Pose> poses;
  for ( int i = 0; i < 200; ++i ) {
    std::vector<double> target, seed;
    geometry_msgs::msg::Pose pose, unused;
    generateRandomPose( target, pose );
    generateRandomPose( seed, unused );
    targets.push_back( target );
    seeds.push_back( seed );
    poses.push_back( pose );
  }

  std::atomic<int> solved{ 0 };
  std::atomic<int> wrong{ 0 };
  auto worker = [&]( int offset ) {
    moveit::core::RobotState state( robot_model_ );
    state.setToDefaultValues();
    for ( size_t i = offset; i < poses.size(); i += 4 ) {
      std::vector<double> solution;
      moveit_msgs::msg::MoveItErrorCodes error_code;
      if ( !kinematics_solver_->searchPositionIK( poses[i], seeds[i], 0.1, solution, error_code ) ) {
        continue;
      }
      solved++;
      state.setJointGroupPositions( joint_model_group_, solution );
      state.updateLinkTransforms();
      const auto reached = tf2::toMsg( state.getGlobalLinkTransform( tip_frame_ ) );
      if ( positionError( poses[i], reached ) > POSITION_TOLERANCE ||
           orientationError( poses[i], reached ) > ORIENTATION_TOLERANCE ) {
        wrong++;
      }
    }
  };
  std::vector<std::thread> threads;
  for ( int t = 0; t < 4; ++t ) { threads.emplace_back( worker, t ); }
  for ( auto &t : threads ) { t.join(); }

  EXPECT_GE( solved.load(), 140 );
  EXPECT_EQ( wrong.load(), 0 );
}

TEST_F( MoveItPluginTest, ApproximateSolutionHonoursLimits )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  std::vector<double> target, seed, solution;
  geometry_msgs::msg::Pose pose, unused;
  generateRandomPose( target, pose );
  generateRandomPose( seed, unused );
  kinematics::KinematicsQueryOptions approximate;
  approximate.return_approximate_solution = true;
  moveit_msgs::msg::MoveItErrorCodes error_code;

  const kinematics::KinematicsBase::IKCallbackFn reject =
      []( const geometry_msgs::msg::Pose &, const std::vector<double> &,
          moveit_msgs::msg::MoveItErrorCodes &code ) {
        code.val = moveit_msgs::msg::MoveItErrorCodes::NO_IK_SOLUTION;
      };
  EXPECT_FALSE( kinematics_solver_->searchPositionIK( pose, seed, 0.05, solution, reject,
                                                      error_code, approximate ) );

  geometry_msgs::msg::Pose far = pose;
  far.position.x += 10.0;
  solution.assign( seed.size(), 42.0 );
  EXPECT_FALSE( kinematics_solver_->getPositionIK( far, seed, solution, error_code, approximate ) );
  EXPECT_EQ( solution, std::vector<double>( seed.size(), 42.0 ) );
}

TEST_F( MoveItPluginTest, SolutionsRespectBoundsNarrowedInMoveIt )
{
  // Stands in for a joint_limits.yaml override of panda_joint4 [-3.07, -0.07]
  moveit::core::VariableBounds narrowed;
  narrowed.position_bounded_ = true;
  narrowed.min_position_ = -2.0;
  narrowed.max_position_ = -1.0;
  robot_model_->getJointModel( "panda_joint4" )->setVariableBounds( "panda_joint4", narrowed );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  const int joint = joint_model_group_->getVariableGroupIndex( "panda_joint4" );
  int solved = 0;
  for ( int i = 0; i < 30; ++i ) {
    std::vector<double> target, seed, solution;
    geometry_msgs::msg::Pose pose, unused;
    do {
      generateRandomPose( target, pose );
    } while ( target[joint] < -2.0 || target[joint] > -1.0 );
    generateRandomPose( seed, unused );
    moveit_msgs::msg::MoveItErrorCodes error_code;
    if ( !kinematics_solver_->searchPositionIK( pose, seed, 0.05, solution, error_code ) ) {
      continue;
    }
    ++solved;
    EXPECT_GE( solution[joint], -2.0 - 1e-9 ) << "sample " << i;
    EXPECT_LE( solution[joint], -1.0 + 1e-9 ) << "sample " << i;
  }
  EXPECT_GE( solved, 20 );
}

TEST_F( MoveItPluginTest, RejectsInputsOfTheWrongSize )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  std::vector<double> target, solution;
  geometry_msgs::msg::Pose pose;
  generateRandomPose( target, pose );
  const std::vector<double> short_seed( target.size() - 1, 0.0 );
  moveit_msgs::msg::MoveItErrorCodes error_code;
  EXPECT_FALSE( kinematics_solver_->getPositionIK( pose, short_seed, solution, error_code ) );
  EXPECT_FALSE( kinematics_solver_->searchPositionIK( pose, short_seed, 0.01, solution, error_code ) );
  EXPECT_FALSE(
      kinematics_solver_->searchPositionIK( pose, target, 0.01, { 0.1 }, solution, error_code ) );
  std::vector<geometry_msgs::msg::Pose> poses;
  EXPECT_FALSE( kinematics_solver_->getPositionFK( { tip_frame_ }, short_seed, poses ) );
}

TEST_F( MoveItPluginTest, RejectsInvalidInputs )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  std::vector<double> target;
  geometry_msgs::msg::Pose pose;
  generateRandomPose( target, pose );
  std::vector<double> nan_seed = target;
  nan_seed[2] = std::nan( "" );
  geometry_msgs::msg::Pose nan_pose = pose;
  nan_pose.position.y = std::nan( "" );
  using Codes = moveit_msgs::msg::MoveItErrorCodes;
  const std::vector<std::tuple<geometry_msgs::msg::Pose, std::vector<double>, int>> requests = {
      { pose, nan_seed, Codes::INVALID_ROBOT_STATE },
      { nan_pose, target, Codes::INVALID_GOAL_CONSTRAINTS } };
  for ( const bool approximate : { false, true } ) {
    kinematics::KinematicsQueryOptions options;
    options.return_approximate_solution = approximate;
    for ( size_t i = 0; i < requests.size(); ++i ) {
      const auto &[p, seed, code] = requests[i];
      std::vector<double> solution( target.size(), 42.0 );
      moveit_msgs::msg::MoveItErrorCodes error_code;
      EXPECT_FALSE( kinematics_solver_->getPositionIK( p, seed, solution, error_code, options ) );
      EXPECT_EQ( error_code.val, code ) << i << " " << approximate;
      EXPECT_FALSE(
          kinematics_solver_->searchPositionIK( p, seed, 0.01, solution, error_code, options ) );
      EXPECT_EQ( error_code.val, code ) << i << " " << approximate;
      EXPECT_EQ( solution, std::vector<double>( target.size(), 42.0 ) ) << i << " " << approximate;
    }
  }
  for ( const double limit : { std::nan( "" ), -0.1 } ) {
    std::vector<double> limits( target.size(), 0.5 );
    limits[1] = limit;
    moveit_msgs::msg::MoveItErrorCodes error_code;
    std::vector<double> solution;
    EXPECT_FALSE(
        kinematics_solver_->searchPositionIK( pose, target, 0.01, limits, solution, error_code ) );
    EXPECT_EQ( error_code.val, Codes::INVALID_ROBOT_STATE ) << limit;
  }
}

TEST_F( MoveItPluginTest, NonFiniteTimeoutFailsAtOnce )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  std::vector<double> target, seed;
  geometry_msgs::msg::Pose pose, unused;
  generateRandomPose( target, pose );
  generateRandomPose( seed, unused );
  pose.position.x += 10.0;
  for ( const double timeout : { std::nan( "" ), std::numeric_limits<double>::infinity() } ) {
    moveit_msgs::msg::MoveItErrorCodes error_code;
    auto search = std::async( std::launch::async, [&]() {
      std::vector<double> solution;
      return kinematics_solver_->searchPositionIK( pose, seed, timeout, solution, error_code );
    } );
    if ( search.wait_for( std::chrono::seconds( 1 ) ) != std::future_status::ready ) {
      // The future's destructor would wait for the endless search
      ADD_FAILURE() << "searchPositionIK did not return for timeout " << timeout;
      std::_Exit( 1 );
    }
    EXPECT_FALSE( search.get() ) << timeout;
    EXPECT_EQ( error_code.val, moveit_msgs::msg::MoveItErrorCodes::FAILURE ) << timeout;
  }
}

TEST_F( MoveItPluginTest, RejectedCandidatesLeaveTheSolutionUntouched )
{
  const auto reject_all = []( const geometry_msgs::msg::Pose &, const std::vector<double> &,
                              moveit_msgs::msg::MoveItErrorCodes &code ) {
    code.val = moveit_msgs::msg::MoveItErrorCodes::NO_IK_SOLUTION;
  };
  kinematics::KinematicsQueryOptions approximate;
  approximate.return_approximate_solution = true;
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  std::vector<double> target, seed;
  geometry_msgs::msg::Pose pose, unused;
  generateRandomPose( target, pose );
  generateRandomPose( seed, unused );
  std::vector<double> solution( target.size(), 42.0 );
  moveit_msgs::msg::MoveItErrorCodes error_code;
  EXPECT_FALSE( kinematics_solver_->searchPositionIK( pose, seed, 0.01, solution, reject_all,
                                                      error_code, approximate ) );
  EXPECT_EQ( solution, std::vector<double>( target.size(), 42.0 ) );
}

TEST_F( MoveItPluginTest, SearchRestartsUntilTheTimeoutUnlessCapped )
{
  std::vector<double> target, seed, solution;
  geometry_msgs::msg::Pose pose, unused;
  generateRandomPose( target, pose );
  generateRandomPose( seed, unused );
  int calls = 0;
  // Stands in for a collision check that rejects the first 30 solutions
  const auto reject_first = [&calls]( const geometry_msgs::msg::Pose &, const std::vector<double> &,
                                      moveit_msgs::msg::MoveItErrorCodes &code ) {
    code.val = ++calls > 30 ? moveit_msgs::msg::MoveItErrorCodes::SUCCESS
                            : moveit_msgs::msg::MoveItErrorCodes::NO_IK_SOLUTION;
  };
  moveit_msgs::msg::MoveItErrorCodes error_code;

  ASSERT_TRUE( loadPlugin( kPlugin ) );
  EXPECT_TRUE(
      kinematics_solver_->searchPositionIK( pose, seed, 1.0, solution, reject_first, error_code ) );

  node_ = makeNode( { rclcpp::Parameter(
      "robot_description_kinematics." + group_name_ + ".search.max_restarts", 10 ) } );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  calls = 0;
  EXPECT_FALSE(
      kinematics_solver_->searchPositionIK( pose, seed, 1.0, solution, reject_first, error_code ) );
  EXPECT_LE( calls, 11 );
}

TEST_F( MoveItPluginTest, OverridesApplyWithoutAutomaticDeclaration )
{
  const std::string radius =
      "robot_description_kinematics." + group_name_ + ".search.closest_to_seed_radius";
  node_ = makeNode( { rclcpp::Parameter( radius, -1.0 ) }, false );
  EXPECT_FALSE( loadPlugin( kPlugin ) );

  // A second solver on the same node finds the parameters already declared
  node_ = makeNode( { rclcpp::Parameter( radius, 0.25 ) }, false );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  EXPECT_EQ( node_->get_parameter( radius ).as_double(), 0.25 );
}

TEST_F( MoveItPluginTest, IntegerOverridesOfDoublesAreRead )
{
  const std::string time =
      "robot_description_kinematics." + group_name_ + ".search.closest_to_seed_time";
  for ( const bool auto_declare : { true, false } ) {
    node_ = makeNode( { rclcpp::Parameter( time, 0 ) }, auto_declare );
    EXPECT_TRUE( loadPlugin( kPlugin ) ) << auto_declare;
    // Only a value that reached the plugin can fail its range check
    node_ = makeNode( { rclcpp::Parameter( time, -1 ) }, auto_declare );
    EXPECT_FALSE( loadPlugin( kPlugin ) ) << auto_declare;
  }
}

TEST_F( MoveItPluginTest, ParametersOfTheWrongTypeFailInitialize )
{
  const std::string prefix = "robot_description_kinematics." + group_name_ + ".";
  for ( const bool auto_declare : { true, false } ) {
    node_ =
        makeNode( { rclcpp::Parameter( prefix + "quik.weighted_pseudoinverse", 3 ) }, auto_declare );
    EXPECT_FALSE( loadPlugin( kPlugin ) ) << auto_declare;
    node_ = makeNode( { rclcpp::Parameter( prefix + "search.max_restarts", 1.5 ) }, auto_declare );
    EXPECT_FALSE( loadPlugin( kPlugin ) ) << auto_declare;
  }
}

TEST_F( MoveItPluginTest, MaxConsecutiveGradFailsDefaultsToTwo )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  EXPECT_EQ( node_
                 ->get_parameter( "robot_description_kinematics." + group_name_ +
                                  ".quik.max_consecutive_grad_fails" )
                 .as_int(),
             2 );
}

TEST_F( MoveItPluginTest, ClosestToSeedSearchesReturnNearerSolutions )
{
  std::vector<std::vector<double>> seeds;
  std::vector<geometry_msgs::msg::Pose> poses;
  for ( int i = 0; i < 120; ++i ) {
    std::vector<double> target, seed;
    geometry_msgs::msg::Pose pose, unused;
    generateRandomPose( target, pose );
    generateRandomPose( seed, unused );
    seeds.push_back( seed );
    poses.push_back( pose );
  }
  auto mean_seed_distance = [&]( double timeout ) {
    double sum = 0.0;
    int solved = 0;
    for ( size_t i = 0; i < poses.size(); ++i ) {
      std::vector<double> solution;
      moveit_msgs::msg::MoveItErrorCodes error_code;
      double pos_error, ori_error;
      if ( !kinematics_solver_->searchPositionIK( poses[i], seeds[i], timeout, solution, error_code ) ||
           !verifyIKSolution( solution, poses[i], pos_error, ori_error ) ) {
        continue;
      }
      ++solved;
      for ( size_t j = 0; j < solution.size(); ++j ) {
        sum += std::abs( solution[j] - seeds[i][j] );
      }
    }
    EXPECT_GE( solved, 80 );
    return sum / std::max( solved, 1 );
  };

  ASSERT_TRUE( loadPlugin( kPlugin ) );
  const double first = mean_seed_distance( 0.1 );
  node_ = makeNode( { rclcpp::Parameter(
      "robot_description_kinematics." + group_name_ + ".search.closest_to_seed_time", 0.01 ) } );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  const double closest = mean_seed_distance( 0.1 );
  EXPECT_LT( closest, 0.9 * first ) << "first " << first << " closest " << closest;

  node_ = makeNode( { rclcpp::Parameter(
      "robot_description_kinematics." + group_name_ + ".search.closest_to_seed_patience", 20 ) } );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  const auto start = std::chrono::steady_clock::now();
  const double patient = mean_seed_distance( 1.0 );
  const double duration =
      std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();
  EXPECT_LT( patient, 0.95 * first ) << "first " << first << " patience " << patient;
  // 120 calls with a 1 s timeout each, the patience ends every call long before it
  EXPECT_LT( duration, 1.2 );
}

TEST_F( MoveItPluginTest, ClosestToSeedSearchEndsAtASolutionNextToTheSeed )
{
  constexpr double budget = 0.05;
  node_ = makeNode( { rclcpp::Parameter(
      "robot_description_kinematics." + group_name_ + ".search.closest_to_seed_time", budget ) } );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  for ( int i = 0; i < 10; ++i ) {
    std::vector<double> seed, solution;
    geometry_msgs::msg::Pose pose;
    generateRandomPose( seed, pose );
    for ( double &q : seed ) { q += 0.01; }
    moveit_msgs::msg::MoveItErrorCodes error_code;
    const auto start = std::chrono::steady_clock::now();
    ASSERT_TRUE( kinematics_solver_->searchPositionIK( pose, seed, 0.1, solution, error_code ) );
    const double duration =
        std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();
    EXPECT_LT( duration, 0.5 * budget );
  }
}

TEST_F( MoveItPluginTest, ContinuousJointsReturnTheTurnNearestASeedTurnsAway )
{
  useAthena();
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  int solved = 0;
  for ( int i = 0; i < 100; ++i ) {
    std::vector<double> target, seed, solution;
    geometry_msgs::msg::Pose pose, unused;
    generateRandomPose( target, pose );
    generateRandomPose( seed, unused );
    for ( const int j : kAthenaContinuous ) { seed[j] += i % 2 ? 4.0 * M_PI : -4.0 * M_PI; }
    moveit_msgs::msg::MoveItErrorCodes error_code;
    double pos_error, ori_error;
    for ( const bool search : { true, false } ) {
      if ( search ? !kinematics_solver_->searchPositionIK( pose, seed, 0.05, solution, error_code )
                  : !kinematics_solver_->getPositionIK( pose, seed, solution, error_code ) ) {
        continue;
      }
      solved += search;
      EXPECT_TRUE( verifyIKSolution( solution, pose, pos_error, ori_error ) ) << i;
      for ( const int j : kAthenaContinuous ) {
        EXPECT_LE( std::abs( solution[j] - seed[j] ), M_PI + 1e-9 ) << i << " joint " << j;
      }
    }
  }
  EXPECT_GE( solved, 95 );
}

TEST_F( MoveItPluginTest, ConsistencyLimitAcrossPi )
{
  useAthena();
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  std::vector<double> target, solution;
  geometry_msgs::msg::Pose pose;
  robot_state_->setToDefaultValues();
  robot_state_->setVariablePosition( "arm_joint_1", -3.1 );
  robot_state_->setVariablePosition( "arm_joint_4", 1.0 );
  robot_state_->updateLinkTransforms();
  pose = tf2::toMsg( robot_state_->getGlobalLinkTransform( tip_frame_ ) );
  robot_state_->copyJointGroupPositions( joint_model_group_, target );
  std::vector<double> seed = target;
  seed[0] = 3.1;
  moveit_msgs::msg::MoveItErrorCodes error_code;
  const std::vector<double> limits( seed.size(), 0.2 );
  ASSERT_TRUE(
      kinematics_solver_->searchPositionIK( pose, seed, 0.05, limits, solution, error_code ) );
  for ( size_t j = 0; j < seed.size(); ++j ) {
    EXPECT_LE( std::abs( solution[j] - seed[j] ), 0.2 ) << j;
  }
}

TEST_F( MoveItPluginTest, ConsistencyLimitsHoldTheSolveInsideTheWindow )
{
  // Without restarts only the solve from the seed counts
  node_ = makeNode( { rclcpp::Parameter(
      "robot_description_kinematics." + group_name_ + ".search.max_restarts", 0 ) } );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  // The target moves only joints 2, 4 and 6, the least norm step of a free solve moves all
  const std::vector<double> limits = { 0.02, 0.5, 0.02, 0.5, 0.02, 0.5, 0.02 };
  int solved = 0;
  for ( int i = 0; i < 200; ++i ) {
    std::vector<double> seed;
    geometry_msgs::msg::Pose unused;
    generateRandomPose( seed, unused );
    std::vector<double> target = seed;
    for ( const int j : { 1, 3, 5 } ) { target[j] += rng_->uniformReal( -0.4, 0.4 ); }
    robot_state_->setJointGroupPositions( joint_model_group_, target );
    robot_state_->enforceBounds( joint_model_group_ );
    robot_state_->updateLinkTransforms();
    const auto pose = tf2::toMsg( robot_state_->getGlobalLinkTransform( tip_frame_ ) );
    std::vector<double> solution;
    moveit_msgs::msg::MoveItErrorCodes error_code;
    if ( !kinematics_solver_->searchPositionIK( pose, seed, 0.005, limits, solution, error_code ) ) {
      continue;
    }
    ++solved;
    for ( size_t j = 0; j < seed.size(); ++j ) {
      EXPECT_LE( std::abs( solution[j] - seed[j] ), limits[j] ) << i << " joint " << j;
    }
  }
  // Without restarts the seeded draws make this deterministic, 92 solve, 65 with a free solve
  EXPECT_GE( solved, 80 );
}

TEST_F( MoveItPluginTest, ZeroConsistencyLimitLocksTheJoint )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  constexpr int locked = 2;
  std::vector<double> limits( 7, 2.0 * M_PI );
  limits[locked] = 0.0;
  int solved = 0;
  for ( int i = 0; i < 100; ++i ) {
    std::vector<double> target, seed, solution;
    geometry_msgs::msg::Pose pose, unused;
    generateRandomPose( target, pose );
    generateRandomPose( seed, unused );
    seed[locked] = target[locked];
    moveit_msgs::msg::MoveItErrorCodes error_code;
    if ( !kinematics_solver_->searchPositionIK( pose, seed, 0.05, limits, solution, error_code ) ) {
      continue;
    }
    ++solved;
    EXPECT_EQ( solution[locked], seed[locked] ) << i;
  }
  EXPECT_GE( solved, 80 );
}

TEST_F( MoveItPluginTest, SeedOutsideTheLimitsWithAnEmptyWindowFails )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  std::vector<double> target, solution;
  geometry_msgs::msg::Pose pose;
  generateRandomPose( target, pose );
  std::vector<double> seed = target;
  // panda_joint4 ends at -0.0698
  seed[3] = 0.5;
  moveit_msgs::msg::MoveItErrorCodes error_code;
  const auto start = std::chrono::steady_clock::now();
  EXPECT_FALSE( kinematics_solver_->searchPositionIK( pose, seed, 0.1, std::vector<double>( 7, 0.1 ),
                                                      solution, error_code ) );
  EXPECT_LT( std::chrono::steady_clock::now() - start, std::chrono::milliseconds( 10 ) );
  EXPECT_EQ( error_code.val, moveit_msgs::msg::MoveItErrorCodes::NO_IK_SOLUTION );
}

TEST_F( MoveItPluginTest, OffChainJointsKeepTheirSeedValue )
{
  // panda_arm_hand adds the finger joints, panda_finger_joint2 mimics panda_finger_joint1
  group_name_ = "panda_arm_hand";
  joint_model_group_ = robot_model_->getJointModelGroup( group_name_ );
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  const auto &names = kinematics_solver_->getJointNames();
  ASSERT_EQ( names.size(), joint_model_group_->getVariableCount() );
  const int finger = joint_model_group_->getVariableGroupIndex( "panda_finger_joint1" );
  int solved = 0;
  for ( int i = 0; i < 20; ++i ) {
    std::vector<double> target, seed, solution;
    geometry_msgs::msg::Pose pose, unused;
    generateRandomPose( target, pose );
    generateRandomPose( seed, unused );
    moveit_msgs::msg::MoveItErrorCodes error_code;
    if ( !kinematics_solver_->searchPositionIK( pose, seed, 0.05, solution, error_code ) ) {
      continue;
    }
    ++solved;
    double pos_error, ori_error;
    EXPECT_TRUE( verifyIKSolution( solution, pose, pos_error, ori_error ) ) << i;
    EXPECT_EQ( solution[finger], seed[finger] ) << i;
    robot_state_->setJointGroupPositions( joint_model_group_, solution );
    robot_state_->updateLinkTransforms();
    const auto reached = tf2::toMsg( robot_state_->getGlobalLinkTransform( tip_frame_ ) );
    EXPECT_LT( positionError( pose, reached ), POSITION_TOLERANCE ) << i;
  }
  EXPECT_GE( solved, 19 );
}

TEST_F( MoveItPluginTest, UnsupportedTipsFailInitialize )
{
  EXPECT_FALSE( loadPlugin( kPlugin, { tip_frame_, "panda_link7" } ) );
  // The finger joint between base and tip is not in panda_arm
  EXPECT_FALSE( loadPlugin( kPlugin, { "panda_leftfinger" } ) );
  base_frame_ = tip_frame_;
  EXPECT_FALSE( loadPlugin( kPlugin, { "panda_link4" } ) );
}

TEST_F( MoveItPluginTest, SetRedundantJointsFails )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  EXPECT_FALSE( kinematics_solver_->setRedundantJoints( std::vector<unsigned int>{ 0 } ) );
}

TEST_F( MoveItPluginTest, SingularAndLimitTargetsStayFiniteInLimitsAndInTime )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  const auto &elbow = robot_model_->getVariableBounds( "panda_joint4" );
  // Joint 4 at its upper limit stretches the arm, joints 1, 3, 5 and 7 then turn about
  // aligned axes in the zero pose
  std::vector<std::vector<double>> targets = { { 0.0, 0.0, 0.0, elbow.max_position_, 0.0, 0.0, 0.0 } };
  for ( int i = 0; i < 60; ++i ) {
    std::vector<double> q;
    geometry_msgs::msg::Pose unused;
    generateRandomPose( q, unused );
    q[3] = i % 2 ? elbow.max_position_ : elbow.min_position_;
    if ( i < 20 ) {
      q = { q[0], 0.0, q[2], elbow.max_position_, q[4], 0.0, q[6] };
    }
    targets.push_back( q );
  }
  constexpr double timeout = 0.005;
  int solved = 0;
  int calls = 0;
  double slowest = 0.0;
  for ( size_t t = 0; t < targets.size(); ++t ) {
    robot_state_->setJointGroupPositions( joint_model_group_, targets[t] );
    robot_state_->updateLinkTransforms();
    auto pose = tf2::toMsg( robot_state_->getGlobalLinkTransform( tip_frame_ ) );
    // Odd stretched targets move 1 mm up, toward the workspace boundary
    const bool beyond = t < 21 && t % 2;
    pose.position.z += beyond ? 0.001 : 0.0;
    for ( const bool approximate : { false, true } ) {
      std::vector<double> seed, solution;
      geometry_msgs::msg::Pose unused;
      generateRandomPose( seed, unused );
      kinematics::KinematicsQueryOptions options;
      options.return_approximate_solution = approximate;
      moveit_msgs::msg::MoveItErrorCodes error_code;
      const auto start = std::chrono::steady_clock::now();
      const bool found =
          kinematics_solver_->searchPositionIK( pose, seed, timeout, solution, error_code, options );
      const double duration =
          std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();
      ++calls;
      slowest = std::max( slowest, duration );
      // Coarse, it catches a search that ignores the timeout, not scheduler delays
      EXPECT_LT( duration, 2.0 * timeout ) << calls;
      if ( !found ) {
        continue;
      }
      ++solved;
      for ( const double q : solution ) { EXPECT_TRUE( std::isfinite( q ) ) << calls; }
      double pos_error, ori_error;
      EXPECT_TRUE( approximate || verifyIKSolution( solution, pose, pos_error, ori_error ) ) << calls;
      robot_state_->setJointGroupPositions( joint_model_group_, solution );
      EXPECT_TRUE( robot_state_->satisfiesBounds( joint_model_group_ ) ) << calls;
    }
  }
  std::printf( "solved %d of %d, slowest %.2f ms\n", solved, calls, 1e3 * slowest );
  EXPECT_GE( solved, 100 );
}

TEST_F( MoveItPluginTest, ApproximateSolutionHasTheLowestError )
{
  ASSERT_TRUE( loadPlugin( kPlugin ) );
  const auto &elbow = robot_model_->getVariableBounds( "panda_joint4" );
  robot_state_->setJointGroupPositions(
      joint_model_group_, std::vector<double>{ 0.0, 0.0, 0.0, elbow.max_position_, 0.0, 0.0, 0.0 } );
  robot_state_->updateLinkTransforms();
  auto pose = tf2::toMsg( robot_state_->getGlobalLinkTransform( tip_frame_ ) );
  // 3 cm above the stretched arm, so the nearest pose the arm reaches is about 3 cm off
  pose.position.z += 0.03;
  kinematics::KinematicsQueryOptions approximate;
  approximate.return_approximate_solution = true;
  double worst = 0.0;
  for ( int i = 0; i < 20; ++i ) {
    std::vector<double> seed, solution;
    geometry_msgs::msg::Pose unused;
    generateRandomPose( seed, unused );
    moveit_msgs::msg::MoveItErrorCodes error_code;
    ASSERT_TRUE( kinematics_solver_->searchPositionIK( pose, seed, 0.005, solution, error_code,
                                                       approximate ) )
        << i;
    std::vector<geometry_msgs::msg::Pose> reached;
    ASSERT_TRUE( kinematics_solver_->getPositionFK( { tip_frame_ }, solution, reached ) );
    worst = std::max( worst, positionError( pose, reached[0] ) );
  }
  // A stalled solve near the seed would be up to 10 cm off
  EXPECT_LT( worst, 0.035 );
}

} // namespace

int main( int argc, char **argv )
{
  testing::InitGoogleTest( &argc, argv );
  rclcpp::init( argc, argv );
  int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
