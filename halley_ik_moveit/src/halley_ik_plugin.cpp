/**
 * @file halley_ik_plugin.cpp
 * @brief MoveIt kinematics plugin running QuIK with random restarts
 */

#include "halley_ik_moveit/halley_ik_plugin.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>

#include <moveit/robot_state/robot_state.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tinyxml2.h>
#include <urdf_parser/urdf_parser.h>

#include "halley_ik/solver/halley_solver.hpp"

namespace halley_ik_moveit
{

namespace
{

rclcpp::Logger getLogger() { return rclcpp::get_logger( "halley_ik_moveit" ); }

/// Empty string if the model is null or cannot be exported
std::string exportURDFToString( const urdf::ModelInterfaceSharedPtr &urdf_model )
{
  if ( !urdf_model ) {
    return "";
  }
  std::unique_ptr<tinyxml2::XMLDocument> urdf_doc( urdf::exportURDF( *urdf_model ) );
  if ( !urdf_doc ) {
    return "";
  }
  tinyxml2::XMLPrinter printer;
  urdf_doc->Print( &printer );
  return printer.CStr();
}

Eigen::Isometry3d poseToIsometry( const geometry_msgs::msg::Pose &pose )
{
  Eigen::Isometry3d iso;
  tf2::fromMsg( pose, iso );
  return iso;
}

// Mixed metre and radian norm of the task error up to which an approximate solution counts
constexpr double kApproximateError = 0.1;
// Approximate solutions this close to the lowest error count as equal, the nearest to the seed wins
constexpr double kApproximateMargin = 1e-3;

/// Squared joint distance, continuous joints count their shortest turn
double seedDistance( const Eigen::VectorXd &q, const Eigen::VectorXd &seed,
                     const std::vector<bool> &bounded )
{
  double sum = 0.0;
  for ( int i = 0; i < seed.size(); ++i ) {
    const double diff = q( i ) - seed( i );
    const double d = bounded[i] ? diff : std::remainder( diff, 2.0 * M_PI );
    sum += d * d;
  }
  return sum;
}

bool checkConsistency( const std::vector<double> &seed, const std::vector<double> &solution,
                       const std::vector<double> &consistency_limits )
{
  for ( size_t i = 0; i < seed.size(); ++i ) {
    if ( std::abs( seed[i] - solution[i] ) > consistency_limits[i] ) {
      return false;
    }
  }
  return true;
}

} // namespace

template<int DOF>
void HalleyIkPlugin::bindSolver()
{
  auto solver = std::make_shared<halley_ik::HalleySolver<DOF>>( pinocchio_model_ );
  solve_ = [solver]( const Eigen::Isometry3d &target, const Eigen::VectorXd &seed,
                     const halley_ik::SolverOptions &options ) {
    return solver->solve( target, seed, options );
  };
}

void HalleyIkPlugin::createSolver( const rclcpp::Node::SharedPtr &node, const std::string &prefix )
{
  const std::string p = prefix + "quik.";
  getParam( node, p + "max_iterations", options_.max_iterations );
  getParam( node, p + "exit_tolerance", options_.exit_tolerance );
  getParam( node, p + "minimum_step_size", options_.minimum_step_size );
  getParam( node, p + "lambda_squared", options_.lambda_squared );
  getParam( node, p + "max_linear_step_size", options_.max_linear_step_size );
  getParam( node, p + "max_angular_step_size", options_.max_angular_step_size );
  getParam( node, p + "relative_improvement_tolerance", options_.relative_improvement_tolerance );
  // A restart from a new seed beats waiting out a stalled solve
  options_.max_consecutive_grad_fails = 2;
  getParam( node, p + "max_consecutive_grad_fails", options_.max_consecutive_grad_fails );
  getParam( node, p + "max_gradient_fails", options_.max_gradient_fails );
  getParam( node, p + "weighted_pseudoinverse", options_.weighted_pseudoinverse );
  getParam( node, p + "optimize_manipulability", options_.optimize_manipulability );
  getParam( node, p + "max_refinement_iterations", options_.max_refinement_iterations );
  getParam( node, p + "manipulability_threshold", options_.manipulability_threshold );
  getParam( node, p + "manipulability_gain", options_.manipulability_gain );
  getParam( node, p + "nullspace_steering", options_.nullspace_steering );
  getParam( node, p + "nullspace_steering_max_step", options_.nullspace_steering_max_step );
  getParam( node, p + "nullspace_steering_fd_epsilon", options_.nullspace_steering_fd_epsilon );

  // Fixed-size solvers keep their Eigen types on the stack for common arm sizes
  switch ( dof_ ) {
  case 5:
    bindSolver<5>();
    break;
  case 6:
    bindSolver<6>();
    break;
  case 7:
    bindSolver<7>();
    break;
  default:
    bindSolver<Eigen::Dynamic>();
    break;
  }
}

HalleyIkPlugin::Solution HalleyIkPlugin::solve( const Eigen::Isometry3d &target,
                                                const Eigen::VectorXd &seed,
                                                const halley_ik::SolverOptions &options ) const
{
  halley_ik::SolverResult r = solve_( target, seed, options );
  if ( r.break_reason == halley_ik::BreakReason::INVALID_INPUT ) {
    return {};
  }
  return { std::move( r.solution ), r.final_error.norm(), r.success() };
}

bool HalleyIkPlugin::initialize( const rclcpp::Node::SharedPtr &node,
                                 const moveit::core::RobotModel &robot_model,
                                 const std::string &group_name, const std::string &base_frame,
                                 const std::vector<std::string> &tip_frames,
                                 double search_discretization )
{
  // MoveIt's plugin loader catches only pluginlib exceptions, anything else ends move_group
  try {
    return initializeImpl( node, robot_model, group_name, base_frame, tip_frames,
                           search_discretization );
  } catch ( const std::exception &e ) {
    RCLCPP_ERROR( getLogger(), "Failed to initialize group '%s': %s", group_name.c_str(), e.what() );
    return false;
  }
}

bool HalleyIkPlugin::initializeImpl( const rclcpp::Node::SharedPtr &node,
                                     const moveit::core::RobotModel &robot_model,
                                     const std::string &group_name, const std::string &base_frame,
                                     const std::vector<std::string> &tip_frames,
                                     double search_discretization )
{
  storeValues( robot_model, group_name, base_frame, tip_frames, search_discretization );

  joint_model_group_ = robot_model_->getJointModelGroup( group_name );
  if ( !joint_model_group_ ) {
    RCLCPP_ERROR( getLogger(), "Joint group '%s' not found", group_name.c_str() );
    return false;
  }
  if ( tip_frames.size() != 1 ) {
    RCLCPP_ERROR( getLogger(), "Only a single tip frame is supported, got %zu", tip_frames.size() );
    return false;
  }

  const std::string prefix = "robot_description_kinematics." + group_name + ".";
  getParam( node, prefix + "search.max_restarts", max_search_restarts_ );
  getParam( node, prefix + "search.closest_to_seed_time", closest_to_seed_time_ );
  if ( !( closest_to_seed_time_ >= 0.0 ) ) {
    RCLCPP_ERROR( getLogger(), "search.closest_to_seed_time must be >= 0" );
    return false;
  }
  getParam( node, prefix + "search.closest_to_seed_radius", closest_to_seed_radius_ );
  if ( !( closest_to_seed_radius_ >= 0.0 ) ) {
    RCLCPP_ERROR( getLogger(), "search.closest_to_seed_radius must be >= 0" );
    return false;
  }

  // The solver moves the joints from base to tip, other group joints such as fingers keep the seed
  std::vector<const moveit::core::JointModel *> chain;
  const moveit::core::LinkModel *link = robot_model.getLinkModel( tip_frames[0] );
  for ( ; link && link->getName() != base_frame; link = link->getParentLinkModel() ) {
    if ( link->getParentJointModel()->getVariableCount() > 0 ) {
      chain.insert( chain.begin(), link->getParentJointModel() );
    }
  }
  if ( !link ) {
    RCLCPP_ERROR( getLogger(), "Tip '%s' is not below base '%s'", tip_frames[0].c_str(),
                  base_frame.c_str() );
    return false;
  }
  for ( const auto *joint : chain ) {
    if ( !joint_model_group_->hasJointModel( joint->getName() ) || joint->getMimic() ||
         joint->getVariableCount() != 1 ) {
      RCLCPP_ERROR( getLogger(),
                    "Joint '%s' between '%s' and '%s' is not a single variable "
                    "joint of group '%s'",
                    joint->getName().c_str(), base_frame.c_str(), tip_frames[0].c_str(),
                    group_name.c_str() );
      return false;
    }
  }

  joint_names_.clear();
  for ( const auto *joint : joint_model_group_->getJointModels() ) {
    if ( joint->getVariableCount() > 0 ) {
      joint_names_.push_back( joint->getName() );
    }
  }
  link_names_ = joint_model_group_->getLinkModelNames();
  variable_count_ = static_cast<int>( joint_model_group_->getVariableCount() );
  dof_ = static_cast<int>( chain.size() );

  std::vector<std::string> chain_names;
  chain_variables_.clear();
  joint_lower_limits_.resize( dof_ );
  joint_upper_limits_.resize( dof_ );
  joint_bounded_.assign( dof_, false );
  for ( int i = 0; i < dof_; ++i ) {
    chain_names.push_back( chain[i]->getName() );
    chain_variables_.push_back( joint_model_group_->getVariableGroupIndex( chain_names.back() ) );
    const auto &bounds = chain[i]->getVariableBounds()[0];
    if ( bounds.position_bounded_ ) {
      joint_lower_limits_( i ) = bounds.min_position_;
      joint_upper_limits_( i ) = bounds.max_position_;
      joint_bounded_[i] = true;
    } else {
      joint_lower_limits_( i ) = -M_PI;
      joint_upper_limits_( i ) = M_PI;
    }
  }

  const std::string urdf = exportURDFToString( robot_model.getURDF() );
  if ( urdf.empty() ) {
    RCLCPP_ERROR( getLogger(), "Failed to export URDF from robot model" );
    return false;
  }
  pinocchio_model_ = std::make_shared<halley_ik::PinocchioModel>();
  if ( !pinocchio_model_->loadFromURDF( urdf, base_frame, tip_frames[0], chain_names ) ) {
    RCLCPP_ERROR( getLogger(), "Failed to load Pinocchio model from URDF" );
    return false;
  }
  if ( pinocchio_model_->getDof() != dof_ ) {
    RCLCPP_ERROR( getLogger(), "DOF mismatch: MoveIt=%d, Pinocchio=%d", dof_,
                  pinocchio_model_->getDof() );
    return false;
  }
  // MoveIt's bounds include joint_limits.yaml overrides that the URDF lacks
  if ( !pinocchio_model_->setJointPositionLimits( joint_lower_limits_, joint_upper_limits_ ) ) {
    RCLCPP_ERROR( getLogger(), "Invalid joint bounds for group '%s'", group_name.c_str() );
    return false;
  }

  createSolver( node, prefix );

  initialized_ = true;
  RCLCPP_INFO( getLogger(), "Initialized for group '%s' with %d DOF", group_name.c_str(), dof_ );
  return true;
}

bool HalleyIkPlugin::supportsGroup( const moveit::core::JointModelGroup *, std::string * ) const
{
  return true;
}

bool HalleyIkPlugin::setRedundantJoints( const std::vector<unsigned int> & )
{
  RCLCPP_ERROR( getLogger(), "setRedundantJoints is not supported" );
  return false;
}

bool HalleyIkPlugin::getPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                                    const std::vector<double> &ik_seed_state,
                                    std::vector<double> &solution,
                                    moveit_msgs::msg::MoveItErrorCodes &error_code,
                                    const kinematics::KinematicsQueryOptions &options ) const
{
  const Eigen::Isometry3d target = poseToIsometry( ik_pose );
  if ( !checkRequest( target, ik_seed_state, {}, error_code ) ) {
    return false;
  }

  Solution result = solve( target, toEigen( ik_seed_state ), options_ );
  if ( result.success ||
       ( options.return_approximate_solution && result.error_norm < kApproximateError ) ) {
    validateAndStoreSolution( result.q, ik_seed_state, {}, solution, nullptr, ik_pose );
    error_code.val = moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    return true;
  }
  error_code.val = moveit_msgs::msg::MoveItErrorCodes::NO_IK_SOLUTION;
  return false;
}

bool HalleyIkPlugin::searchPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                                       const std::vector<double> &ik_seed_state, double timeout,
                                       std::vector<double> &solution,
                                       moveit_msgs::msg::MoveItErrorCodes &error_code,
                                       const kinematics::KinematicsQueryOptions &options ) const
{
  return searchPositionIKImpl( ik_pose, ik_seed_state, timeout, {}, solution, nullptr, error_code,
                               options );
}

bool HalleyIkPlugin::searchPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                                       const std::vector<double> &ik_seed_state, double timeout,
                                       const std::vector<double> &consistency_limits,
                                       std::vector<double> &solution,
                                       moveit_msgs::msg::MoveItErrorCodes &error_code,
                                       const kinematics::KinematicsQueryOptions &options ) const
{
  return searchPositionIKImpl( ik_pose, ik_seed_state, timeout, consistency_limits, solution,
                               nullptr, error_code, options );
}

bool HalleyIkPlugin::searchPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                                       const std::vector<double> &ik_seed_state, double timeout,
                                       std::vector<double> &solution,
                                       const IKCallbackFn &solution_callback,
                                       moveit_msgs::msg::MoveItErrorCodes &error_code,
                                       const kinematics::KinematicsQueryOptions &options ) const
{
  return searchPositionIKImpl( ik_pose, ik_seed_state, timeout, {}, solution, solution_callback,
                               error_code, options );
}

bool HalleyIkPlugin::searchPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                                       const std::vector<double> &ik_seed_state, double timeout,
                                       const std::vector<double> &consistency_limits,
                                       std::vector<double> &solution,
                                       const IKCallbackFn &solution_callback,
                                       moveit_msgs::msg::MoveItErrorCodes &error_code,
                                       const kinematics::KinematicsQueryOptions &options ) const
{
  return searchPositionIKImpl( ik_pose, ik_seed_state, timeout, consistency_limits, solution,
                               solution_callback, error_code, options );
}

bool HalleyIkPlugin::searchPositionIKImpl( const geometry_msgs::msg::Pose &ik_pose,
                                           const std::vector<double> &ik_seed_state, double timeout,
                                           const std::vector<double> &consistency_limits,
                                           std::vector<double> &solution,
                                           const IKCallbackFn &solution_callback,
                                           moveit_msgs::msg::MoveItErrorCodes &error_code,
                                           const kinematics::KinematicsQueryOptions &options ) const
{
  const Eigen::Isometry3d target = poseToIsometry( ik_pose );
  if ( !checkRequest( target, ik_seed_state, consistency_limits, error_code ) ) {
    return false;
  }
  // The restart loop compares against the timeout, which never ends it for NaN or infinity
  if ( !std::isfinite( timeout ) ) {
    RCLCPP_ERROR( getLogger(), "searchPositionIK: timeout must be finite, got %f", timeout );
    error_code.val = moveit_msgs::msg::MoveItErrorCodes::FAILURE;
    return false;
  }

  const Eigen::VectorXd seed = toEigen( ik_seed_state );
  // Restarts sample this range. With consistency limits the solver is held inside it too.
  Eigen::VectorXd lower( dof_ ), upper( dof_ );
  for ( int i = 0; i < dof_; ++i ) {
    const double radius = consistency_limits.empty() ? M_PI : consistency_limits[chain_variables_[i]];
    lower( i ) = seed( i ) - radius;
    upper( i ) = seed( i ) + radius;
    if ( joint_bounded_[i] ) {
      lower( i ) = consistency_limits.empty() ? joint_lower_limits_( i )
                                              : std::max( lower( i ), joint_lower_limits_( i ) );
      upper( i ) = consistency_limits.empty() ? joint_upper_limits_( i )
                                              : std::min( upper( i ), joint_upper_limits_( i ) );
    }
  }
  if ( ( lower.array() > upper.array() ).any() ) {
    error_code.val = moveit_msgs::msg::MoveItErrorCodes::NO_IK_SOLUTION;
    return false;
  }
  halley_ik::SolverOptions windowed;
  if ( !consistency_limits.empty() ) {
    windowed = options_;
    windowed.dynamic_joint_lower = lower;
    windowed.dynamic_joint_upper = upper;
  }
  const halley_ik::SolverOptions &solver_options = consistency_limits.empty() ? options_ : windowed;

  const auto start_time = std::chrono::steady_clock::now();
  const auto elapsed = [&start_time]() {
    return std::chrono::duration<double>( std::chrono::steady_clock::now() - start_time ).count();
  };
  const bool closest = closest_to_seed_time_ > 0.0;
  const double done_distance = closest_to_seed_radius_ * closest_to_seed_radius_;
  std::vector<double> candidate;
  double best_distance = std::numeric_limits<double>::infinity();
  bool found = false;
  // Returns true when the search is done
  auto accept = [&]( const Solution &r ) {
    if ( !r.success ) {
      return false;
    }
    const double distance = seedDistance( r.q, seed, joint_bounded_ );
    if ( distance >= best_distance ||
         !validateAndStoreSolution( r.q, ik_seed_state, consistency_limits, candidate,
                                    solution_callback, ik_pose ) ) {
      return false;
    }
    solution = candidate;
    best_distance = distance;
    found = true;
    return !closest || distance <= done_distance;
  };

  std::vector<Solution> approximates;
  auto keepApproximate = [&]( const Solution &r ) {
    if ( options.return_approximate_solution && r.error_norm < kApproximateError ) {
      approximates.push_back( r );
    }
  };

  Solution result = solve( target, seed, solver_options );
  keepApproximate( result );
  Eigen::VectorXd restart_seed( dof_ );
  for ( int restart = 0; !accept( result ); ++restart ) {
    const double t = elapsed();
    if ( t > timeout || ( found && t > closest_to_seed_time_ ) ||
         ( !found && max_search_restarts_ >= 0 && restart >= max_search_restarts_ ) ) {
      break;
    }
    getRestartSeed( restart_seed, seed, lower, upper, restart );
    result = solve( target, restart_seed, solver_options );
    keepApproximate( result );
  }
  if ( found ) {
    error_code.val = moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    return true;
  }

  // Beyond the reach solves wander, so among the lowest errors the one nearest the seed wins
  const Solution *approximate = nullptr;
  double lowest = std::numeric_limits<double>::infinity();
  for ( const auto &a : approximates ) { lowest = std::min( lowest, a.error_norm ); }
  double nearest = std::numeric_limits<double>::infinity();
  for ( const auto &a : approximates ) {
    const double distance = seedDistance( a.q, seed, joint_bounded_ );
    if ( a.error_norm <= lowest + kApproximateMargin && distance < nearest ) {
      approximate = &a;
      nearest = distance;
    }
  }
  // The approximate solution passes the same consistency limits and callback
  if ( approximate && validateAndStoreSolution( approximate->q, ik_seed_state, consistency_limits,
                                                candidate, solution_callback, ik_pose ) ) {
    solution = candidate;
    error_code.val = moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    return true;
  }

  error_code.val = moveit_msgs::msg::MoveItErrorCodes::NO_IK_SOLUTION;
  return false;
}

bool HalleyIkPlugin::checkRequest( const Eigen::Isometry3d &target,
                                   const std::vector<double> &ik_seed_state,
                                   const std::vector<double> &consistency_limits,
                                   moveit_msgs::msg::MoveItErrorCodes &error_code ) const
{
  const auto finite = []( double v ) { return std::isfinite( v ); };
  if ( !initialized_ || ik_seed_state.size() != static_cast<size_t>( variable_count_ ) ||
       !std::all_of( ik_seed_state.begin(), ik_seed_state.end(), finite ) ||
       ( !consistency_limits.empty() &&
         consistency_limits.size() != static_cast<size_t>( variable_count_ ) ) ||
       !std::all_of( consistency_limits.begin(), consistency_limits.end(),
                     []( double v ) { return std::isfinite( v ) && v >= 0.0; } ) ) {
    error_code.val = moveit_msgs::msg::MoveItErrorCodes::INVALID_ROBOT_STATE;
    return false;
  }
  if ( !target.matrix().allFinite() ) {
    error_code.val = moveit_msgs::msg::MoveItErrorCodes::INVALID_GOAL_CONSTRAINTS;
    return false;
  }
  return true;
}

void HalleyIkPlugin::getRestartSeed( Eigen::VectorXd &config, const Eigen::VectorXd &seed,
                                     const Eigen::VectorXd &lower, const Eigen::VectorXd &upper,
                                     int restart ) const
{
  // Early restarts stay near the seed, from the eleventh on they are uniform samples
  constexpr std::array<double, 11> kAlpha = { 0.1, 0.167, 0.234, 0.3, 0.4, 0.5,
                                              0.6, 0.7,   0.8,   0.9, 1.0 };
  const double alpha = kAlpha[std::min<size_t>( restart, kAlpha.size() - 1 )];
  // One engine per thread, so concurrent searches never share it
  thread_local std::mt19937 rng{ std::random_device{}() };
  config.resize( dof_ );
  for ( int i = 0; i < dof_; ++i ) {
    const double random_target =
        lower( i ) < upper( i )
            ? std::uniform_real_distribution<double>( lower( i ), upper( i ) )( rng )
            : seed( i );
    // The clamp catches a seed outside the joint limits
    config( i ) =
        std::clamp( seed( i ) + alpha * ( random_target - seed( i ) ), lower( i ), upper( i ) );
  }
}

bool HalleyIkPlugin::getPositionFK( const std::vector<std::string> &link_names,
                                    const std::vector<double> &joint_angles,
                                    std::vector<geometry_msgs::msg::Pose> &poses ) const
{
  if ( !initialized_ || joint_angles.size() != static_cast<size_t>( variable_count_ ) ) {
    return false;
  }

  poses.resize( link_names.size() );
  if ( link_names.size() == 1 && link_names[0] == getTipFrame() ) {
    poses[0] = tf2::toMsg( pinocchio_model_->forwardKinematics( toEigen( joint_angles ) ) );
    return true;
  }

  for ( const auto &name : link_names ) {
    if ( !robot_model_->hasLinkModel( name ) ) {
      RCLCPP_ERROR( getLogger(), "getPositionFK: unknown link '%s'", name.c_str() );
      return false;
    }
  }
  moveit::core::RobotState state( robot_model_ );
  state.setToDefaultValues();
  state.setJointGroupPositions( joint_model_group_, joint_angles );
  state.updateLinkTransforms();
  const Eigen::Isometry3d base_inv = state.getGlobalLinkTransform( getBaseFrame() ).inverse();
  for ( size_t i = 0; i < link_names.size(); ++i ) {
    poses[i] = tf2::toMsg( base_inv * state.getGlobalLinkTransform( link_names[i] ) );
  }
  return true;
}

Eigen::VectorXd HalleyIkPlugin::toEigen( const std::vector<double> &vec ) const
{
  Eigen::VectorXd chain( dof_ );
  for ( int i = 0; i < dof_; ++i ) { chain( i ) = vec[chain_variables_[i]]; }
  return chain;
}

bool HalleyIkPlugin::validateAndStoreSolution( const Eigen::VectorXd &q,
                                               const std::vector<double> &ik_seed_state,
                                               const std::vector<double> &consistency_limits,
                                               std::vector<double> &solution,
                                               const IKCallbackFn &solution_callback,
                                               const geometry_msgs::msg::Pose &callback_pose ) const
{
  solution = ik_seed_state;
  for ( int i = 0; i < dof_; ++i ) {
    const int v = chain_variables_[i];
    // The solver lets continuous joints run several turns, the caller expects the seed's turn
    solution[v] = joint_bounded_[i]
                      ? q( i )
                      : ik_seed_state[v] + std::remainder( q( i ) - ik_seed_state[v], 2.0 * M_PI );
  }

  if ( !consistency_limits.empty() &&
       !checkConsistency( ik_seed_state, solution, consistency_limits ) ) {
    return false;
  }

  if ( solution_callback ) {
    moveit_msgs::msg::MoveItErrorCodes callback_error;
    solution_callback( callback_pose, solution, callback_error );
    if ( callback_error.val != moveit_msgs::msg::MoveItErrorCodes::SUCCESS ) {
      return false;
    }
  }
  return true;
}

} // namespace halley_ik_moveit

PLUGINLIB_EXPORT_CLASS( halley_ik_moveit::HalleyIkPlugin, kinematics::KinematicsBase )
