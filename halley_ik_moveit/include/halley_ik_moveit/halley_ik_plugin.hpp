/**
 * @file halley_ik_plugin.hpp
 * @brief MoveIt kinematics plugin running QuIK (Halley's method) with random restarts
 */

#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <moveit/kinematics_base/kinematics_base.hpp>
#include <moveit/robot_model/robot_model.hpp>
#include <rclcpp/rclcpp.hpp>

#include "halley_ik/core/pinocchio_model.hpp"
#include "halley_ik/solver/solver_options.hpp"

namespace halley_ik_moveit
{

class HalleyIkPlugin : public kinematics::KinematicsBase
{
public:
  bool initialize( const rclcpp::Node::SharedPtr &node, const moveit::core::RobotModel &robot_model,
                   const std::string &group_name, const std::string &base_frame,
                   const std::vector<std::string> &tip_frames,
                   double search_discretization ) override;

  bool getPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                      const std::vector<double> &ik_seed_state, std::vector<double> &solution,
                      moveit_msgs::msg::MoveItErrorCodes &error_code,
                      const kinematics::KinematicsQueryOptions &options =
                          kinematics::KinematicsQueryOptions() ) const override;

  bool searchPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                         const std::vector<double> &ik_seed_state, double timeout,
                         std::vector<double> &solution,
                         moveit_msgs::msg::MoveItErrorCodes &error_code,
                         const kinematics::KinematicsQueryOptions &options =
                             kinematics::KinematicsQueryOptions() ) const override;

  bool searchPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                         const std::vector<double> &ik_seed_state, double timeout,
                         const std::vector<double> &consistency_limits, std::vector<double> &solution,
                         moveit_msgs::msg::MoveItErrorCodes &error_code,
                         const kinematics::KinematicsQueryOptions &options =
                             kinematics::KinematicsQueryOptions() ) const override;

  bool searchPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                         const std::vector<double> &ik_seed_state, double timeout,
                         std::vector<double> &solution, const IKCallbackFn &solution_callback,
                         moveit_msgs::msg::MoveItErrorCodes &error_code,
                         const kinematics::KinematicsQueryOptions &options =
                             kinematics::KinematicsQueryOptions() ) const override;

  bool searchPositionIK( const geometry_msgs::msg::Pose &ik_pose,
                         const std::vector<double> &ik_seed_state, double timeout,
                         const std::vector<double> &consistency_limits,
                         std::vector<double> &solution, const IKCallbackFn &solution_callback,
                         moveit_msgs::msg::MoveItErrorCodes &error_code,
                         const kinematics::KinematicsQueryOptions &options =
                             kinematics::KinematicsQueryOptions() ) const override;

  bool getPositionFK( const std::vector<std::string> &link_names,
                      const std::vector<double> &joint_angles,
                      std::vector<geometry_msgs::msg::Pose> &poses ) const override;

  /// RobotModelLoader drops a solver whose supportsGroup fails, the base class fails for every
  /// non-chain group. initialize checks the group instead.
  bool supportsGroup( const moveit::core::JointModelGroup *jmg,
                      std::string *error_text_out = nullptr ) const override;

  using kinematics::KinematicsBase::setRedundantJoints;
  /// Fails, the solver does not discretize redundant joints
  bool setRedundantJoints( const std::vector<unsigned int> &redundant_joint_indices ) override;

  const std::vector<std::string> &getJointNames() const override { return joint_names_; }
  const std::vector<std::string> &getLinkNames() const override { return link_names_; }

private:
  /// Default constructed for a solve that did not run, which never counts as approximate
  struct Solution {
    Eigen::VectorXd q;
    double error_norm = std::numeric_limits<double>::infinity();
    bool success = false;
  };

  /// Builds the solver from parameters under `prefix`, such as "robot_description_kinematics.arm."
  void createSolver( const rclcpp::Node::SharedPtr &node, const std::string &prefix );

  template<int DOF>
  void bindSolver();

  /// One local solve from `seed`, called concurrently
  Solution solve( const Eigen::Isometry3d &target, const Eigen::VectorXd &seed,
                  const halley_ik::SolverOptions &options ) const;

  /// Declares `name` with `value` as default unless declared, then reads it into `value`.
  /// Accepts an integer for a double, throws std::invalid_argument for any other type.
  template<typename T>
  static void getParam( const rclcpp::Node::SharedPtr &node, const std::string &name, T &value )
  {
    if ( !node->has_parameter( name ) ) {
      rcl_interfaces::msg::ParameterDescriptor descriptor;
      // A fixed type would throw at declaration for an integer override of a double
      descriptor.dynamic_typing = true;
      node->declare_parameter( name, rclcpp::ParameterValue( value ), descriptor );
    }
    const rclcpp::ParameterValue param = node->get_parameter( name ).get_parameter_value();
    try {
      if constexpr ( std::is_same_v<T, double> ) {
        value = param.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER
                    ? static_cast<double>( param.get<int64_t>() )
                    : param.get<double>();
      } else {
        value = param.get<T>();
      }
    } catch ( const rclcpp::ParameterTypeException &e ) {
      throw std::invalid_argument( "parameter '" + name + "' " + e.what() );
    }
  }

  bool initializeImpl( const rclcpp::Node::SharedPtr &node,
                       const moveit::core::RobotModel &robot_model, const std::string &group_name,
                       const std::string &base_frame, const std::vector<std::string> &tip_frames,
                       double search_discretization );

  /// Sets `error_code` and returns false for a request the solver cannot run
  bool checkRequest( const Eigen::Isometry3d &target, const std::vector<double> &ik_seed_state,
                     const std::vector<double> &consistency_limits,
                     moveit_msgs::msg::MoveItErrorCodes &error_code ) const;

  bool searchPositionIKImpl( const geometry_msgs::msg::Pose &ik_pose,
                             const std::vector<double> &ik_seed_state, double timeout,
                             const std::vector<double> &consistency_limits,
                             std::vector<double> &solution, const IKCallbackFn &solution_callback,
                             moveit_msgs::msg::MoveItErrorCodes &error_code,
                             const kinematics::KinematicsQueryOptions &options ) const;

  /// seed + alpha * (random - seed) with alpha growing over the restarts, inside [lower, upper]
  void getRestartSeed( Eigen::VectorXd &config, const Eigen::VectorXd &seed,
                       const Eigen::VectorXd &lower, const Eigen::VectorXd &upper,
                       int restart ) const;

  /// Writes the chain solution `q` into a copy of the seed, continuous joints in the turn
  /// nearest the seed, then checks the consistency limits and the callback
  bool validateAndStoreSolution( const Eigen::VectorXd &q, const std::vector<double> &ik_seed_state,
                                 const std::vector<double> &consistency_limits,
                                 std::vector<double> &solution, const IKCallbackFn &solution_callback,
                                 const geometry_msgs::msg::Pose &callback_pose ) const;

  /// The chain joints of a group-sized vector
  Eigen::VectorXd toEigen( const std::vector<double> &vec ) const;

  bool initialized_{ false };
  const moveit::core::JointModelGroup *joint_model_group_{ nullptr };
  std::shared_ptr<halley_ik::PinocchioModel> pinocchio_model_;

  /// Every group joint with a variable, so MoveIt maps the whole group onto the solution
  std::vector<std::string> joint_names_;
  std::vector<std::string> link_names_;
  int variable_count_{ 0 };
  /// Group variable index of each joint from base to tip, the joints the solver moves
  std::vector<int> chain_variables_;
  /// Limits of the chain joints
  Eigen::VectorXd joint_lower_limits_;
  Eigen::VectorXd joint_upper_limits_;
  std::vector<bool> joint_bounded_; ///< false for continuous joints, their limits are only a span
  int dof_{ 0 };                    ///< chain joints

  int max_search_restarts_{ -1 }; ///< negative restarts until the timeout
  double closest_to_seed_time_{ 0.0 };
  double closest_to_seed_radius_{ 0.1 };
  int closest_to_seed_patience_{ 0 }; ///< solves without a closer solution that end the search

  halley_ik::SolverOptions options_;
  std::function<halley_ik::SolverResult( const Eigen::Isometry3d &, const Eigen::VectorXd &,
                                         const halley_ik::SolverOptions & )>
      solve_;
};

} // namespace halley_ik_moveit
