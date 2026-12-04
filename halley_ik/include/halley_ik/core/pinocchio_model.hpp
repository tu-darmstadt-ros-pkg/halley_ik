#pragma once

#include <pinocchio/fwd.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

namespace urdf
{
class ModelInterface;
}

namespace halley_ik
{

/**
 * @brief Thread-safe wrapper around Pinocchio Model for kinematic computations
 *
 * Chain configurations ("angles") hold one scalar per chain joint. Continuous joints are
 * stored as (cos, sin) pairs in the full Pinocchio configuration and converted internally.
 * Const calls are thread-safe because every thread gets its own Data and buffers.
 */
class PinocchioModel
{
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  using Model = pinocchio::Model;
  using Data = pinocchio::Data;
  using SE3 = pinocchio::SE3;
  using FrameIndex = pinocchio::FrameIndex;
  using JointIndex = pinocchio::JointIndex;

  PinocchioModel() : model_( std::make_unique<Model>() ), instance_id_( nextInstanceId() ) { }

  ~PinocchioModel();

  PinocchioModel( const PinocchioModel & ) = delete;
  PinocchioModel &operator=( const PinocchioModel & ) = delete;

  bool loadFromURDF( const std::string &urdf_string, const std::string &base_frame,
                     const std::string &tip_frame, const std::vector<std::string> &joint_names = {} );

  /// Same as above for an already parsed URDF, e.g. MoveIt's RobotModel::getURDF()
  bool loadFromURDF( const std::shared_ptr<::urdf::ModelInterface> &urdf_tree,
                     const std::string &base_frame, const std::string &tip_frame,
                     const std::vector<std::string> &joint_names = {} );

  /// Replaces the position limits of the bounded chain joints, continuous joints keep theirs.
  /// Solvers copy the limits at construction, so call it before creating them.
  /// Returns false for a wrong size or lower > upper.
  bool setJointPositionLimits( const Eigen::VectorXd &lower, const Eigen::VectorXd &upper );

  bool isInitialized() const { return initialized_; }
  int getDof() const { return chain_nv_; }
  const Model &getModel() const { return *model_; }
  const std::vector<std::string> &getJointNames() const { return joint_names_; }
  const Eigen::VectorXd &getJointLowerLimits() const { return joint_lower_limits_; }
  const Eigen::VectorXd &getJointUpperLimits() const { return joint_upper_limits_; }
  const Eigen::VectorXd &getJointVelocityLimits() const { return joint_velocity_limits_; }

  Eigen::Isometry3d forwardKinematics( const Eigen::VectorXd &angles ) const;
  Eigen::MatrixXd computeJacobian( const Eigen::VectorXd &angles ) const;
  void computeKinematics( const Eigen::VectorXd &angles, Eigen::Isometry3d &pose,
                          Eigen::MatrixXd &jacobian ) const;

  Eigen::VectorXd chainToFullConfig( const Eigen::VectorXd &angles ) const;

  /// Sets the full configuration, non-chain joints such as flippers keep these values afterwards
  void setFullConfig( const Eigen::VectorXd &q_full );

  /// Where a joint lives in the full configuration, resolved once and reused every cycle
  struct JointSlot {
    int q_index = -1;        ///< -1 if the joint is not in the model
    bool continuous = false; ///< stored as [cos, sin]
  };
  JointSlot jointSlot( const std::string &joint_name ) const;

  /// Write positions of non-chain joints (e.g. flippers) into every workspace
  void setJointPositions( const std::vector<JointSlot> &slots, const Eigen::VectorXd &positions );

  /// Static gravity torque on the chain joints and its derivative w.r.t. the chain angles
  void computeGravity( const Eigen::VectorXd &angles, Eigen::VectorXd &tau,
                       Eigen::MatrixXd &dtau_dq ) const;

  /// Full-model placements and joint Jacobians in this thread's data, as collision queries need
  void computeJointJacobians( const Eigen::VectorXd &angles ) const;

  const std::vector<bool> &getJointWrappableFlags() const { return joint_is_wrappable_; }
  const std::vector<bool> &getJointContinuousFlags() const { return chain_joint_is_continuous_; }
  const std::vector<int> &getChainVIndices() const { return chain_v_indices_; }
  Data &getThreadData() const { return workspace().data; }

private:
  bool load( const std::function<void( Model & )> &build, const std::string &base_frame,
             const std::string &tip_frame, const std::vector<std::string> &joint_names );
  void updateWrappableFlags();

  /// Per-thread scratch so concurrent const calls never share buffers
  struct Workspace {
    Workspace( const Model &model, const Eigen::VectorXd &q_full_init )
        : data( model ), q_full( q_full_init ), J_full( 6, model.nv ), dtau_full( model.nv, model.nv )
    {
    }
    Data data;
    Eigen::VectorXd q_full;
    Eigen::MatrixXd J_full;
    Eigen::MatrixXd dtau_full;
  };

  Workspace &workspace() const;
  static std::uint64_t nextInstanceId();
  bool extractChainJoints( const std::string &base_frame, const std::string &tip_frame,
                           const std::vector<std::string> &joint_names );
  void anglesToFullConfig( const Eigen::VectorXd &angles ) const;
  /// Tip pose relative to the base frame from the frame placements in data
  Eigen::Isometry3d tipPoseInBase( Data &data ) const;
  void rotateToBaseFrame( const Data &data, Eigen::MatrixXd &jacobian ) const;

  std::unique_ptr<Model> model_;
  FrameIndex base_frame_id_{ 0 };
  FrameIndex tip_frame_id_{ 0 };

  std::vector<JointIndex> chain_joint_indices_;
  std::vector<int> chain_q_indices_;
  std::vector<int> chain_v_indices_;
  std::vector<bool> chain_joint_is_continuous_;

  int chain_nv_{ 0 };

  std::vector<std::string> joint_names_;
  Eigen::VectorXd joint_lower_limits_;
  Eigen::VectorXd joint_upper_limits_;
  Eigen::VectorXd joint_velocity_limits_;

  std::vector<bool> joint_is_wrappable_;

  mutable std::mutex workspace_mutex_;
  mutable std::unordered_map<std::thread::id, std::unique_ptr<Workspace>> workspaces_;
  /// Renewed on every load so a thread_local workspace pointer is never reused stale
  std::uint64_t instance_id_;
  /// Values for non-chain joints, copied into every workspace
  Eigen::VectorXd q_full_template_;

  bool initialized_{ false };
};

} // namespace halley_ik
