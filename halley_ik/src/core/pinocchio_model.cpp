#include "halley_ik/core/pinocchio_model.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <iostream>
#include <thread>

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>

namespace halley_ik
{

PinocchioModel::~PinocchioModel() = default;

std::uint64_t PinocchioModel::nextInstanceId()
{
  static std::atomic<std::uint64_t> next{ 1 };
  return next++;
}

bool PinocchioModel::loadFromURDF( const std::string &urdf_string, const std::string &base_frame,
                                   const std::string &tip_frame,
                                   const std::vector<std::string> &joint_names )
{
  return load( [&]( Model &model ) { pinocchio::urdf::buildModelFromXML( urdf_string, model ); },
               base_frame, tip_frame, joint_names );
}

bool PinocchioModel::loadFromURDF( const std::shared_ptr<::urdf::ModelInterface> &urdf_tree,
                                   const std::string &base_frame, const std::string &tip_frame,
                                   const std::vector<std::string> &joint_names )
{
  if ( !urdf_tree ) {
    std::cerr << "[halley_ik] URDF model is null" << std::endl;
    initialized_ = false;
    return false;
  }
  return load( [&]( Model &model ) { pinocchio::urdf::buildModel( urdf_tree, model ); }, base_frame,
               tip_frame, joint_names );
}

bool PinocchioModel::load( const std::function<void( Model & )> &build,
                           const std::string &base_frame, const std::string &tip_frame,
                           const std::vector<std::string> &joint_names )
{
  initialized_ = false;
  {
    std::lock_guard<std::mutex> lock( workspace_mutex_ );
    workspaces_.clear();
  }
  instance_id_ = nextInstanceId();

  *model_ = Model();
  try {
    build( *model_ );
  } catch ( const std::exception &e ) {
    std::cerr << "[halley_ik] Failed to parse URDF: " << e.what() << std::endl;
    return false;
  }

  if ( !model_->existFrame( base_frame ) ) {
    std::cerr << "[halley_ik] Base frame '" << base_frame << "' not found" << std::endl;
    return false;
  }
  if ( !model_->existFrame( tip_frame ) ) {
    std::cerr << "[halley_ik] Tip frame '" << tip_frame << "' not found" << std::endl;
    return false;
  }

  base_frame_id_ = model_->getFrameId( base_frame );
  // A base at the world origin is the universe frame, which skips the base placement on every call
  const auto &base = model_->frames[base_frame_id_];
  if ( base.parentJoint == 0 && base.placement == SE3::Identity() ) {
    base_frame_id_ = 0;
  }
  tip_frame_id_ = model_->getFrameId( tip_frame );

  if ( !extractChainJoints( base_frame, tip_frame, joint_names ) ) {
    return false;
  }

  joint_lower_limits_.resize( chain_nv_ );
  joint_upper_limits_.resize( chain_nv_ );
  joint_velocity_limits_.resize( chain_nv_ );

  for ( size_t i = 0; i < chain_joint_indices_.size(); ++i ) {
    int q_idx = chain_q_indices_[i];
    int v_idx = chain_v_indices_[i];

    if ( chain_joint_is_continuous_[i] ) {
      joint_lower_limits_( i ) = -M_PI;
      joint_upper_limits_( i ) = M_PI;
    } else {
      joint_lower_limits_( i ) = model_->lowerPositionLimit( q_idx );
      joint_upper_limits_( i ) = model_->upperPositionLimit( q_idx );
      if ( joint_lower_limits_( i ) > joint_upper_limits_( i ) ) {
        joint_lower_limits_( i ) = -M_PI;
        joint_upper_limits_( i ) = M_PI;
      }
    }

    joint_velocity_limits_( i ) = model_->velocityLimit( v_idx );
    // Fallback for URDFs without a positive finite velocity limit
    if ( joint_velocity_limits_( i ) <= 0.0 || !std::isfinite( joint_velocity_limits_( i ) ) ) {
      joint_velocity_limits_( i ) = 10.0;
    }
  }

  updateWrappableFlags();

  q_full_template_ = pinocchio::neutral( *model_ );
  initialized_ = true;
  return true;
}

bool PinocchioModel::setJointPositionLimits( const Eigen::VectorXd &lower,
                                             const Eigen::VectorXd &upper )
{
  if ( lower.size() != chain_nv_ || upper.size() != chain_nv_ ||
       ( lower.array() > upper.array() ).any() ) {
    return false;
  }
  for ( int i = 0; i < chain_nv_; ++i ) {
    if ( chain_joint_is_continuous_[i] ) {
      continue;
    }
    joint_lower_limits_( i ) = lower( i );
    joint_upper_limits_( i ) = upper( i );
    model_->lowerPositionLimit( chain_q_indices_[i] ) = lower( i );
    model_->upperPositionLimit( chain_q_indices_[i] ) = upper( i );
  }
  updateWrappableFlags();
  return true;
}

void PinocchioModel::updateWrappableFlags()
{
  // A revolute joint spanning a full turn wraps like a continuous one
  constexpr double kTwoPi = 2.0 * M_PI;
  constexpr double kWrapTolerance = 0.01;
  joint_is_wrappable_.resize( chain_nv_ );
  for ( int i = 0; i < chain_nv_; ++i ) {
    joint_is_wrappable_[i] =
        chain_joint_is_continuous_[i] ||
        std::abs( joint_upper_limits_( i ) - joint_lower_limits_( i ) - kTwoPi ) < kWrapTolerance;
  }
}

bool PinocchioModel::extractChainJoints( const std::string &base_frame, const std::string &tip_frame,
                                         const std::vector<std::string> &joint_names )
{
  chain_joint_indices_.clear();
  chain_q_indices_.clear();
  chain_v_indices_.clear();
  chain_joint_is_continuous_.clear();
  joint_names_.clear();

  auto is_continuous_joint = [this]( JointIndex joint_idx ) {
    const auto &joint = model_->joints[joint_idx];
    return joint.nq() == 2 && joint.nv() == 1;
  };

  if ( !joint_names.empty() ) {
    for ( const auto &joint_name : joint_names ) {
      if ( !model_->existJointName( joint_name ) ) {
        std::cerr << "[halley_ik] Joint '" << joint_name << "' not found" << std::endl;
        return false;
      }
      JointIndex joint_idx = model_->getJointId( joint_name );
      if ( joint_idx == 0 ) {
        continue;
      }

      const auto &joint = model_->joints[joint_idx];
      chain_joint_indices_.push_back( joint_idx );
      chain_q_indices_.push_back( joint.idx_q() );
      chain_v_indices_.push_back( joint.idx_v() );
      chain_joint_is_continuous_.push_back( is_continuous_joint( joint_idx ) );
      joint_names_.push_back( joint_name );
    }
  } else {
    JointIndex tip_joint = model_->frames[tip_frame_id_].parentJoint;
    JointIndex base_joint = model_->frames[base_frame_id_].parentJoint;
    JointIndex current_joint = tip_joint;
    std::vector<JointIndex> reverse_chain;

    while ( current_joint != base_joint && current_joint != 0 ) {
      if ( model_->joints[current_joint].nv() > 0 ) {
        reverse_chain.push_back( current_joint );
      }
      current_joint = model_->parents[current_joint];
    }

    for ( auto it = reverse_chain.rbegin(); it != reverse_chain.rend(); ++it ) {
      JointIndex joint_idx = *it;
      const auto &joint = model_->joints[joint_idx];
      chain_joint_indices_.push_back( joint_idx );
      chain_q_indices_.push_back( joint.idx_q() );
      chain_v_indices_.push_back( joint.idx_v() );
      chain_joint_is_continuous_.push_back( is_continuous_joint( joint_idx ) );
      joint_names_.push_back( model_->names[joint_idx] );
    }
  }

  if ( chain_joint_indices_.empty() ) {
    std::cerr << "[halley_ik] No movable joints found between base and tip" << std::endl;
    return false;
  }

  chain_nv_ = static_cast<int>( chain_joint_indices_.size() );

  return true;
}

PinocchioModel::Workspace &PinocchioModel::workspace() const
{
  // One-entry cache per thread. A thread alternating between models takes the mutex path.
  thread_local std::uint64_t tl_instance_id = 0;
  thread_local Workspace *tl_workspace = nullptr;
  if ( tl_instance_id == instance_id_ ) {
    return *tl_workspace;
  }

  std::lock_guard<std::mutex> lock( workspace_mutex_ );
  auto &ws = workspaces_[std::this_thread::get_id()];
  if ( !ws ) {
    ws = std::make_unique<Workspace>( *model_, q_full_template_ );
  }
  tl_instance_id = instance_id_;
  tl_workspace = ws.get();
  return *ws;
}

void PinocchioModel::setFullConfig( const Eigen::VectorXd &q_full )
{
  q_full_template_ = q_full;
  std::lock_guard<std::mutex> lock( workspace_mutex_ );
  for ( auto &entry : workspaces_ ) { entry.second->q_full = q_full; }
}

PinocchioModel::JointSlot PinocchioModel::jointSlot( const std::string &joint_name ) const
{
  if ( !model_->existJointName( joint_name ) ) {
    return {};
  }
  const JointIndex jid = model_->getJointId( joint_name );
  if ( model_->nqs[jid] == 1 ) {
    return { model_->idx_qs[jid], false };
  }
  if ( model_->nqs[jid] == 2 && model_->nvs[jid] == 1 ) {
    return { model_->idx_qs[jid], true };
  }
  return {};
}

void PinocchioModel::setJointPositions( const std::vector<JointSlot> &slots,
                                        const Eigen::VectorXd &positions )
{
  auto write = [&]( Eigen::VectorXd &q ) {
    for ( size_t i = 0; i < slots.size(); ++i ) {
      const JointSlot &s = slots[i];
      if ( s.q_index < 0 ) {
        continue;
      }
      if ( s.continuous ) {
        q( s.q_index ) = std::cos( positions( i ) );
        q( s.q_index + 1 ) = std::sin( positions( i ) );
      } else {
        q( s.q_index ) = positions( i );
      }
    }
  };
  write( q_full_template_ );
  std::lock_guard<std::mutex> lock( workspace_mutex_ );
  for ( auto &entry : workspaces_ ) { write( entry.second->q_full ); }
}

void PinocchioModel::computeGravity( const Eigen::VectorXd &angles, Eigen::VectorXd &tau,
                                     Eigen::MatrixXd &dtau_dq ) const
{
  anglesToFullConfig( angles );
  Workspace &ws = workspace();
  pinocchio::computeGeneralizedGravity( *model_, ws.data, ws.q_full );
  pinocchio::computeGeneralizedGravityDerivatives( *model_, ws.data, ws.q_full, ws.dtau_full );
  tau.resize( chain_nv_ );
  dtau_dq.resize( chain_nv_, chain_nv_ );
  for ( int r = 0; r < chain_nv_; ++r ) {
    tau( r ) = ws.data.g( chain_v_indices_[r] );
    for ( int c = 0; c < chain_nv_; ++c ) {
      dtau_dq( r, c ) = ws.dtau_full( chain_v_indices_[r], chain_v_indices_[c] );
    }
  }
}

void PinocchioModel::computeJointJacobians( const Eigen::VectorXd &angles ) const
{
  anglesToFullConfig( angles );
  Workspace &ws = workspace();
  pinocchio::computeJointJacobians( *model_, ws.data, ws.q_full );
}

void PinocchioModel::anglesToFullConfig( const Eigen::VectorXd &angles ) const
{
  Eigen::VectorXd &q_full = workspace().q_full;
  for ( size_t i = 0; i < chain_joint_indices_.size(); ++i ) {
    int q_idx = chain_q_indices_[i];
    if ( chain_joint_is_continuous_[i] ) {
      // A local copy lets the compiler fuse cos and sin into one sincos, angles may alias q_full
      const double angle = angles( i );
      q_full( q_idx ) = std::cos( angle );
      q_full( q_idx + 1 ) = std::sin( angle );
    } else {
      q_full( q_idx ) = angles( i );
    }
  }
}

Eigen::VectorXd PinocchioModel::chainToFullConfig( const Eigen::VectorXd &angles ) const
{
  anglesToFullConfig( angles );
  return workspace().q_full;
}

Eigen::Isometry3d PinocchioModel::tipPoseInBase( Data &data ) const
{
  pinocchio::updateFramePlacement( *model_, data, tip_frame_id_ );
  SE3 bMf = data.oMf[tip_frame_id_];
  if ( base_frame_id_ != 0 ) {
    pinocchio::updateFramePlacement( *model_, data, base_frame_id_ );
    bMf = data.oMf[base_frame_id_].actInv( bMf );
  }
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() = bMf.rotation();
  pose.translation() = bMf.translation();
  return pose;
}

Eigen::Isometry3d PinocchioModel::forwardKinematics( const Eigen::VectorXd &angles ) const
{
  if ( !initialized_ ) {
    throw std::runtime_error( "[halley_ik] Model not initialized" );
  }

  anglesToFullConfig( angles );
  Workspace &ws = workspace();
  pinocchio::forwardKinematics( *model_, ws.data, ws.q_full );
  return tipPoseInBase( ws.data );
}

Eigen::MatrixXd PinocchioModel::computeJacobian( const Eigen::VectorXd &angles ) const
{
  Eigen::Isometry3d pose;
  Eigen::MatrixXd jacobian;
  computeKinematics( angles, pose, jacobian );
  return jacobian;
}

void PinocchioModel::computeKinematics( const Eigen::VectorXd &angles, Eigen::Isometry3d &pose,
                                        Eigen::MatrixXd &jacobian ) const
{
  if ( !initialized_ ) {
    throw std::runtime_error( "[halley_ik] Model not initialized" );
  }

  anglesToFullConfig( angles );
  Workspace &ws = workspace();
  Data &data = ws.data;

  pinocchio::computeJointJacobians( *model_, data, ws.q_full );
  pose = tipPoseInBase( data );

  ws.J_full.setZero();
  pinocchio::getFrameJacobian( *model_, data, tip_frame_id_, pinocchio::LOCAL_WORLD_ALIGNED,
                               ws.J_full );

  if ( jacobian.rows() != 6 || jacobian.cols() != chain_nv_ ) {
    jacobian.resize( 6, chain_nv_ );
  }
  for ( size_t i = 0; i < chain_v_indices_.size(); ++i ) {
    jacobian.col( i ) = ws.J_full.col( chain_v_indices_[i] );
  }
  rotateToBaseFrame( data, jacobian );
}

void PinocchioModel::rotateToBaseFrame( const Data &data, Eigen::MatrixXd &jacobian ) const
{
  // The pose is relative to the base frame, LOCAL_WORLD_ALIGNED axes are the root's
  if ( base_frame_id_ == 0 ) {
    return;
  }
  const Eigen::Matrix3d R_t = data.oMf[base_frame_id_].rotation().transpose();
  // Column by column, a block product would evaluate into a heap temporary
  for ( Eigen::Index c = 0; c < jacobian.cols(); ++c ) {
    const Eigen::Vector3d linear = R_t * jacobian.col( c ).head<3>();
    const Eigen::Vector3d angular = R_t * jacobian.col( c ).tail<3>();
    jacobian.col( c ).head<3>() = linear;
    jacobian.col( c ).tail<3>() = angular;
  }
}

} // namespace halley_ik
