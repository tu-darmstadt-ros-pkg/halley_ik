/**
 * @file twist_error.hpp
 * @brief SE3 twist error computation for inverse kinematics
 */

#pragma once

#include <pinocchio/fwd.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace halley_ik
{

/// Linear part p_target - p_current, angular part the axis angle of R_target * R_current^T
Eigen::Vector<double, 6> computeTwistError( const Eigen::Isometry3d &T_target,
                                            const Eigen::Isometry3d &T_current );

/// Scales the linear and angular parts down to their norm limits independently
void clampTwistError( Eigen::Vector<double, 6> &error, double max_linear, double max_angular );

} // namespace halley_ik
