/**
 * @file joint_limit_weights.hpp
 * @brief Directional joint limit avoidance weights (Chan & Dubey 1995)
 */

#pragma once

#include <pinocchio/fwd.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include <Eigen/Core>

namespace halley_ik
{

/// Caps the weight because the gradient diverges at the limits
constexpr double kMaxJointLimitWeight = 1000.0;

constexpr double kJointLimitWeightEpsilon = 1e-8;

/// Compute dH/dq for a single joint (Chan & Dubey 1995)
///
/// H(q) = (q_max - q_min)^2 / (4 * (q_max - q) * (q - q_min))
/// dH/dq = (q_max - q_min)^2 * (2q - q_max - q_min) / (4 * (q_max - q)^2 * (q - q_min)^2)
inline double computeJointLimitGradient( double q, double q_min, double q_max )
{
  const double range = q_max - q_min;
  const double dist_to_max = std::max( q_max - q, kJointLimitWeightEpsilon );
  const double dist_to_min = std::max( q - q_min, kJointLimitWeightEpsilon );
  const double center_offset = 2.0 * q - q_max - q_min;

  const double numerator = range * range * center_offset;
  const double denominator = 4.0 * dist_to_max * dist_to_max * dist_to_min * dist_to_min;

  return numerator / denominator;
}

/// w = 1 + |dH/dq| for motion toward a limit (dq * dH/dq > 0), otherwise w = 1
inline double computeDirectionalJointLimitWeight( double q, double q_min, double q_max, double dq )
{
  const double grad = computeJointLimitGradient( q, q_min, q_max );
  if ( dq * grad > 0.0 ) {
    return std::min( 1.0 + std::abs( grad ), kMaxJointLimitWeight );
  }
  return 1.0;
}

/// Diagonal weights for all joints, continuous joints always get 1
template<int DOF = Eigen::Dynamic>
void computeDirectionalJointLimitWeights( const Eigen::Matrix<double, DOF, 1> &q,
                                          const Eigen::Matrix<double, DOF, 1> &dq,
                                          const Eigen::VectorXd &q_lower,
                                          const Eigen::VectorXd &q_upper,
                                          const std::vector<bool> &continuous_flags,
                                          Eigen::Matrix<double, DOF, 1> &w )
{
  const int dof = q.size();
  if constexpr ( DOF == Eigen::Dynamic ) {
    w.resize( dof );
  }

  for ( int i = 0; i < dof; ++i ) {
    if ( i < static_cast<int>( continuous_flags.size() ) && continuous_flags[i] ) {
      w( i ) = 1.0;
    } else {
      w( i ) = computeDirectionalJointLimitWeight( q( i ), q_lower( i ), q_upper( i ), dq( i ) );
    }
  }
}

} // namespace halley_ik
