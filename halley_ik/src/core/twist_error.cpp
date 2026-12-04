#include "halley_ik/core/twist_error.hpp"

#include <cmath>

namespace halley_ik
{

namespace
{

constexpr double EPSILON = 1e-14;
constexpr double NEAR_PI_TRACE_THRESHOLD = -0.99;
constexpr double SMALL_ANGLE_EPS_THRESHOLD = 1e-10;
constexpr double SMALL_ANGLE_APPROX_THRESHOLD = 1e-3;

Eigen::Vector3d computeAxisAngleError( const Eigen::Matrix3d &Re )
{
  const double trace = Re.trace();
  Eigen::Vector3d eps;
  eps << Re( 2, 1 ) - Re( 1, 2 ), Re( 0, 2 ) - Re( 2, 0 ), Re( 1, 0 ) - Re( 0, 1 );
  const double eps_norm = eps.norm();

  if ( trace > NEAR_PI_TRACE_THRESHOLD || eps_norm > SMALL_ANGLE_EPS_THRESHOLD ) {
    if ( eps_norm < SMALL_ANGLE_APPROX_THRESHOLD ) {
      return ( 0.75 - trace / 12.0 ) * eps;
    }
    return ( std::atan2( eps_norm, trace - 1.0 ) / eps_norm ) * eps;
  }

  return ( M_PI / 2.0 ) * ( Re.diagonal().array() + 1.0 ).matrix();
}

} // namespace

Eigen::Vector<double, 6> computeTwistError( const Eigen::Isometry3d &T_target,
                                            const Eigen::Isometry3d &T_current )
{
  Eigen::Vector<double, 6> e;
  e.head<3>() = T_target.translation() - T_current.translation();
  Eigen::Matrix3d Re = T_target.rotation() * T_current.rotation().transpose();
  e.tail<3>() = computeAxisAngleError( Re );
  return e;
}

void clampTwistError( Eigen::Vector<double, 6> &error, double max_linear, double max_angular )
{
  double linear_norm = error.head<3>().norm();
  if ( linear_norm > max_linear && linear_norm > EPSILON ) {
    error.head<3>() *= max_linear / linear_norm;
  }
  double angular_norm = error.tail<3>().norm();
  if ( angular_norm > max_angular && angular_norm > EPSILON ) {
    error.tail<3>() *= max_angular / angular_norm;
  }
}

} // namespace halley_ik
