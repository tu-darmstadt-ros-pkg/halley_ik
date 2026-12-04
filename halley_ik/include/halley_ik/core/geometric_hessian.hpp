/**
 * @file geometric_hessian.hpp
 * @brief Product of the geometric Hessian of a serial chain with a joint step
 */

#pragma once

#include <pinocchio/fwd.hpp>

#include <Eigen/Core>

namespace halley_ik
{

/// A = H dq, the change of J along dq. Column k is [W_k x v_k + w_k x V_k ; W_k x w_k] with
/// W_k the sum of dq_i w_i over i <= k and V_k the sum of dq_i v_i over i > k, so O(DOF).
template<int DOF = Eigen::Dynamic>
void computeGeometricHessianProduct( const Eigen::Matrix<double, 6, DOF> &J,
                                     const Eigen::Matrix<double, DOF, 1> &dq,
                                     Eigen::Matrix<double, 6, DOF> &A )
{
  const int dof = J.cols();
  A.resize( 6, dof );
  Eigen::Vector3d w_sum = Eigen::Vector3d::Zero();
  for ( int k = 0; k < dof; ++k ) {
    w_sum += dq( k ) * J.template block<3, 1>( 3, k );
    A.template block<3, 1>( 0, k ) = w_sum.cross( J.template block<3, 1>( 0, k ) );
    A.template block<3, 1>( 3, k ) = w_sum.cross( J.template block<3, 1>( 3, k ) );
  }
  Eigen::Vector3d v_sum = Eigen::Vector3d::Zero();
  for ( int k = dof - 1; k >= 0; --k ) {
    A.template block<3, 1>( 0, k ) += J.template block<3, 1>( 3, k ).cross( v_sum );
    v_sum += dq( k ) * J.template block<3, 1>( 0, k );
  }
}

} // namespace halley_ik
