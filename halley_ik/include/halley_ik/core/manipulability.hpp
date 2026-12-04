/**
 * @file manipulability.hpp
 * @brief Yoshikawa manipulability w = sqrt(det(J*J^T)) and its log gradient
 */

#pragma once

#include <pinocchio/fwd.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <utility>

namespace halley_ik
{

inline double computeManipulability( const Eigen::MatrixXd &J )
{
  if ( J.rows() == 6 ) {
    // Fixed size, so the per-cycle call does not allocate
    const Eigen::Matrix<double, 6, 6> JJT = J * J.transpose();
    return std::sqrt( std::max( 0.0, JJT.determinant() ) );
  }
  Eigen::MatrixXd JJT = J * J.transpose();
  return std::sqrt( std::max( 0.0, JJT.determinant() ) );
}

/// Gradient of log(w) w.r.t. the chain angles, zero near singularities.
/// damping adds damping^2 to the diagonal of J J^T before the solve.
template<int DOF = Eigen::Dynamic>
void computeLogManipulabilityGradient( const Eigen::Matrix<double, 6, DOF> &J,
                                       Eigen::Matrix<double, DOF, 1> &grad,
                                       double *manipulability = nullptr, double damping = 0.0 )
{
  const int dof = J.cols();
  if constexpr ( DOF == Eigen::Dynamic ) {
    grad.resize( dof );
  }
  grad.setZero();

  Eigen::Matrix<double, 6, 6> A = J * J.transpose();
  double w = std::sqrt( std::max( 0.0, A.determinant() ) );
  if ( manipulability ) {
    *manipulability = w;
  }

  constexpr double epsilon = 1e-10;
  if ( w < epsilon ) {
    return;
  }

  if ( damping > 0.0 ) {
    A.diagonal().array() += damping * damping;
  }

  Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt( A );
  if ( llt.info() != Eigen::Success ) {
    A.diagonal().array() += epsilon;
    llt.compute( A );
    if ( llt.info() != Eigen::Success ) {
      return;
    }
  }

  auto accumulate = [&]( const auto &M ) {
    for ( int i = 0; i < dof; ++i ) {
      Eigen::Vector3d z_i = J.template block<3, 1>( 3, i );
      double trace_sum = 0.0;
      for ( int j = 0; j < dof; ++j ) {
        if ( j >= i ) {
          Eigen::Vector3d dJv_j = z_i.cross( J.template block<3, 1>( 0, j ) );
          trace_sum += M.template block<3, 1>( 0, j ).dot( dJv_j );
          if ( j > i ) {
            Eigen::Vector3d dJw_j = z_i.cross( J.template block<3, 1>( 3, j ) );
            trace_sum += M.template block<3, 1>( 3, j ).dot( dJw_j );
          }
        } else {
          // Joint i moves the tip that the earlier joint j turns it about
          const Eigen::Vector3d z_j = J.template block<3, 1>( 3, j );
          trace_sum +=
              M.template block<3, 1>( 0, j ).dot( z_j.cross( J.template block<3, 1>( 0, i ) ) );
        }
      }
      grad( i ) = trace_sum;
    }
  };

  if constexpr ( DOF == Eigen::Dynamic ) {
    // Inline storage for usual arms, so a per-cycle call does not allocate
    constexpr int kInlineDof = 16;
    if ( dof <= kInlineDof ) {
      const Eigen::Matrix<double, 6, Eigen::Dynamic, 0, 6, kInlineDof> M = llt.solve( J );
      accumulate( M );
      return;
    }
  }
  const Eigen::Matrix<double, 6, DOF> M = llt.solve( J );
  accumulate( M );
}

inline std::pair<Eigen::VectorXd, double> computeLogManipulabilityGradient( const Eigen::MatrixXd &J )
{
  Eigen::VectorXd grad;
  double w;
  computeLogManipulabilityGradient<Eigen::Dynamic>( J, grad, &w );
  return { grad, w };
}

} // namespace halley_ik
