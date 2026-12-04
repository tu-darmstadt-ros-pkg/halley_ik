/**
 * @file damped_least_squares.hpp
 * @brief Damped least squares with J^+ = J^T (J J^T + lambda^2 I)^-1, weighted DLS and nullspace projection
 */

#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

namespace halley_ik
{

/// LLT of A*, retried with 1e-6 added to the diagonal when A* is not positive definite
struct LLTCache {
  Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt;

  void compute( const Eigen::Matrix<double, 6, 6> &A_star )
  {
    llt.compute( A_star );
    if ( llt.info() != Eigen::Success ) {
      Eigen::Matrix<double, 6, 6> A_star_reg = A_star;
      A_star_reg.diagonal().array() += 1e-6;
      llt.compute( A_star_reg );
    }
  }
};

template<int DOF = Eigen::Dynamic>
inline Eigen::Matrix<double, 6, 6> computeAStar( const Eigen::Matrix<double, 6, DOF> &J,
                                                 double lambda_squared )
{
  Eigen::Matrix<double, 6, 6> A_star = J * J.transpose();
  if ( lambda_squared > 0.0 ) {
    A_star.diagonal().array() += lambda_squared;
  }
  return A_star;
}

/// As dampedLeastSquares, keeps the factorization for projectToNullspaceCompensated
template<int DOF = Eigen::Dynamic>
void dampedLeastSquaresWithCache( const Eigen::Matrix<double, 6, DOF> &J,
                                  const Eigen::Vector<double, 6> &b, double lambda_squared,
                                  Eigen::Matrix<double, DOF, 1> &x, LLTCache &cache )
{
  cache.compute( computeAStar<DOF>( J, lambda_squared ) );
  x = J.transpose() * cache.llt.solve( b );
}

/// Solve damped least squares: x = J^+ * b
template<int DOF = Eigen::Dynamic>
void dampedLeastSquares( const Eigen::Matrix<double, 6, DOF> &J, const Eigen::Vector<double, 6> &b,
                         double lambda_squared, Eigen::Matrix<double, DOF, 1> &x )
{
  LLTCache cache;
  dampedLeastSquaresWithCache<DOF>( J, b, lambda_squared, x, cache );
}

namespace detail
{

/// SVD of J, returns the number of leading singular values above sv_threshold
template<int DOF>
int computeSVDRank( const Eigen::Matrix<double, 6, DOF> &J, double sv_threshold,
                    Eigen::JacobiSVD<Eigen::Matrix<double, 6, DOF>> &svd )
{
  svd.compute( J, Eigen::ComputeThinU | Eigen::ComputeFullV );
  const auto &sv = svd.singularValues();
  int rank = 0;
  while ( rank < sv.size() && sv( rank ) > sv_threshold ) { ++rank; }
  return rank;
}

} // namespace detail

/// Project gradient into exact nullspace via SVD: dq_null = V2 * V2^T * grad
template<int DOF = Eigen::Dynamic>
void projectToNullspaceSVD( const Eigen::Matrix<double, 6, DOF> &J,
                            const Eigen::Matrix<double, DOF, 1> &grad,
                            Eigen::Matrix<double, DOF, 1> &dq_null, double sv_threshold = 1e-6 )
{
  const int dof = J.cols();
  Eigen::JacobiSVD<Eigen::Matrix<double, 6, DOF>> svd;
  const int rank = detail::computeSVDRank<DOF>( J, sv_threshold, svd );
  if ( rank >= dof ) {
    dq_null.setZero( dof );
    return;
  }
  auto V2 = svd.matrixV().rightCols( dof - rank );
  dq_null = V2 * ( V2.transpose() * grad );
}

/// projectToNullspaceSVD that also writes the first nullspace basis vector to null_basis
/// @return Number of nullspace dimensions, 0 at full rank
template<int DOF = Eigen::Dynamic>
int projectAndExtractNullspaceSVD( const Eigen::Matrix<double, 6, DOF> &J,
                                   const Eigen::Matrix<double, DOF, 1> &grad,
                                   Eigen::Matrix<double, DOF, 1> &dq_null,
                                   Eigen::Matrix<double, DOF, 1> &null_basis,
                                   double sv_threshold = 1e-6 )
{
  const int dof = J.cols();
  Eigen::JacobiSVD<Eigen::Matrix<double, 6, DOF>> svd;
  const int rank = detail::computeSVDRank<DOF>( J, sv_threshold, svd );
  if ( rank >= dof ) {
    dq_null.setZero( dof );
    null_basis.setZero( dof );
    return 0;
  }
  const auto &V = svd.matrixV();
  auto V2 = V.rightCols( dof - rank );
  dq_null = V2 * ( V2.transpose() * grad );
  null_basis = V.col( rank );
  return dof - rank;
}

/// Project gradient into nullspace with iterative leakage compensation
template<int DOF = Eigen::Dynamic>
void projectToNullspaceCompensated( const Eigen::Matrix<double, 6, DOF> &J,
                                    const Eigen::Matrix<double, DOF, 1> &grad, const LLTCache &cache,
                                    Eigen::Matrix<double, DOF, 1> &dq_null, int num_iterations = 2 )
{
  Eigen::Vector<double, 6> J_grad = J * grad;
  dq_null = grad - J.transpose() * cache.llt.solve( J_grad );

  for ( int i = 0; i < num_iterations; ++i ) {
    Eigen::Vector<double, 6> leak = J * dq_null;
    Eigen::Matrix<double, DOF, 1> correction = J.transpose() * cache.llt.solve( leak );
    dq_null -= correction;
  }
}

/// Solve weighted damped least squares: x = W^{-1} J^T (J W^{-1} J^T + lambda^2 I)^{-1} b
template<int DOF = Eigen::Dynamic>
void weightedDampedLeastSquares( const Eigen::Matrix<double, 6, DOF> &J,
                                 const Eigen::Vector<double, 6> &b,
                                 const Eigen::Matrix<double, DOF, 1> &w, double lambda_squared,
                                 Eigen::Matrix<double, DOF, 1> &x )
{
  Eigen::Matrix<double, DOF, 1> w_inv = w.cwiseInverse();

  Eigen::Matrix<double, 6, DOF> J_W_inv = J;
  for ( int j = 0; j < J.cols(); ++j ) { J_W_inv.col( j ) *= w_inv( j ); }

  Eigen::Matrix<double, 6, 6> A_star = J_W_inv * J.transpose();
  if ( lambda_squared > 0.0 ) {
    A_star.diagonal().array() += lambda_squared;
  }

  LLTCache cache;
  cache.compute( A_star );
  x = w_inv.asDiagonal() * ( J.transpose() * cache.llt.solve( b ) );
}

} // namespace halley_ik
