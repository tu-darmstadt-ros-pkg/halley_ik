#pragma once

#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

#include <Eigen/Core>

inline std::string getUrdfPath( const std::string &robot_name )
{
  return ( std::filesystem::path( __FILE__ ).parent_path() / "urdf" / ( robot_name + ".urdf" ) ).string();
}

inline std::string readUrdfFile( const std::string &path )
{
  std::ifstream file( path );
  if ( !file.is_open() ) {
    throw std::runtime_error( "Cannot open URDF file: " + path );
  }
  std::stringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

inline Eigen::VectorXd randomConfigWithinLimits( const Eigen::VectorXd &lower,
                                                 const Eigen::VectorXd &upper, std::mt19937 &rng )
{
  Eigen::VectorXd q( lower.size() );
  for ( int i = 0; i < lower.size(); ++i ) {
    std::uniform_real_distribution<double> dist( lower( i ), upper( i ) );
    q( i ) = dist( rng );
  }
  return q;
}
