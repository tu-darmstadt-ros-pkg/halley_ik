cmake_minimum_required(VERSION 3.16)
project(halley_ik LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
  add_compile_options(-O3 -DNDEBUG)
endif()

find_package(ament_cmake REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(pinocchio REQUIRED)

add_library(
  ${PROJECT_NAME}
  SHARED
  src/core/pinocchio_model.cpp
  src/core/twist_error.cpp
  src/solver/halley_solver.cpp
)

target_include_directories(
  ${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)

target_link_libraries(${PROJECT_NAME} PUBLIC Eigen3::Eigen pinocchio::pinocchio)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
# Kinematic test robots, the halley_ik_moveit tests load them too
install(DIRECTORY test/urdf DESTINATION share/${PROJECT_NAME}/test)

install(
  TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}Targets
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

ament_export_targets(${PROJECT_NAME}Targets HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3 pinocchio)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_pinocchio_model test/test_pinocchio_model.cpp)
  target_link_libraries(test_pinocchio_model ${PROJECT_NAME})

  foreach(test test_joint_limits_performance test_nullspace_steering test_dynamic_limits)
    ament_add_gtest(${test} test/${test}.cpp TIMEOUT 300)
    target_link_libraries(${test} ${PROJECT_NAME})
  endforeach()
endif()

ament_package()
