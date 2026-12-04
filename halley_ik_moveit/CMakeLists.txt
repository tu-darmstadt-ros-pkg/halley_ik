cmake_minimum_required(VERSION 3.16)
project(halley_ik_moveit LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "(GNU|Clang)")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
# moveit_core first: pinocchio's bundled FindBoost sets Boost_USE_DEBUG_RUNTIME,
# which makes MoveIt's later boost_random lookup fail
find_package(moveit_core REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tinyxml2_vendor REQUIRED)
find_package(TinyXML2 REQUIRED)
find_package(urdf REQUIRED)
find_package(halley_ik REQUIRED)

add_library(halley_ik_moveit_plugins SHARED src/halley_ik_plugin.cpp)
target_include_directories(
  halley_ik_moveit_plugins
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
target_link_libraries(
  halley_ik_moveit_plugins
  PUBLIC
    moveit_core::moveit_robot_model
    moveit_core::moveit_robot_state
    moveit_core::moveit_kinematics_base
    ${moveit_msgs_TARGETS}
    rclcpp::rclcpp
    halley_ik::halley_ik
)
target_link_libraries(
  halley_ik_moveit_plugins
  PRIVATE pluginlib::pluginlib tf2_eigen::tf2_eigen tinyxml2::tinyxml2 urdf::urdf
)

pluginlib_export_plugin_description_file(moveit_core halley_ik_moveit_plugins.xml)

install(
  TARGETS halley_ik_moveit_plugins
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_index_cpp REQUIRED)
  find_package(random_numbers REQUIRED)
  find_package(srdfdom REQUIRED)

  ament_add_gtest(test_moveit_plugin test/test_moveit_plugin.cpp TIMEOUT 300)
  target_link_libraries(
    test_moveit_plugin
    moveit_core::moveit_robot_model
    moveit_core::moveit_robot_state
    moveit_core::moveit_kinematics_base
    pluginlib::pluginlib
    rclcpp::rclcpp
    tf2_eigen::tf2_eigen
    ament_index_cpp::ament_index_cpp
    random_numbers::random_numbers
    srdfdom::srdfdom
    urdf::urdf
  )

  find_package(moveit_ros_planning REQUIRED)
  ament_add_gtest(test_moveit_integration test/test_moveit_integration.cpp TIMEOUT 300)
  target_link_libraries(
    test_moveit_integration
    moveit_core::moveit_constraint_samplers
    moveit_core::moveit_kinematic_constraints
    moveit_core::moveit_planning_scene
    moveit_core::moveit_robot_state
    moveit_ros_planning::moveit_kinematics_plugin_loader
    moveit_ros_planning::moveit_robot_model_loader
    rclcpp::rclcpp
    tf2_eigen::tf2_eigen
    ament_index_cpp::ament_index_cpp
  )
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(moveit_core moveit_msgs rclcpp halley_ik)
ament_package()
