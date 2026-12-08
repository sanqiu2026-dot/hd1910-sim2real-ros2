cmake_minimum_required(VERSION 3.8)
project(duck_policy_hil_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

set(ORT_ROOT "$ENV{HOME}/onnxruntime")

add_executable(policy_hil_node src/policy_hil_node.cpp)
ament_target_dependencies(policy_hil_node rclcpp std_msgs sensor_msgs)
target_include_directories(policy_hil_node PUBLIC "${ORT_ROOT}/include")
target_link_libraries(policy_hil_node "${ORT_ROOT}/lib/libonnxruntime.so")

set_target_properties(policy_hil_node PROPERTIES
  BUILD_RPATH "${ORT_ROOT}/lib"
  INSTALL_RPATH "${ORT_ROOT}/lib"
)

install(TARGETS policy_hil_node DESTINATION lib/${PROJECT_NAME})
ament_package()
