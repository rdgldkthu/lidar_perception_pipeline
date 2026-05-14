cmake_minimum_required(VERSION 3.20)
project(lidar_perception)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(PCL 1.3 REQUIRED COMPONENTS common io filters segmentation kdtree visualization)
add_definitions(${PCL_DEFINITIONS})

add_executable(lidar_perception src/main.cpp)
target_include_directories(lidar_perception PRIVATE ${PCL_INCLUDE_DIRS})
target_link_libraries(lidar_perception PRIVATE ${PCL_LIBRARIES})
