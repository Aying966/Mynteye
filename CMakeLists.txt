cmake_minimum_required(VERSION 3.5)
project(My_mynt2)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    add_compile_options(-march=armv8-a)
endif()

# 添加onnxruntime库路径
# link_directories(/home/bsa/environments/onnxruntime/build/Linux/Release)
# link_directories(/home/bsa/environments/onnxruntime/build/Linux/RelWithDebInfo)
# include_directories(/home/bsa//environments/onnxruntime/onnxruntime/core/providers/cuda)
# include_directories(/home/bsa//environments/onnxruntime/include/onnxruntime/core/session/)
# include_directories(/usr/local/include/onnxruntime)
# include_directories(/usr/local/include/onnxruntime/core/session)



# 添加opencv库路径
include_directories(/usr/local/include/opencv4/opencv2/)
include_directories(/usr/local/include/opencv4/)

# 添加mynteye库路径
include_directories(/usr/local/include/mynteyed/)

link_directories(/usr/local/lib)

## 查找MYNT EYE SDK
get_filename_component(SDK_DIR "${PROJECT_SOURCE_DIR}/../../../.." ABSOLUTE)
LIST(APPEND CMAKE_PREFIX_PATH ${SDK_DIR}/_install/lib/cmake)
find_package(mynteyed REQUIRED)
message(STATUS "Found mynteye: ${mynteye_VERSION}")

set(MYNT_SAMPLES_DIR /home/bsa/environments/MYNT-EYE-D-SDK/samples/src)
set(MYNT_SDK_INCLUDE_DIR /home/bsa/environments/MYNT-EYE-D-SDK/include/)


set(ONNXRUNTIME_HOME /home/bsa/environments/onnxruntime)
include_directories(${ONNXRUNTIME_HOME}/include)
include_directories(${ONNXRUNTIME_HOME}/include/onnxruntime/core/session)
link_directories(${ONNXRUNTIME_HOME}/lib)

# set(ONNX /home/bsa/environments/onnxruntime/)
# set(ONNX_MORE1 /usr/local/include/onnxruntime/core/session/)
# set(ONNX_MORE2 /home/bsa/environments/onnxruntime/build/Linux/RelWithDebInfo)


find_package(  COMPONENTS
    core
    imgproc
    imgcodecs
    highgui
    dnn
    cudaimgproc  # 关键组件
    cudaarithm   # 通常需要
    cudawarping  # 包含 resize 实现
)
find_package(OpenCV REQUIRED)
message(STATUS "Found OpenCV: ${OpenCV_VERSION}")
# 检查OpenCV库
if(OpenCV_FOUND)
    message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")
    
    # 检查并移除可能缺失的模块
    set(OPENCV_LIBS_TO_USE ${OpenCV_LIBS})
    if(NOT TARGET opencv_hdf)
        list(REMOVE_ITEM OPENCV_LIBS_TO_USE opencv_hdf)
        message(STATUS "Removed opencv_hdf from link libraries (not found)")
    endif()
    if(NOT TARGET opencv_viz)
        list(REMOVE_ITEM OPENCV_LIBS_TO_USE opencv_viz)
        message(STATUS "Removed opencv_viz from link libraries (not found)")
    endif()
    
    # 验证 CUDA 支持
    if(OpenCV_CUDA_VERSION)
        message(STATUS "OpenCV CUDA support: YES (CUDA ${OpenCV_CUDA_VERSION})")
    else()
        message(WARNING "OpenCV compiled without CUDA support! Performance will be degraded")
    endif()
endif()

include_directories(${OpenCV_INCLUDE_DIRS})

# 查找其他依赖
set(OpenCV_DIR "/usr/local/lib/cmake/opencv4") # 指向你的OpenCVConfig.cmake所在目录
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)

include_directories(${EIGEN3_INCLUDE_DIRS})

# 查找依赖包
# find_package(ament_cmake REQUIRED)
# find_package(rclcpp REQUIRED)
# find_package(sensor_msgs REQUIRED)
# find_package(cv_bridge REQUIRED)
# find_package(image_transport REQUIRED)


# find_package(std_msgs REQUIRED)
# find_package(std_srvs REQUIRED)
# find_package(nav_msgs REQUIRED)
# find_package(mavros REQUIRED)
# find_package(mavros_msgs REQUIRED)
# find_package(prometheus_msgs REQUIRED)
# find_package(Eigen3 REQUIRED)

include_directories(
  include/ 
  /usr/local/include/opencv4/
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${mynteyed_INCLUDE_DIRS}
  ${MYNT_SDK_INCLUDE_DIR}
  ${MYNT_SAMPLES_DIR}
  ${EIGEN3_INCLUDE_DIRS}
  #${tf2_geometry_msgs_INCLUDE_DIRS}
  #${mavros_msgs_INCLUDE_DIRS}
  #${mavros_INCLUDE_DIRS}
  #${GEOGRAPHICLIB_INCLUDE_DIR}
)

add_executable(get_img test/get_img.cpp)
# target_link_libraries(get_img
#   ${OpenCV_LIBRARIES}
#   ${PCL_LIBRARIES}
#   ${mynteyed_LIBRARIES}  # 使用SDK提供的库列表
#   mynteye_depth           # 显式链接深度库，与官方保持一致
# )
target_link_libraries(get_img
  opencv_core
  opencv_imgproc
  opencv_imgcodecs
  opencv_highgui
  # ... 其他你明确需要的模块，如 opencv_videoio, opencv_calib3d
  ${PCL_LIBRARIES}
  ${mynteyed_LIBRARIES}
  mynteye_depth
)

add_executable(Detect_test_cam test/Detect_test_cam.cpp src/module.cpp)
target_link_libraries(Detect_test_cam
  ${OpenCV_LIBRARIES}
  ${PCL_LIBRARIES}
  ${mynteyed_LIBRARIES}  # 使用SDK提供的库列表
  mynteye_depth           # 显式链接深度库，与官方保持一致
  onnxruntime
)

# add_executable(Detect src/Detect.cpp)
# target_link_libraries(Detect
#   ${OpenCV_LIBRARIES}
#   ${PCL_LIBRARIES}
#   ${mynteyed_LIBRARIES}  # 使用SDK提供的库列表
#   mynteye_depth           # 显式链接深度库，与官方保持一致
#   onnxruntime


# add_executable(Detect3 src/Detect3.cpp src/module.cpp)
# ament_target_dependencies(Detect3 
#   OpenCV
#   rclcpp 
#   mavros_msgs
#   mavros
#   nav_msgs
#   prometheus_msgs
# )

# target_link_libraries(Detect3
# ${OpenCV_LIBS}  # 使用自动检测的全部 OpenCV 库
#   ${OpenCV_LIBRARIES}
#   ${PCL_LIBRARIES}
#   ${mynteyed_LIBRARIES}  # 使用SDK提供的库列表
#   mynteye_depth           # 显式链接深度库，与官方保持一致
#   onnxruntime
#   opencv_cudaimgproc
#   ${rclcpp_LIBRARIES}
#   ${sensor_msgs_LIBRARIES}
#   ${cv_bridge_LIBRARIES}       # 使用变量代替目标名称
#   ${OpenCV_LIBRARIES}
#   ${image_transport_LIBRARIES}
#   ${h264_image_transport_LIBRARIES}
# )


# add_executable(Detect4 src/Detect4.cpp src/module.cpp)
# ament_target_dependencies(Detect4 
#   OpenCV
#   rclcpp 
#   mavros_msgs
#   mavros
#   nav_msgs
#   prometheus_msgs
# )
# target_link_libraries(Detect4
# ${OpenCV_LIBS}  # 使用自动检测的全部 OpenCV 库
#   ${OpenCV_LIBRARIES}
#   ${PCL_LIBRARIES}
#   ${mynteyed_LIBRARIES}  # 使用SDK提供的库列表
#   mynteye_depth           # 显式链接深度库，与官方保持一致
#   onnxruntime
#   opencv_cudaimgproc
#   ${rclcpp_LIBRARIES}
#   ${sensor_msgs_LIBRARIES}
#   ${cv_bridge_LIBRARIES}       # 使用变量代替目标名称
#   ${OpenCV_LIBRARIES}
#   ${image_transport_LIBRARIES}
#   ${h264_image_transport_LIBRARIES}
# ${EIGEN3_LIBRARIES})

# add_executable(Detect5 src/Detect5.cpp src/module.cpp)
# ament_target_dependencies(Detect5 
#   OpenCV
#   rclcpp 
#   mavros_msgs
#   mavros
#   nav_msgs
#   prometheus_msgs
# )
# target_link_libraries(Detect5
# ${OpenCV_LIBS}  # 使用自动检测的全部 OpenCV 库
#   ${OpenCV_LIBRARIES}
#   ${PCL_LIBRARIES}
#   ${mynteyed_LIBRARIES}  # 使用SDK提供的库列表
#   mynteye_depth           # 显式链接深度库，与官方保持一致
#   onnxruntime
#   opencv_cudaimgproc
#   ${rclcpp_LIBRARIES}
#   ${sensor_msgs_LIBRARIES}
#   ${cv_bridge_LIBRARIES}       # 使用变量代替目标名称
#   ${OpenCV_LIBRARIES}
#   ${image_transport_LIBRARIES}
#   ${h264_image_transport_LIBRARIES}
# ${EIGEN3_LIBRARIES})



# add_executable(Detect6 src/Detect6.cpp src/module.cpp)
# ament_target_dependencies(Detect6 
#   OpenCV
#   rclcpp 
#   mavros_msgs
#   mavros
#   nav_msgs
#   prometheus_msgs
# )
# target_link_libraries(Detect6
# ${OpenCV_LIBS}  # 使用自动检测的全部 OpenCV 库
#   ${OpenCV_LIBRARIES}
#   ${PCL_LIBRARIES}
#   ${mynteyed_LIBRARIES}  # 使用SDK提供的库列表
#   mynteye_depth           # 显式链接深度库，与官方保持一致
#   onnxruntime
#   opencv_cudaimgproc
#   ${rclcpp_LIBRARIES}
#   ${sensor_msgs_LIBRARIES}
#   ${cv_bridge_LIBRARIES}       # 使用变量代替目标名称
#   ${OpenCV_LIBRARIES}
#   ${image_transport_LIBRARIES}
#   ${h264_image_transport_LIBRARIES}
# ${EIGEN3_LIBRARIES})


# add_executable(Try_UDP src/Try_UDP.cpp)
# target_link_libraries(Try_UDP ${OpenCV_LIBS})
# target_link_libraries(Try_UDP
# ${OpenCV_LIBS}  # 使用自动检测的全部 OpenCV 库
#   ${OpenCV_LIBRARIES}
#   ${PCL_LIBRARIES}
#   ${mynteyed_LIBRARIES}  # 使用SDK提供的库列表
#   mynteye_depth           # 显式链接深度库，与官方保持一致
#   onnxruntime
#   opencv_cudaimgproc
# )



# # 添加可执行文件
# add_executable(Try_Ros2_img src/Try_Ros2_img.cpp)

# # 包含目录
# target_include_directories(Try_Ros2_img PRIVATE
#   ${OpenCV_INCLUDE_DIRS}
# )

# # 链接库 - 修复后的版本
# target_link_libraries(Try_Ros2_img
#   ${rclcpp_LIBRARIES}
#   ${sensor_msgs_LIBRARIES}
#   ${cv_bridge_LIBRARIES}       # 使用变量代替目标名称
#   ${OpenCV_LIBRARIES}
# )

# # 安装目标
# install(TARGETS Try_Ros2_img
#   DESTINATION lib/${PROJECT_NAME}
# )
  
  
# # 对于 Jetson Xavier，需要显式链接 CUDA 运行时
# find_package(CUDA REQUIRED)
# target_link_libraries(Detect3 ${CUDA_LIBRARIES})


# # 在文件末尾添加
# # install(DIRECTORY launch
# #   DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
# # )


# # cmake_minimum_required(VERSION 3.0)
# # project(mynt_123)

# # # 设置 C++ 标准
# # set(CMAKE_CXX_STANDARD 11)

# # # 查找 MYNT-EYE SDK
# # LIST(APPEND CMAKE_MODULE_PATH "/home/robot/A_ROS2/MYNT-EYE-D-SDK/cmake")
# # LIST(APPEND CMAKE_PREFIX_PATH "/home/robot/A_ROS2/MYNT-EYE-D-SDK/_install/lib/cmake")
# # find_package(mynteyed REQUIRED)
# # message(STATUS "Found mynteye: ${mynteyed_VERSION}")

# # # 查找 OpenCV
# # find_package(OpenCV REQUIRED)
# # message(STATUS "Found OpenCV: ${OpenCV_VERSION}")

# # # 添加可执行文件
# # add_executable(mynt_123 src/mynt_123.cpp)

# # # 链接库
# # target_link_libraries(mynt_123
# #   mynteye_depth
# #   ${OpenCV_LIBS}
# # )

# # # 包含目录
# # target_include_directories(mynt_123 PRIVATE
# #   ${OpenCV_INCLUDE_DIRS}
# #   "/home/robot/A_ROS2/MYNT-EYE-D-SDK/include"
# # )

# # # 设置输出目录
# # set_target_properties(mynt_123 PROPERTIES
# #   RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
# # )
