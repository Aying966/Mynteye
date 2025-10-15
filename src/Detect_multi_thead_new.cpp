#include <module.hpp>

#include <Eigen/Eigen>
#include <Eigen/Dense>
#include <thread>
#include <chrono>
#include <iomanip>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/timer.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>

#include <array>
#include <algorithm>

#include <GeographicLib/Geocentric.hpp>

#include <mavros/frame_tf.hpp>
#include <mavros_msgs/msg/state.hpp>

#include <mavros_msgs/msg/position_target.hpp>
#include <sensor_msgs/msg/battery_state.hpp>

#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/u_int32.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_msgs/msg/string.hpp> 
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/point.hpp> 
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>


#include <prometheus_msgs/msg/uav_state.hpp>
#include <prometheus_msgs/msg/target.hpp>
#include <prometheus_msgs/msg/target_array.hpp>
#include <prometheus_msgs/msg/text_info.hpp>
#include <prometheus_msgs/msg/offset_pose.hpp>
#include <prometheus_msgs/msg/gps_data.hpp>
#include <prometheus_msgs/msg/linktrack_nodeframe2.hpp>
#include <prometheus_msgs/msg/linktrack_node2.hpp>
#include <prometheus_msgs/msg/param_settings.hpp>
#include <opencv2/opencv.hpp>
#define PI 3.1415926535

using namespace Eigen;

// 线程安全队列
#include <queue>
#include <mutex>
#include <condition_variable>

