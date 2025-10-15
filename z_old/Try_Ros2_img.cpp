#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <filesystem>

int main(int argc, char * argv[])
{
  cv::Mat image=cv::imread("/mnt/disk512/Mynteye/runs/carton/train/F1_curve.png", cv::IMREAD_COLOR);
  if (image.empty()) {
    std::cerr << "无法读取图片: "<< std::endl;
    return 1;
  }

  double publish_rate = 10; // 默认1Hz
  
  
  // 初始化ROS2
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("simple_image_publisher");
  auto publisher = node->create_publisher<sensor_msgs::msg::CompressedImage>("/Mynteye/detect_img", 10);
  
  RCLCPP_INFO(node->get_logger(), "开始发布图片 [%dx%d], 频率: %.1f Hz", 
              image.cols, image.rows, publish_rate);
      /*        
  // 准备图像消息
  auto msg = cv_bridge::CvImage(
    std_msgs::msg::Header(), "bgr8", image).toImageMsg();
  msg->header.frame_id = "camera_frame";*/
  while (rclcpp::ok()) {
  // 压缩为JPEG格式（质量参数可调，80是平衡点）
    std::vector<uint8_t> jpeg_buffer;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 80};
    cv::imencode(".jpg", image, jpeg_buffer, params);
    
    // 发布压缩图像
    auto msg = std::make_unique<sensor_msgs::msg::CompressedImage>();
    msg->header.stamp = rclcpp::Clock().now();  // 设置时间戳
    msg->header.frame_id = "camera_frame";
    msg->format = "jpeg";
    msg->data = jpeg_buffer;

  rclcpp::WallRate loop_rate(publish_rate);
  
  // 主发布循环
  
    // 更新时间戳
    msg->header.stamp = node->now();
    

    publisher->publish(std::move(msg));
    
    
    
    
    // 打印消息（可选，避免过于频繁）
    static int count = 0;
    if (count++ % 10 == 0) {
      RCLCPP_INFO(node->get_logger(), "发布图片 #%d", count);
    }
    
    // 处理回调并等待
    rclcpp::spin_some(node);
    loop_rate.sleep();
  }

  rclcpp::shutdown();

  return 0;
}
