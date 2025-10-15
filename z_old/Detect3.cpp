#include <module.hpp>
#include <thread>
#include <chrono>
#include <iomanip>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/timer.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include <Eigen/Eigen>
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

#define PI 3.1415926535
// int matchPointsByEpipolar(
//     const cv::Point2f& left_point,
//     const cv::Point2f& right_point1,
//     const cv::Point2f& right_point2,
//     const StreamIntrinsics& intrinsics,
//     const StreamExtrinsics& extrinsics) {
    
//     // 1. 计算基础矩阵F（使用外参中的旋转和平移）
//     cv::Mat R(3, 3, CV_64F);
//     for (int i = 0; i < 9; ++i) 
//         R.at<double>(i/3, i%3) = extrinsics.rotation[i];
//     cv::Mat t(3, 1, CV_64F);
//     for (int i = 0; i < 3; ++i) 
//         t.at<double>(i) = extrinsics.translation[i];
    
    
//     // 本质矩阵 E = [t]_x * R
//     cv::Mat E = cv::Mat::zeros(3, 3, CV_64F);
//     cv::Mat t_cross = (cv::Mat_<double>(3,3) << 
//         0, -t.at<double>(2), t.at<double>(1),
//         t.at<double>(2), 0, -t.at<double>(0),
//         -t.at<double>(1), t.at<double>(0), 0);
//     E = t_cross * R;
    
//     // 基础矩阵 F = (K_right^-T) * E * (K_left^-1)
//     cv::Mat K_left = (cv::Mat_<double>(3,3) << 
//         intrinsics.left.fx, 0, intrinsics.left.cx,
//         0, intrinsics.left.fy, intrinsics.left.cy,
//         0, 0, 1);
//     cv::Mat K_right = (cv::Mat_<double>(3,3) << 
//         intrinsics.right.fx, 0, intrinsics.right.cx,
//         0, intrinsics.right.fy, intrinsics.right.cy,
//         0, 0, 1);
//     cv::Mat F = K_right.inv().t() * E * K_left.inv();
    
//     // 2. 计算左图点在右图对应的极线方程：l = F * left_point
//     cv::Mat left_pt_homo = (cv::Mat_<double>(3,1) << left_point.x, left_point.y, 1.0);
//     cv::Mat l = F * left_pt_homo;
    
//     // 极线方程：ax + by + c = 0
//     double a = l.at<double>(0);
//     double b = l.at<double>(1);
//     double c = l.at<double>(2);
    
//     // 3. 计算右图候选点到极线的距离
//     auto distanceToLine = [&](const cv::Point2f& p) {
//         return std::abs(a*p.x + b*p.y + c) / std::sqrt(a*a + b*b);
//     };
    
//     double dist1 = distanceToLine(right_point1);
//     double dist2 = distanceToLine(right_point2);
    
//     // 4. 根据阈值选择匹配点
//     const double EPIPOLAR_THRESHOLD = 3.0; // 像素单位
//     if (dist1 < EPIPOLAR_THRESHOLD && dist2 < EPIPOLAR_THRESHOLD) {
//         return (dist1 < dist2) ? 0 : 1; // 选择更近的点
//     } else if (dist1 < EPIPOLAR_THRESHOLD) {
//         return 0;
//     } else if (dist2 < EPIPOLAR_THRESHOLD) {
//         return 1;
//     } else {
//         return -1; // 无有效匹配
//     }
// }


cv::Mat combined;
void send_img(rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr publisher, 
              cv::Mat& left, cv::Mat& right) {
    cout<<1<<endl;
    cv::vconcat(left, right, combined);
    
    // 压缩为JPEG格式（质量参数可调，80是平衡点）
    std::vector<uint8_t> jpeg_buffer;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 50};
    cv::imencode(".jpg", combined, jpeg_buffer, params);
    
    // 发布压缩图像
    auto msg = std::make_unique<sensor_msgs::msg::CompressedImage>();
    msg->header.stamp = rclcpp::Clock().now();  // 设置时间戳
    msg->header.frame_id = "camera_frame";
    msg->format = "jpeg";
    msg->data = jpeg_buffer;
    publisher->publish(std::move(msg));
    cout<<2<<endl;
    
}

/*
struct TimestampedData {
    rclcpp::Time timestamp;
    prometheus_msgs::msg::UAVState state;
};
// 线程安全的数据共享结构
class ThreadSafeData {
private:
    std::mutex mutex_;
    std::queue<TimestampedData> data_queue_;
    std::condition_variable data_cv_;
    const size_t max_size_ = 100; // 防止内存溢出

public:
    // 添加新状态
    void push(const prometheus_msgs::msg::UAVState& state) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (data_queue_.size() >= max_size_) {
            data_queue_.pop(); // 移除最旧的数据
        }
        
        TimestampedData new_data;
        new_data.timestamp = rclcpp::Clock().now();
        new_data.state = state;
        data_queue_.push(new_data);
        
        data_cv_.notify_one();
    }
    // 更新无人机状态
    void updateUAVState(const prometheus_msgs::msg::UAVState& state) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_uav_state_ = state;
        uav_state_valid_ = true;
        data_cv_.notify_one();
    }

    // 获取最新无人机状态（带超时）
    bool getLatestUAVState(prometheus_msgs::msg::UAVState& uav_state, int timeout_ms = 100) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (data_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), 
            [this] { return uav_state_valid_; }) {
            uav_state = latest_uav_state_;
            return true;
        }
        return false;
    }
};

// 无人机状态订阅节点
class UAVSubscriber : public rclcpp::Node {
public:
    UAVSubscriber(std::shared_ptr<ThreadSafeData> data_handler) 
        : Node("uav_subscriber"), data_handler_(data_handler) {
        subscription_ = create_subscription<prometheus_msgs::msg::UAVState>(
            "uav1/prometheus/state", 10,
            [this](const prometheus_msgs::msg::UAVState::SharedPtr msg) {
                data_handler_->updateUAVState(*msg);
            });
    }

private:
    rclcpp::Subscription<prometheus_msgs::msg::UAVState>::SharedPtr subscription_;
    std::shared_ptr<ThreadSafeData> data_handler_;
};
*/
int main(int argc, char** argv) {
    ModelSession model1, model2;
    //load_model("/mnt/disk512/Mynteye/runs/carton/train/weights/carton.onnx", model1);
    //load_model("/mnt/disk512/Mynteye/runs/rect/train3/weights/rect.onnx", model2);
    
    load_model("/mnt/disk512/Mynteye/runs/weights/carton.onnx", model1);
    load_model("/mnt/disk512/Mynteye/runs/weights/black_rect.onnx", model2);
    
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("detection_node");
    auto publisher = node->create_publisher<sensor_msgs::msg::CompressedImage>("/Mynteye/detect_img", 10);
  /*
    // 创建共享数据处理器
    auto data_handler = std::make_shared<ThreadSafeData>();
    
    // 创建并启动无人机状态订阅节点（在独立线程中运行）
    auto uav_node = std::make_shared<UAVSubscriber>(data_handler);
    std::thread uav_thread([uav_node]() {
        rclcpp::spin(uav_node);
    });
    
    */
    // 初始化相机
    std::cout<<"ONNX VERSION"<<Ort::GetVersionString()<<std::endl;
    Camera cam;
    DeviceInfo dev_info;
    if (!util::select(cam, &dev_info)) {
        cerr << "Camera selection failed!" << endl;
        return 1;
    }

    util::print_stream_infos(cam, dev_info.index);

    cout << "Open device: " << dev_info.index << ", "
      << dev_info.name << endl << endl;

    // 配置相机参数
    OpenParams params(dev_info.index);
    {
        // Framerate: 10(default usb3.0) 5(default usb2.0), [0,60], [30](STREAM_2560x720)
        params.framerate = 30;

        // Device mode, default DEVICE_ALL
        //   DEVICE_COLOR: IMAGE_LEFT_COLOR ✓ IMAGE_RIGHT_COLOR ? IMAGE_DEPTH x
        //   DEVICE_DEPTH: IMAGE_LEFT_COLOR x IMAGE_RIGHT_COLOR x IMAGE_DEPTH ✓
        //   DEVICE_ALL:   IMAGE_LEFT_COLOR ✓ IMAGE_RIGHT_COLOR ? IMAGE_DEPTH ✓
        // Note: ✓: available, x: unavailable, ?: depends on #stream_mode
        // params.dev_mode = DeviceMode::DEVICE_ALL;

        // Color mode: raw(default), rectified
        params.color_mode = ColorMode::COLOR_RECTIFIED;

        // Stream mode: left color only
        // params.stream_mode = StreamMode::STREAM_640x480;  // vga
        params.stream_mode = StreamMode::STREAM_2560x720;  // hd
        // Stream mode: left+right color
        // params.stream_mode = StreamMode::STREAM_1280x480;  // vga
        // params.stream_mode = StreamMode::STREAM_2560x720;  // hd

        // Auto-exposure: true(default), false    自动曝光
        // params.state_ae = false;

        // Auto-white balance: true(default), false    白平衡
        // params.state_awb = false;

        // IR Depth Only: true, false(default)    若是false，图像上会出现IR纹路
        // Note: IR Depth Only mode support frame rate between 15fps and 30fps.
        //     When dev_mode != DeviceMode::DEVICE_ALL,
        //       IR Depth Only mode not be supported.
        //     When stream_mode == StreamMode::STREAM_2560x720,
        //       frame rate only be 15fps in this mode.
        //     When frame rate less than 15fps or greater than 30fps,
        //       IR Depth Only mode will be not available.
        // params.ir_depth_only =true;

        // Infrared intensity: 0(default), [0,10]
        params.ir_intensity = 0;

        // Colour depth image, default 5000. [0, 16384]   深度图着色值
        params.colour_depth_value = 5000;

        // Depth mode: colorful(default), gray, raw
        // params.depth_mode = DepthMode::DEPTH_RAW;

    }

    // 打开相机
    cam.Open(params);
    if (!cam.IsOpened()) {
        cerr << "Error: Open camera failed" << endl;
        return 1;
    }
    cout << "Open device success" << endl << endl;


    bool in_ok, ex_ok;
    vga_intrinsics = cam.GetStreamIntrinsics(StreamMode::STREAM_2560x720, &in_ok);
    vga_extrinsics = cam.GetStreamExtrinsics(StreamMode::STREAM_2560x720, &ex_ok);
    
    auto stream_intrinsics = cam.GetStreamIntrinsics(params.stream_mode);
    cv_in_left = cv::Mat::eye(3, 3, CV_64F);
    cv_in_left.at<double>(0, 0) = stream_intrinsics.left.fx;
    cv_in_left.at<double>(1, 1) = stream_intrinsics.left.fy;
    cv_in_left.at<double>(0, 2) = stream_intrinsics.left.cx;
    cv_in_left.at<double>(1, 2) = stream_intrinsics.left.cy;

    cv_in_right = cv::Mat::eye(3, 3, CV_64F);
    cv_in_right.at<double>(0, 0) = stream_intrinsics.right.fx;
    cv_in_right.at<double>(1, 1) = stream_intrinsics.right.fy;
    cv_in_right.at<double>(0, 2) = stream_intrinsics.right.cx;
    cv_in_right.at<double>(1, 2) = stream_intrinsics.right.cy;

    if (in_ok && ex_ok) {
        cout << "=== 相机参数 ===" << endl;
        cout << "左相机内参：" << endl 
             << cv_in_left<< endl;

        cout << "右相机内参：: " << endl
             << cv_in_right << endl;
        cout << "外参平移量: [" 
             << vga_extrinsics.translation[0] << ", "
             << vga_extrinsics.translation[1] << ", "
             << vga_extrinsics.translation[2] << "]" << endl;
    } else {
        cerr << "获取相机参数失败" << endl;
    }

    cv_in_left_inv = cv_in_left.inv();
    cv_in_right_inv = cv_in_right.inv();

    cout << "Press ESC/Q on Windows to terminate" << endl;

    cam.EnableMotionDatas();
    cam.EnableImageInfo(true);

    int Not_left=0;
    int Not_right=0;
      


    Rate rate(params.framerate);                // 创建帧率对象
    util::Counter counter(params.framerate);    // 创建计数器
  
    double time=0;
    bool show_time=false;
    
    cv::Mat left;
    cv::Mat right;
    
    auto last_timestamp=0;
    while (rclcpp::ok()) {
    /*
        // 获取无人机状态
        prometheus_msgs::msg::UAVState uav_state;
        if (data_handler->getLatestUAVState(uav_state)) {

        }*/
        cam.WaitForStream();

        // 获取图像
        auto left_data = cam.GetStreamData(ImageType::IMAGE_LEFT_COLOR);
        auto right_data = cam.GetStreamData(ImageType::IMAGE_RIGHT_COLOR);
        
        if(!left_data.img || !right_data.img) continue;
        
        auto left_timestamp=left_data.img_info->timestamp;
        auto right_timestamp=right_data.img_info->timestamp;
        
        if (left_timestamp!=right_timestamp){
        	continue;
        }
        if (last_timestamp==left_timestamp)continue;
        
        if(last_timestamp!=left_timestamp){
        	last_timestamp=left_timestamp;
        }

        left = left_data.img->To(ImageFormat::COLOR_BGR)->ToMat();
        right = right_data.img->To(ImageFormat::COLOR_BGR)->ToMat();

   
        auto vertices1=key_point_detection(left,model1,model2);
        auto vertices2=key_point_detection(right,model1,model2);
        if(vertices1[0] == cv::Point2f(0, 0) || vertices2[0] == cv::Point2f(0, 0)) {
            /*RCLCPP_DEBUG(node->get_logger(), "关键点检测失败");
            img_publisher.publish(left, right);
            rclcpp::rate.sleep();*/
            send_img(publisher,left,right);
            continue;
        }
       /*
        cv::Point3f key_point1, key_point2, key_point3, grab_point;
	// 匹配对组合：每个元素是包含三个pair的vector，分别对应三个点的匹配关系
	std::vector<std::vector<std::pair<int,int>>> match_pairs = {
	    {{0,0}, {1,1}, {2,2}},
	    {{0,0}, {1,2}, {2,1}},
	    {{0,1}, {1,0}, {2,2}},
	    {{0,1}, {1,2}, {2,0}},
	    {{0,2}, {1,0}, {2,1}},
	    {{0,2}, {1,1}, {2,0}}
	};

	// 遍历所有匹配组合
	for (const auto& triplet : match_pairs) {
	    // 确保当前组合包含三个点的匹配
	    if (triplet.size() < 3) continue;

	    // 分别提取三个点的匹配关系
	    const auto& pair1 = triplet[0];
	    const auto& pair2 = triplet[1];
	    const auto& pair3 = triplet[2];

	    // 三角化三个3D点
	    key_point1 = triangulatePoint(vertices1[pair1.first], vertices2[pair1.second], 
		                         vga_intrinsics, vga_extrinsics);
	    key_point2 = triangulatePoint(vertices1[pair2.first], vertices2[pair2.second], 
		                         vga_intrinsics, vga_extrinsics);
	    key_point3 = triangulatePoint(vertices1[pair3.first], vertices2[pair3.second], 
		                         vga_intrinsics, vga_extrinsics);

	    // 检查点有效性（排除原点）
	    if (key_point1 == cv::Point3f(0,0,0) continue;
	    if (key_point2 == cv::Point3f(0,0,0) continue;
	    if (key_point3 == cv::Point3f(0,0,0) continue;

	    // 检查两两点间距离（示例阈值200）
	    float dist12 = cv::norm(key_point1 - key_point2);
	    float dist13 = cv::norm(key_point1 - key_point3);
	    float dist23 = cv::norm(key_point2 - key_point3);

	    if (dist12 > 200 || dist13 > 200 || dist23 > 200) {
		continue;  // 任意两点距离过大则跳过
	    }

	    // 所有检查通过，使用当前匹配组合
	    break;
	}

    

        cv::Point3f key_point1, key_point2, key_point3, grab_point;
        std::vector<std::vector<std::pair<int,int>>>match_pairs={
        {{0,0},{1,1},{2,2}},
        {{0,0},{1,2},{2,1}},
        {{0,1},{1,0},{2,2}},
        {{0,1},{1,2},{2,0}},
        {{0,2},{1,0},{2,1}},
        {{0,2},{1,1},{2,0}}};*/
        cv::Point3f key_point1, key_point2, key_point3, grab_point;
        std::vector<std::pair<int, int>> match_pairs = {{0,0},{0,1}};

        for (const auto& pair : match_pairs) {

            key_point1 = triangulatePoint(vertices1[pair.first], vertices2[pair.second], 
                                         vga_intrinsics, vga_extrinsics);
            key_point2 = triangulatePoint(vertices1[1-pair.first], vertices2[1-pair.second], 
                                         vga_intrinsics, vga_extrinsics);
                                         
            if(norm(key_point1-key_point2)>200){
            	continue;
            }
            
            if(key_point1 != cv::Point3f(0,0,0) && key_point2 != cv::Point3f(0,0,0)) 
                break;
        }
        // 计算方向向量
    	cv::Point3f direction = key_point1 - key_point2;
    	grab_point=(key_point1+key_point2)/2;
    	
    	// 归一化方向向量
	float length = cv::norm(direction);
	if(length > 0) direction /= length;
        
        // 计算欧拉角（ZYX顺序：偏航(yaw)-俯仰(pitch)-滚转(roll)）
        float yaw = std::atan2(direction.y, direction.x) * 180 / PI;  // 绕Z轴旋转
        float pitch = std::asin(-direction.z) * 180 / PI;            // 绕Y轴旋转
        float roll = 0/2/PI*360;                                     // 绕X轴旋转（默认设为0）
        
        while(yaw<0)
            yaw+=180.0;
        while(pitch<0)
            pitch+=180.0;
            
        yaw=std::fmod(yaw,180.0);
        pitch=std::fmod(pitch,180.0);
        	
        
        
    
    
	cout << std::fixed << std::setprecision(2) << norm(key_point1-key_point2)<<"    ";
	cout << std::fixed << std::setprecision(2) << grab_point;
	cout << std::fixed << std::setprecision(2) << "    "<<roll<<"    "<<pitch<<"    "<<yaw<<endl;
	send_img(publisher,left,right);

	
    /*
        // 发布图像
        img_publisher.publish(left, right);
        
        // 处理ROS事件
        rclcpp::spin_some(node);
        rclcpp::rate.sleep();
    */    
        
    }
       
    // 释放资源
    cam.Close();
    rclcpp::shutdown();

    return 0; 
}
