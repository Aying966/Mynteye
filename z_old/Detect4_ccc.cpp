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

// 线程安全队列
#include <queue>
#include <mutex>
#include <condition_variable>


// 使用智能指针管理图像
struct ImagePair {
    cv::Mat left;
    cv::Mat right;
    uint64_t timestamp;
};
struct ImageFrame {
    cv::Mat left;
    cv::Mat right;
    uint64_t timestamp;
};

const int MAX_QUEUE_SIZE = 1;
std::queue<ImageFrame> img_detect_queue;
std::queue<ImageFrame> img_send_queue;
std::mutex detect_queue_mutex, send_queue_mutex;
std::condition_variable detect_queue_cv, send_queue_cv;
std::atomic<bool> shutdown_requested(false);


// std::atomic<bool> is_img_detect(false);
// std::atomic<bool> is_img_send(false);
// std::shared_ptr<ImagePair> img_detect_pair = std::make_shared<ImagePair>();
// std::shared_ptr<ImagePair> img_send_pair = std::make_shared<ImagePair>();
// std::mutex img_detect_mutex,img_send_mutex;
// std::condition_variable img_detect_cv, img_send_cv;
// std::atomic<bool> shutdown_requested(false);

// void send_img(rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr publisher, 
//               rclcpp::Node::SharedPtr node) {
//     RCLCPP_INFO(node->get_logger(), "Image publisher thread started");
    
//     while (!shutdown_requested) {
//         std::unique_lock<std::mutex> lock(img_send_mutex);
//         // 等待新图像或关闭请求
//         img_send_cv.wait(lock, []{ return is_img_send || shutdown_requested; });
        
//         if (shutdown_requested) {
//             break;
//         }
        
//         try {
//             cv::Mat combined;
//             cv::vconcat(img_send_pair->left, img_send_pair->right, combined);
            
//             // 压缩为JPEG格式（质量参数可调，80是平衡点）
//             std::vector<uint8_t> jpeg_buffer;
//             std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 20};
//             cv::imencode(".jpg", combined, jpeg_buffer, params);
            
//             // 发布压缩图像
//             auto msg = std::make_unique<sensor_msgs::msg::CompressedImage>();
//             msg->header.stamp = rclcpp::Clock().now();  // 设置时间戳
//             msg->header.frame_id = "camera_frame";
//             msg->format = "jpeg";
//             msg->data = jpeg_buffer;
//             publisher->publish(std::move(msg));
            
//             is_img_send = false;
//         } catch (const std::exception& e) {
//             RCLCPP_ERROR(node->get_logger(), "Error publishing image: %s", e.what());
//         }
//     }
    
//     RCLCPP_INFO(node->get_logger(), "Image publisher thread exiting");
// }
// 发送图像线程
void send_img(rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr publisher, 
              rclcpp::Node::SharedPtr node) {
    RCLCPP_INFO(node->get_logger(), "Image publisher thread started");
    
    while (!shutdown_requested) {
        ImageFrame frame;
        bool has_frame = false;
        
        {
            std::unique_lock<std::mutex> lock(send_queue_mutex);
            send_queue_cv.wait(lock, [&]{
                return !img_send_queue.empty() || shutdown_requested;
            });
            
            if (shutdown_requested) break;
            
            if (!img_send_queue.empty()) {
                frame = img_send_queue.front();
                img_send_queue.pop();
                has_frame = true;
            }
        }
        
        if (!has_frame) continue;
        
        try {
            cv::Mat combined;
            cv::vconcat(frame.left, frame.right, combined);
            
            std::vector<uint8_t> jpeg_buffer;
            std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 20};
            cv::imencode(".jpg", combined, jpeg_buffer, params);
            
            auto msg = std::make_unique<sensor_msgs::msg::CompressedImage>();
            msg->header.stamp = rclcpp::Clock().now();
            msg->header.frame_id = "camera_frame";
            msg->format = "jpeg";
            msg->data = jpeg_buffer;
            publisher->publish(std::move(msg));
        } catch (const std::exception& e) {
            RCLCPP_ERROR(node->get_logger(), "Error publishing image: %s", e.what());
        }
    }
    
    RCLCPP_INFO(node->get_logger(), "Image publisher thread exiting");
}



// void detect_img(ModelSession& model1,ModelSession& model2){
//    cout<<"Image detect thread started"<<endl;
    
//     while (!shutdown_requested) {
//         std::unique_lock<std::mutex> lock(img_detect_mutex);
//         // 等待新图像或关闭请求
//         img_detect_cv.wait(lock, []{ return is_img_detect || shutdown_requested; });
        
//         if (shutdown_requested) {
//             break;
//         }
        
//         try {
//             auto vertices1=key_point_detection(img_detect_pair->left,model1,model2);
//             auto vertices2=key_point_detection(img_detect_pair->right,model1,model2);

//             // 更新图像对并通知发布线程
//             {
//                 std::lock_guard<std::mutex> send_lock(img_send_mutex);
//                 img_send_pair->left = img_detect_pair->left.clone();
//                 img_send_pair->right = img_detect_pair->right.clone();
//                 is_img_send = true;
//             }
//             img_send_cv.notify_one();

//             if(vertices1[0] == cv::Point2f(0, 0) || vertices2[0] == cv::Point2f(0, 0)) {
//                 continue;
//             }

//             cv::Point3f key_point1, key_point2, key_point3, grab_point;
//             // 匹配对组合：每个元素是包含三个pair的vector，分别对应三个点的匹配关系
//             std::vector<std::vector<std::pair<int,int>>> match_pairs = {
//                 {{0,0}, {1,1}, {2,2}},
//                 {{0,0}, {1,2}, {2,1}},
//                 {{0,1}, {1,0}, {2,2}},
//                 {{0,1}, {1,2}, {2,0}},
//                 {{0,2}, {1,0}, {2,1}},
//                 {{0,2}, {1,1}, {2,0}}
//             };

//             // 遍历所有匹配组合
//             for (const auto& triplet : match_pairs) {
//                 // 确保当前组合包含三个点的匹配
//                 if (triplet.size() < 3) continue;

//                 // 分别提取三个点的匹配关系
//                 const auto& pair1 = triplet[0];
//                 const auto& pair2 = triplet[1];
//                 const auto& pair3 = triplet[2];

//                 // 三角化三个3D点
//                 key_point1 = triangulatePoint(vertices1[pair1.first], vertices2[pair1.second], 
//                                         vga_intrinsics, vga_extrinsics);
//                 key_point2 = triangulatePoint(vertices1[pair2.first], vertices2[pair2.second], 
//                                         vga_intrinsics, vga_extrinsics);
//                 key_point3 = triangulatePoint(vertices1[pair3.first], vertices2[pair3.second], 
//                                         vga_intrinsics, vga_extrinsics);

//                 // 检查点有效性（排除原点）
//                 if (key_point1 == cv::Point3f(0,0,0)) continue;
//                 if (key_point2 == cv::Point3f(0,0,0)) continue;
//                 if (key_point3 == cv::Point3f(0,0,0)) continue;

//                 // 检查两两点间距离（示例阈值200）
//                 float dist12 = cv::norm(key_point1 - key_point2);
//                 float dist13 = cv::norm(key_point1 - key_point3);
//                 float dist23 = cv::norm(key_point2 - key_point3);

//                 if (dist12 > 200 || dist13 > 200 || dist23 > 200) {
//                     continue;  // 任意两点距离过大则跳过
//                 }

//                 // 所有检查通过，使用当前匹配组合
//                 break;
//             }
//             cout<<cv::norm(key_point1-key_point2)<<"  "<<cv::norm(key_point1-key_point3)<<"  "<<cv::norm(key_point2-key_point3)<<endl;

//             is_img_detect = false;
//         } catch (const std::exception& e) {
//             std::cerr << "Error detect image: " << e.what() << std::endl;
//         }
//     }
//     cout<<"Image detect thread exiting"<<endl;
// }



// 检测线程（使用图像副本）
void detect_img(ModelSession& model1, ModelSession& model2) {
    RCLCPP_INFO(rclcpp::get_logger("detect_img"), "Image detect thread started");
    
    while (!shutdown_requested) {
        ImageFrame frame;
        bool has_frame = false;
        
        {
            std::unique_lock<std::mutex> lock(detect_queue_mutex);
            detect_queue_cv.wait(lock, [&]{
                return !img_detect_queue.empty() || shutdown_requested;
            });
            
            if (shutdown_requested) break;
            
            if (!img_detect_queue.empty()) {
                frame = img_detect_queue.front();
                img_detect_queue.pop();
                has_frame = true;
            }
        }
        
        if (!has_frame) continue;
        
        try {
            // 使用副本进行检测
            cv::Mat left_copy = frame.left.clone();
            cv::Mat right_copy = frame.right.clone();
            
            auto vertices1 = key_point_detection(left_copy, model1, model2);
            auto vertices2 = key_point_detection(right_copy, model1, model2);
            
            // 将处理后的图像添加到发送队列
            {
                std::lock_guard<std::mutex> lock(send_queue_mutex);
                if (img_send_queue.size() >= MAX_QUEUE_SIZE) {
                    img_send_queue.pop(); // 丢弃最旧的帧
                }
                img_send_queue.push({left_copy, right_copy, frame.timestamp});
            }
            send_queue_cv.notify_one();
            
            
            if(vertices1[0] == cv::Point2f(0, 0) || vertices2[0] == cv::Point2f(0, 0)) {
                continue;
            }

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
                if (key_point1 == cv::Point3f(0,0,0)) continue;
                if (key_point2 == cv::Point3f(0,0,0)) continue;
                if (key_point3 == cv::Point3f(0,0,0)) continue;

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
            cout<<cv::norm(key_point1-key_point2)<<"  "<<cv::norm(key_point1-key_point3)<<"  "<<cv::norm(key_point2-key_point3)<<endl;

        } catch (const std::exception& e) {
            RCLCPP_ERROR(rclcpp::get_logger("detect_img"), "Error detect image: %s", e.what());
        }
    }
    
    RCLCPP_INFO(rclcpp::get_logger("detect_img"), "Image detect thread exiting");
}

class MynteyeCamera{
public:;
    using ImageCallback = std::function<void(const cv::Mat& left, const cv::Mat& right, uint64_t timestamp)>;

    MynteyeCamera() : shutdown_(false) {}

    ~MynteyeCamera() {
        stop();
    }

    bool start(ImageCallback callback) {
        if (running_) {
            return false;
        }

        callback_ = callback;
        running_ = true;
        camera_thread_ = std::thread(&MynteyeCamera::run, this);
        return true;
    }

    void stop() {
        if (!running_) return;
        
        shutdown_ = true;
        if (camera_thread_.joinable()) {
            camera_thread_.join();
        }
        if (cam_.IsOpened()) {
            cam_.Close();
        }
        running_ = false;
    }


private:
    Camera cam_;
    std::thread camera_thread_;
    std::atomic<bool> shutdown_{false};
    std::atomic<bool> running_{false};
    ImageCallback callback_;

    void run() {
        // 初始化相机
        DeviceInfo dev_info;
        if (!util::select(cam_, &dev_info)) {
            RCLCPP_ERROR(rclcpp::get_logger("MynteyeCamera"), "Camera selection failed!");
            return;
        }

        // 配置相机参数
        OpenParams params(dev_info.index);
        params.framerate = 30;
        params.color_mode = ColorMode::COLOR_RECTIFIED;
        params.stream_mode = StreamMode::STREAM_2560x720;
        params.ir_intensity = 0;

        // 打开相机
        cam_.Open(params);
        if (!cam_.IsOpened()) {
            RCLCPP_ERROR(rclcpp::get_logger("MynteyeCamera"), "Open camera failed");
            return;
        }

        bool in_ok, ex_ok;
        vga_intrinsics = cam_.GetStreamIntrinsics(StreamMode::STREAM_2560x720, &in_ok);
        vga_extrinsics = cam_.GetStreamExtrinsics(StreamMode::STREAM_2560x720, &ex_ok);
        
        auto stream_intrinsics = cam_.GetStreamIntrinsics(params.stream_mode);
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

        cam_.EnableMotionDatas();
        cam_.EnableImageInfo(true);

        RCLCPP_INFO(rclcpp::get_logger("MynteyeCamera"), "Camera started successfully");

        uint64_t last_timestamp = 0;
        while (!shutdown_) {
            cam_.WaitForStream();

            // 获取图像
            auto left_data = cam_.GetStreamData(ImageType::IMAGE_LEFT_COLOR);
            auto right_data = cam_.GetStreamData(ImageType::IMAGE_RIGHT_COLOR);

            if (!left_data.img || !right_data.img) continue;

            uint64_t left_timestamp = left_data.img_info->timestamp;
            uint64_t right_timestamp = right_data.img_info->timestamp;

            // 检查时间戳同步
            if (left_timestamp != right_timestamp || left_timestamp == last_timestamp) {
                continue;
            }
            cout<<"                                                                             "<<(left_timestamp-last_timestamp)/100<<endl;
            last_timestamp = left_timestamp;

            cv::Mat left_img = left_data.img->To(ImageFormat::COLOR_BGR)->ToMat();
            cv::Mat right_img = right_data.img->To(ImageFormat::COLOR_BGR)->ToMat();

            // 通过回调函数传递图像
            if (callback_) {
                callback_(left_img, right_img, left_timestamp);
            }
        }
    }
};

/*
int main(int argc, char** argv) {
    ModelSession model1, model2;
    load_model("/mnt/disk512/Mynteye/runs/weights/carton.onnx", model1);
    load_model("/mnt/disk512/Mynteye/runs/weights/black_rect.onnx", model2);

    std::cout<<"ONNX VERSION"<<Ort::GetVersionString()<<std::endl;
    
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("detection_node");
    auto publisher = node->create_publisher<sensor_msgs::msg::CompressedImage>("/Mynteye/detect_img", 30);

    // std::thread publish_thread(send_img, publisher, node);
    // publish_thread.detach();

    // 使用智能指针管理线程
    auto publish_thread = std::make_unique<std::thread>(send_img, publisher, node);
    publish_thread->detach();

    // std::thread detect_thread(detect_img, model1, model2);
    // detect_thread.detach();

    // 修复：使用 lambda 表达式创建检测线程
    auto detect_thread = std::make_unique<std::thread>([&]() {detect_img(model1, model2);});
    detect_thread->detach();

    // 创建相机实例
    MynteyeCamera camera;

    // 启动相机并设置回调
    uint64_t last_timestamp=0;
    camera.start([&](const cv::Mat& left, const cv::Mat& right, uint64_t timestamp) {
        // 处理图像（目标检测等）
        //std::array<cv::Point2f, 4> vertices1 = key_point_detection(left, model1, model2);
        //std::array<cv::Point2f, 4> vertices2 = key_point_detection(right, model1, model2);
        // 更新共享图像数据
        {
            std::lock_guard<std::mutex> lock(img_detect_mutex);
            img_detect_pair->left = left.clone();  // 使用clone确保线程安全
            img_detect_pair->right = right.clone();
            is_img_detect = true;
        }
        img_detect_cv.notify_one();

        RCLCPP_INFO(node->get_logger(), "Stamp time: %ld ms", (timestamp-last_timestamp)/100);
        last_timestamp=timestamp;  
    });

    rclcpp::Rate loop_rate(60);
    while (rclcpp::ok()) {
        // 主循环可以处理其他任务
        loop_rate.sleep();
    }

    // 清理
    camera.stop();
    shutdown_requested = true;

    // 通知所有线程退出
    img_detect_cv.notify_one();
    img_send_cv.notify_one();

    // if (publish_thread.joinable()) {
    //     publish_thread.join();
    // }
    
    // if (detect_thread.joinable()) {
    //     detect_thread.join();
    // }
    
    rclcpp::shutdown();
    return 0;
}
    */








int main(int argc, char** argv) {
    ModelSession model1, model2;
    load_model("/mnt/disk512/Mynteye/runs/weights/carton.onnx", model1);
    load_model("/mnt/disk512/Mynteye/runs/weights/black_rect.onnx", model2);

    RCLCPP_INFO(rclcpp::get_logger("main"), "ONNX VERSION: %s", Ort::GetVersionString());
    
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("detection_node");
    auto publisher = node->create_publisher<sensor_msgs::msg::CompressedImage>("/Mynteye/detect_img", 30);

    // 使用智能指针管理线程
    // auto publish_thread = std::make_unique<std::thread>(send_img, publisher, node);
    // publish_thread->detach();

    // 使用队列代替共享变量
    auto publish_thread = std::make_unique<std::thread>([&]() {
        send_img(publisher, node);
    });
    publish_thread->detach();

    MynteyeCamera camera;

    camera.start([&](const cv::Mat& left, const cv::Mat& right, uint64_t timestamp) {
        static uint64_t last_timestamp = 0;
        // 计算实际时间差
        uint64_t time_diff = timestamp - last_timestamp;
        last_timestamp = timestamp;
        cout<<time_diff<<endl;
        // 添加到检测队列
        {
            std::lock_guard<std::mutex> lock(detect_queue_mutex);
            if (img_detect_queue.size() >= MAX_QUEUE_SIZE) {
                img_detect_queue.pop(); // 丢弃最旧的帧
            }
            img_detect_queue.push({left.clone(), right.clone(), timestamp});
        }
        detect_queue_cv.notify_one();
    });

    
    // 修复：使用 lambda 表达式创建检测线程
    // auto detect_thread = std::make_unique<std::thread>([&]() {
    //     detect_img(model1, model2);
    // });
    auto detect_thread = std::make_unique<std::thread>([&]() {
        detect_img(model1, model2);
    });
    detect_thread->detach();

    rclcpp::Rate loop_rate(60);
    while (rclcpp::ok()) {
        rclcpp::spin_some(node);
        loop_rate.sleep();
    }

    // 清理
    shutdown_requested = true;
    camera.stop();
    
    // 通知所有线程退出   std::mutex detect_queue_mutex, send_queue_mutex;
    // detect_queue_cv, send_queue_cv;
    {
        std::lock_guard<std::mutex> lock(detect_queue_mutex);
        //is_img_detect = true;
    }
    detect_queue_cv.notify_one();
    
    {
        std::lock_guard<std::mutex> lock(send_queue_mutex);
        //is_img_send = true;
    }
    send_queue_cv.notify_one();
    
    // 短暂等待线程退出
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    
    rclcpp::shutdown();
    return 0;
}

  /*

    
    auto last_timestamp=0;

    rclcpp::Rate loop_rate(30); // 控制主循环频率
    while (rclcpp::ok()) {
        auto start = std::chrono::high_resolution_clock::now();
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
            RCLCPP_INFO(node->get_logger(), "Stamp time: %ld ms", (left_timestamp-last_timestamp)/100);
        	last_timestamp=left_timestamp;
        }
        
        left_img = left_data.img->To(ImageFormat::COLOR_BGR)->ToMat();
        right_img = right_data.img->To(ImageFormat::COLOR_BGR)->ToMat();

   
        std::array<cv::Point2f, 4> vertices1={cv::Point2f(0,0), cv::Point2f(0,0), cv::Point2f(0,0)};//key_point_detection(left_img,model1,model2);
        std::array<cv::Point2f, 4> vertices2={cv::Point2f(0,0), cv::Point2f(0,0), cv::Point2f(0,0)};//key_point_detection(right_img,model1,model2);

        // 更新图像对并通知发布线程
        {
            std::lock_guard<std::mutex> lock(img_mutex);
            img_pair->left = left_img;
            img_pair->right = right_img;
            is_img = true;
        }
        img_cv.notify_one();

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        RCLCPP_INFO(node->get_logger(), "Frame time: %ld ms", duration.count());
        continue;


        if(vertices1[0] == cv::Point2f(0, 0) || vertices2[0] == cv::Point2f(0, 0)) {
            continue;
        }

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
            if (key_point1 == cv::Point3f(0,0,0)) continue;
            if (key_point2 == cv::Point3f(0,0,0)) continue;
            if (key_point3 == cv::Point3f(0,0,0)) continue;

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
        cout<<cv::norm(key_point1-key_point2)<<"  "<<cv::norm(key_point1-key_point3)<<"  "<<cv::norm(key_point2-key_point3)<<endl;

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

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        RCLCPP_INFO(node->get_logger(), "Frame time: %ld ms", duration.count());
    }
       
    // 请求发布线程退出并等待
    shutdown_requested = true;
    img_cv.notify_one();
    // 清理
    if (publish_thread.joinable()) {
        publish_thread.join();
    }

    // 释放资源
    cam.Close();
    rclcpp::shutdown();

    return 0; 
}
*/