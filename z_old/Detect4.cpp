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

// 检测线程（使用图像副本）
void detect_img(ModelSession& model1, ModelSession& model2) {
    RCLCPP_INFO(rclcpp::get_logger("detect_img"), "Image detect thread started");
    
    const cv::Point3f known_points[3] = {
        cv::Point3f(0, 0, 0),      // 点A
        cv::Point3f(0, -150, 0),   // 点B
        cv::Point3f(-80, 0, 0)     // 点C
    };
    // 计算已知点之间的距离
    const float known_dist_AB = cv::norm(known_points[0] - known_points[1]);
    const float known_dist_AC = cv::norm(known_points[0] - known_points[2]);
    const float known_dist_BC = cv::norm(known_points[1] - known_points[2]);
    // 计算已知点之间的角度（余弦值）
    const float known_angle_A = acosf(
        (known_dist_AB*known_dist_AB + known_dist_AC*known_dist_AC - known_dist_BC*known_dist_BC) /
        (2 * known_dist_AB * known_dist_AC)
    );
    const float known_angle_B = acosf(
        (known_dist_AB*known_dist_AB + known_dist_BC*known_dist_BC - known_dist_AC*known_dist_AC) /
        (2 * known_dist_AB * known_dist_BC)
    );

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
            
            
            if(vertices1[0] == cv::Point2f(0, 0) || vertices2[0] == cv::Point2f(0, 0)) {
                // 将处理后的图像添加到发送队列
                {
                    std::lock_guard<std::mutex> lock(send_queue_mutex);
                    if (img_send_queue.size() >= MAX_QUEUE_SIZE) {
                        img_send_queue.pop(); // 丢弃最旧的帧
                    }
                    img_send_queue.push({left_copy, right_copy, frame.timestamp});
                }
                send_queue_cv.notify_one();
                continue;
            }

            // 匹配对组合：每个元素是包含三个pair的vector，分别对应三个点的匹配关系
            std::vector<std::vector<std::pair<int,int>>> match_pairs = {
                {{1,1}, {2,2}, {3,3}},
                {{1,1}, {2,3}, {3,2}},
                {{1,2}, {2,1}, {3,3}},
                {{1,2}, {2,3}, {3,1}},
                {{1,3}, {2,1}, {3,2}},
                {{1,3}, {2,2}, {3,1}}
            };

            // 遍历所有匹配组合
            float best_error = FLT_MAX;
            std::array<cv::Point3f, 3> best_points;
            std::array<cv::Point2f, 3> best_vertices1, best_vertices2;

            // 遍历所有匹配组合
            for (const auto& triplet : match_pairs) {
                // 确保当前组合包含三个点的匹配
                if (triplet.size() < 3)continue;
                

                // 分别提取三个点的匹配关系
                const auto& pair1 = triplet[0];
                const auto& pair2 = triplet[1];
                const auto& pair3 = triplet[2];

                // 三角化三个3D点
                cv::Point3f p1 = triangulatePoint(vertices1[pair1.first], vertices2[pair1.second], 
                                        vga_intrinsics, vga_extrinsics);
                cv::Point3f p2 = triangulatePoint(vertices1[pair2.first], vertices2[pair2.second], 
                                        vga_intrinsics, vga_extrinsics);
                cv::Point3f p3 = triangulatePoint(vertices1[pair3.first], vertices2[pair3.second], 
                                        vga_intrinsics, vga_extrinsics);

                // 检查点有效性（排除原点）
                if (p1 == cv::Point3f(0,0,0) || p2 == cv::Point3f(0,0,0) || p3 == cv::Point3f(0,0,0)) continue;
            
                // 检查两两点间距离（示例阈值200）
                float dist12 = cv::norm(p1 - p2);
                float dist13 = cv::norm(p1 - p3);
                float dist23 = cv::norm(p2 - p3);
                
                // 计算重建点之间的角度（余弦值）
                float angle1 = acosf((dist12*dist12 + dist13*dist13 - dist23*dist23) / (2 * dist12 * dist13));
                float angle2 = acosf((dist12*dist12 + dist23*dist23 - dist13*dist13) / (2 * dist12 * dist23));
                
                // 计算与已知物理结构的误差（距离比例 + 角度）
                float dist_error = 
                    fabs(dist12/known_dist_AB - 1.0f) + 
                    fabs(dist13/known_dist_AC - 1.0f) + 
                    fabs(dist23/known_dist_BC - 1.0f);
                
                float angle_error = 
                    fabs(angle1 - known_angle_A) + 
                    fabs(angle2 - known_angle_B);
                
                float total_error = dist_error + angle_error;
                if (total_error < best_error) {
                    best_error = total_error;
                    best_points = {p1, p2, p3};
                    best_vertices1 = {vertices1[pair1.first], vertices1[pair2.first], vertices1[pair3.first]};
                    best_vertices2 = {vertices2[pair1.second], vertices2[pair2.second], vertices2[pair3.second]};
                }
            }

            // 创建一个结构来保持点对的对应关系
            struct PointPair {
                cv::Point3f pt3d;
                cv::Point2f pt_left;
                cv::Point2f pt_right;
            };

            // 创建点对数组
            std::array<PointPair, 3> pointPairs = {
                PointPair{best_points[0], best_vertices1[0], best_vertices2[0]},
                PointPair{best_points[1], best_vertices1[1], best_vertices2[1]},
                PointPair{best_points[2], best_vertices1[2], best_vertices2[2]}
            };

            // 找到直角点（90度角所在点）
            int right_angle_index = -1;
            float min_angle_diff = FLT_MAX;

            for (int i = 0; i < 3; i++) {
                // 获取当前点相邻的两个向量
                cv::Point3f vec1 = pointPairs[(i+1)%3].pt3d - pointPairs[i].pt3d;
                cv::Point3f vec2 = pointPairs[(i+2)%3].pt3d - pointPairs[i].pt3d;
                
                // 计算角度（度）
                float angle = acosf(vec1.dot(vec2) / (cv::norm(vec1) * cv::norm(vec2))) * 180.0f / PI;
                float angle_diff = fabs(angle - 90.0f);  // 与90度的差距
                
                if (angle_diff < min_angle_diff) {
                    min_angle_diff = angle_diff;
                    right_angle_index = i;
                }
            }

            // 如果找到直角点，重新排序
            if (right_angle_index != -1) {
                // 将直角点放在索引0
                std::swap(pointPairs[0], pointPairs[right_angle_index]);
                
                // 另外两个点
                int idx1 = 1;
                int idx2 = 2;
                
                // 计算两个非直角点到直角点的距离
                float dist1 = cv::norm(pointPairs[idx1].pt3d - pointPairs[0].pt3d);
                float dist2 = cv::norm(pointPairs[idx2].pt3d - pointPairs[0].pt3d);
                
                // 确保索引1对应距离较长的点（小角点）
                if (dist1 < dist2) {
                    std::swap(pointPairs[idx1], pointPairs[idx2]);
                }
                
                // 更新最佳点
                for (int i = 0; i < 3; i++) {
                    best_points[i] = pointPairs[i].pt3d;
                    best_vertices1[i] = pointPairs[i].pt_left;
                    best_vertices2[i] = pointPairs[i].pt_right;
                }
            }
            // A(0,0,0)  B(0,-150,0)  C(-80,0,0)
            // A'  B'  C'
            // 原始点
            Vector3d origA(0, 0, 0);
            Vector3d origB(0, -150, 0);
            Vector3d origC(-80, 0, 0);
            
            // 测量点 (示例数据，需替换实际数据)
            Eigen::Vector3d A1(best_points[0].x, best_points[0].y, best_points[0].z);
            Eigen::Vector3d B1(best_points[1].x, best_points[1].y, best_points[1].z);
            Eigen::Vector3d C1(best_points[2].x, best_points[2].y, best_points[2].z);

            // 计算原始基向量
            Vector3d AB_orig = origB - origA;
            Vector3d AC_orig = origC - origA;
            Vector3d AD_orig = AC_orig.cross(AB_orig);

            // 归一化
            Vector3d v1 = AB_orig.normalized();
            Vector3d v2 = AC_orig.normalized();
            Vector3d v3 = AD_orig.normalized();
            
            // 计算测量基向量
            Eigen::Vector3d AB1 = B1 - A1;
            Eigen::Vector3d AC1 = C1 - A1;
            Eigen::Vector3d AD1 = AC1.cross(AB1); // AC' × AB'
            
            // 归一化
            Eigen::Vector3d w1 = AB1.normalized();
            Eigen::Vector3d w2 = AC1.normalized();
            Eigen::Vector3d w3 = AD1.normalized();
            
            // 构造基矩阵
            Eigen::Matrix3d M, N;
            M << v1, v2, v3; // 按列排列
            N << w1, w2, w3;
            
            // 计算旋转矩阵
            Eigen::Matrix3d R = N * M.transpose();

            double sy = sqrt(R(0,0) * R(0,0) + R(1,0) * R(1,0)); // 防止万向锁
            double yaw, pitch, roll;
            
            if (sy > 1e-6) { // 非万向锁情况
                yaw = atan2(R(1,0), R(0,0));
                pitch = atan2(-R(2,0), sy);
                roll = atan2(R(2,1), R(2,2));
            } else { // 万向锁情况
                yaw = atan2(-R(0,1), R(1,1));
                pitch = atan2(-R(2,0), sy);
                roll = 0;
            }

            Vector3d euler_angles = Vector3d(yaw, pitch, roll);

            const double rad2deg = 180.0 / M_PI;

            std::cout << "Yaw (Z): " << euler_angles(0) * rad2deg << "°\n";
            std::cout << "Pitch (Y): " << euler_angles(1) * rad2deg << "°\n";
            std::cout << "Roll (X): " << euler_angles(2) * rad2deg << "°\n";

            std::cout << std::fixed << std::setprecision(2)<<best_points[0]<<"  "<<best_points[1]<<"  "<<best_points[2]<<"  ";
            std::cout << std::fixed << std::setprecision(2)<<cv::norm(best_points[0]-best_points[1])<<"  "<<cv::norm(best_points[0]-best_points[2])<<"  "<<cv::norm(best_points[1]-best_points[2])<<endl;

            const cv::Scalar RED(0, 0, 255);    // BGR格式: 红色
            const cv::Scalar GREEN(0, 255, 0);  // BGR格式: 绿色
            const cv::Scalar BLUE(255, 0, 0);   // BGR格式: 蓝色
            const cv::Scalar WHITE(255, 255, 255); // 白色


            for (int i = 0; i < 3; i++) {
                // 绘制关键点
                cv::circle(left_copy, best_vertices1[i], 8, 
                        i == 0 ? RED : (i == 1 ? GREEN : BLUE), 
                        -1);  // 实心圆
                
                // 绘制关键点标签
                cv::putText(left_copy, std::to_string(i+1), 
                            best_vertices1[i] + cv::Point2f(10, -10),
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2);
            }

            // 绘制连接线
            cv::line(left_copy, best_vertices1[0], best_vertices1[1], RED, 2);
            cv::line(left_copy, best_vertices1[1], best_vertices1[2], GREEN, 2);
            cv::line(left_copy, best_vertices1[2], best_vertices1[0], BLUE, 2);

            // 2. 在右图绘制关键点和连接线
            for (int i = 0; i < 3; i++) {
                // 绘制关键点
                cv::circle(right_copy, best_vertices2[i], 8, 
                        i == 0 ? RED : (i == 1 ? GREEN : BLUE), 
                        -1);  // 实心圆
                
                // 绘制关键点标签
                cv::putText(right_copy, std::to_string(i+1), 
                            best_vertices2[i] + cv::Point2f(10, -10),
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2);
            }

            // 绘制连接线
            cv::line(right_copy, best_vertices2[0], best_vertices2[1], RED, 2);
            cv::line(right_copy, best_vertices2[1], best_vertices2[2], GREEN, 2);
            cv::line(right_copy, best_vertices2[2], best_vertices2[0], BLUE, 2);

            // 将处理后的图像添加到发送队列
        {
            std::lock_guard<std::mutex> lock(send_queue_mutex);
            if (img_send_queue.size() >= MAX_QUEUE_SIZE) {
                img_send_queue.pop(); // 丢弃最旧的帧
            }
            img_send_queue.push({left_copy, right_copy, frame.timestamp});
        }
        send_queue_cv.notify_one();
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
            // cout<<"获取相机图像时间差："<<(left_timestamp-last_timestamp)/100<<endl;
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
