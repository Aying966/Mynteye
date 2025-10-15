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


struct ImageFrame {
    cv::Mat left;
    cv::Mat right;
    uint64_t cam_timestamp;   // 相机硬件时间戳
    rclcpp::Time ros_time;   // ROS时间戳        target_msg.timestamp.stamp=ros_time
};


prometheus_msgs::msg::Target target_array[50];

// 线程安全的数据处理器
class ThreadSafeData {
private:
    std::mutex mutex_;
    std::deque<std::pair<rclcpp::Time, prometheus_msgs::msg::UAVState>> uav_state_queue_;
    size_t max_queue_size_ = 100; // 保存最近的100个状态
    std::condition_variable data_cv_;

public:
    // 更新无人机状态
    void updateUAVState(const prometheus_msgs::msg::UAVState& state, const rclcpp::Time& stamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        // 添加新状态
        uav_state_queue_.push_back(std::make_pair(stamp, state));
        
        // 保持队列大小
        while (uav_state_queue_.size() > max_queue_size_) {
            uav_state_queue_.pop_front();
        }
        data_cv_.notify_one();
    }

    // 获取最接近的无人机状态（带超时）
    bool getNearestUAVState(const rclcpp::Time& target_time, 
                          prometheus_msgs::msg::UAVState& state,
                          double max_dt = 0.05) { // 最大时间差50ms
        std::unique_lock<std::mutex> lock(mutex_);
        
        if (uav_state_queue_.empty()) {
            return false;
        }
        
        // 寻找最接近的时间戳
        auto best_match = uav_state_queue_.begin();
        double best_dt = std::abs((target_time - best_match->first).seconds());
        
        for (auto it = uav_state_queue_.begin(); it != uav_state_queue_.end(); ++it) {
            double dt = std::abs((target_time - it->first).seconds());
            if (dt < best_dt) {
                best_dt = dt;
                best_match = it;
            }
        }
        
        // 检查时间差是否在允许范围内
        if (best_dt <= max_dt) {
            state = best_match->second;
            return true;
        }
        
        return false;
    }
};



const int MAX_QUEUE_SIZE = 3;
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
            msg->header.stamp = frame.ros_time; // 使用图像捕获时的ROS时间戳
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



class UAVSubscriber : public rclcpp::Node {
public:

    UAVSubscriber(std::shared_ptr<ThreadSafeData> data_handler) : Node("uav_subscriber"), data_handler_(data_handler) 
        {
        subscription_ = create_subscription<prometheus_msgs::msg::UAVState>(
            "uav1/prometheus/state", 10,
            [this](const prometheus_msgs::msg::UAVState::SharedPtr msg) {
                data_handler_->updateUAVState(*msg, rclcpp::Clock().now());
            });
    }

private:
    rclcpp::Subscription<prometheus_msgs::msg::UAVState>::SharedPtr subscription_;
    std::shared_ptr<ThreadSafeData> data_handler_;
};





std::array<cv::Point2f, 3> matchVertices(const std::array<cv::Point2f, 3>& vertices) {

    std::array<cv::Point2f, 3> matchedVertices;
    
    // 计算三条边的长度
    std::array<float, 3> edgeLengths;
    edgeLengths[0] = cv::norm(vertices[1] - vertices[2]); // 边0对应的是顶点0的对边
    edgeLengths[1] = cv::norm(vertices[0] - vertices[2]); // 边1对应的是顶点1的对边
    edgeLengths[2] = cv::norm(vertices[0] - vertices[1]); // 边2对应的是顶点2的对边

    // 创建边的索引数组，用于排序
    std::array<int, 3> edgeIndices = {0, 1, 2};

    // 按边长降序排序
    std::sort(edgeIndices.begin(), edgeIndices.end(), 
              [&edgeLengths](int a, int b) { return edgeLengths[a] > edgeLengths[b]; });

    // 获取长边和短边的索引
    int longEdgeIndex = edgeIndices[0];  // 最长边的索引
    int shortEdgeIndex = edgeIndices[2]; // 最短边的索引

    std::array<int, 3> oppositeVertex = {0, 1, 2};

    std::array<int, 3> sortedVertexIndices;
    sortedVertexIndices[0] = oppositeVertex[longEdgeIndex];  // 长边对面的点
    sortedVertexIndices[1] = oppositeVertex[shortEdgeIndex]; // 短边对面的点

    // 找出剩下的点
    std::array<bool, 3> used = {false, false, false};
    used[sortedVertexIndices[0]] = true;
    used[sortedVertexIndices[1]] = true;
    for (int i = 0; i < 3; ++i) {
        if (!used[i]) {
            sortedVertexIndices[2] = i;
            break;
        }
    }

    // 构建并返回排序后的顶点数组
    return {
        vertices[sortedVertexIndices[0]],
        vertices[sortedVertexIndices[1]],
        vertices[sortedVertexIndices[2]]
    };
}

// 检测线程（使用图像副本）

void detect_img(ModelSession& model1, ModelSession& model2, 
                std::shared_ptr<ThreadSafeData> data_handler,
                rclcpp::Publisher<prometheus_msgs::msg::Target>::SharedPtr target_pub,
                rclcpp::Publisher<prometheus_msgs::msg::TargetArray>::SharedPtr target_array_pub,
                rclcpp::Node::SharedPtr node) {

    RCLCPP_INFO(rclcpp::get_logger("detect_img"), "Image detect thread started");
    
    const cv::Point3f known_points[3] = {
        cv::Point3f(0, 0, 0),      // 点A
        cv::Point3f(0, -150, 0),   // 点B
        cv::Point3f(-80, 0, 0)     // 点C
    };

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
            
            // 获取与图像时间戳对齐的无人机状态
            prometheus_msgs::msg::UAVState uav_state;
            // cout<<uav_state<<endl;
            bool has_uav_state = data_handler->getNearestUAVState(frame.ros_time, uav_state);

            if (!has_uav_state) {
                RCLCPP_WARN(node->get_logger(), "No UAV state available for image time: %ld.%09ld", 
                           frame.ros_time.seconds(), frame.ros_time.nanoseconds());
            }

            
            if(vertices1[0] == cv::Point2f(0, 0) || vertices2[0] == cv::Point2f(0, 0)) {
                // 未检测到目标
                {
                    std::lock_guard<std::mutex> lock(send_queue_mutex);
                    if (img_send_queue.size() >= MAX_QUEUE_SIZE) {
                        img_send_queue.pop(); // 丢弃最旧的帧
                    }
                    img_send_queue.push(frame);
                }
                send_queue_cv.notify_one();
                continue;
            }

            std::array<cv::Point2f, 3> vertices11 = {vertices1[1],vertices1[2],vertices1[3]};
            std::array<cv::Point2f, 3> vertices22 = {vertices2[1],vertices2[2],vertices2[3]};
            auto matchedLeft = matchVertices(vertices11);
            auto matchedRight = matchVertices(vertices22);

            // 三角化三个3D点
            cv::Point3f p1 = triangulatePoint(matchedLeft[0], matchedRight[0], 
                                    vga_intrinsics, vga_extrinsics);
            cv::Point3f p2 = triangulatePoint(matchedLeft[1], matchedRight[1], 
                                    vga_intrinsics, vga_extrinsics);
            cv::Point3f p3 = triangulatePoint(matchedLeft[2], matchedRight[2], 
                                    vga_intrinsics, vga_extrinsics);

            // 检查点有效性（排除原点）
            if (p1 == cv::Point3f(0,0,0) || p2 == cv::Point3f(0,0,0) || p3 == cv::Point3f(0,0,0)) continue;
            
            // A(0,0,0)  B(0,-150,0)  C(-80,0,0)
            // A'  B'  C'
            // 原始点
            Vector3d origA(0, 0, 0);
            Vector3d origB(0, -150, 0);
            Vector3d origC(-80, 0, 0);
            
            // 测量点 (示例数据，需替换实际数据)
            Eigen::Vector3d A1(p1.x,p1.y, p1.z);
            Eigen::Vector3d B1(p2.x,p2.y, p2.z);
            Eigen::Vector3d C1(p3.x,p3.y, p3.z);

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

            std::cout << std::fixed << std::setprecision(2)<<p1<<"  "<<p2<<"  "<<p3<<"  ";
            std::cout << std::fixed << std::setprecision(2)<<cv::norm(p1-p2)<<"  "<<cv::norm(p1-p3)<<"  "<<cv::norm(p2-p3)<<endl;

            const cv::Scalar RED(0, 0, 255);    // BGR格式: 红色
            const cv::Scalar GREEN(0, 255, 0);  // BGR格式: 绿色
            const cv::Scalar BLUE(255, 0, 0);   // BGR格式: 蓝色
            const cv::Scalar WHITE(255, 255, 255); // 白色


            for (int i = 0; i < 3; i++) {
                // 绘制关键点
                cv::circle(left_copy, matchedLeft[i], 8, 
                        i == 0 ? RED : (i == 1 ? GREEN : BLUE), 
                        -1);  // 实心圆
                
                // 绘制关键点标签
                cv::putText(left_copy, std::to_string(i+1), 
                            matchedLeft[i] + cv::Point2f(10, -10),
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2);
            }

            // 绘制连接线
            cv::line(left_copy, matchedLeft[0], matchedLeft[1], RED, 2);
            cv::line(left_copy, matchedLeft[1], matchedLeft[2], GREEN, 2);
            cv::line(left_copy, matchedLeft[2], matchedLeft[0], BLUE, 2);

            // 2. 在右图绘制关键点和连接线
            for (int i = 0; i < 3; i++) {
                // 绘制关键点
                cv::circle(right_copy, matchedRight[i], 8, 
                        i == 0 ? RED : (i == 1 ? GREEN : BLUE), 
                        -1);  // 实心圆
                
                // 绘制关键点标签
                cv::putText(right_copy, std::to_string(i+1), 
                            matchedRight[i] + cv::Point2f(10, -10),
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2);
            }

            // 绘制连接线
            cv::line(right_copy, matchedRight[0], matchedRight[1], RED, 2);
            cv::line(right_copy, matchedRight[1], matchedRight[2], GREEN, 2);
            cv::line(right_copy, matchedRight[2], matchedRight[0], BLUE, 2);



            // 创建目标消息    target_msg.timestamp.stamp=ros_time
            auto target_msg = std::make_unique<prometheus_msgs::msg::Target>();
            
            // 创建目标数组消息
            auto target_array_msg = std::make_unique<prometheus_msgs::msg::TargetArray>();

            float target_2_cam_x=(p1.x+p2.x)/2*0.001;
            float target_2_cam_y=(p1.y+p2.y)/2*0.001;
            float target_2_cam_z=(p1.z+p2.z)/2*0.001;

            // 1. 目标在相机坐标系中的位置
            Vector3d target_2_cam(target_2_cam_x,target_2_cam_y, target_2_cam_z);

            float cam_2_uav_x=0.15;
            float cam_2_uav_y=0;
            float cam_2_uav_z=0.02;
            Vector3d cam_2_uav(cam_2_uav_x, cam_2_uav_y, cam_2_uav_z);

            auto uav_q4_x=uav_state.attitude_q.x;
            auto uav_q4_y=uav_state.attitude_q.y;
            auto uav_q4_z=uav_state.attitude_q.z;
            auto uav_q4_w=uav_state.attitude_q.w;

            // 3. 无人机在世界坐标系中的位置和姿态
            Vector3d uav_position(uav_state.position[0], uav_state.position[1], uav_state.position[2]);
            Quaterniond uav_attitude(uav_q4_w, uav_q4_x, uav_q4_y, uav_q4_z);



            // // 4. 计算目标在世界坐标系中的位置 - 修改后的实现
            // // 先将目标相对于相机的位置旋转到无人机坐标系
            // Vector3d target_2_cam_rotated = uav_attitude * target_2_cam;
            // // 再加上相机相对于无人机的位置（已经在无人机坐标系中）
            // Vector3d target_in_uav = cam_2_uav + target_2_cam_rotated;
            // // 最后加上无人机在世界坐标系中的位置
            // Vector3d target_world = uav_position + target_in_uav;


            // 4. 计算目标在世界坐标系中的位置
            // target_2_cam   4  3  -2
            // target_in_uav 3*1
            // uav_attitude 4*1
            Vector3d target_in_uav = cam_2_uav + target_2_cam;
            Vector3d target_world = uav_position +  uav_attitude * target_in_uav;

            // 5. 计算目标在世界坐标系中的姿态
            Vector3d cam_2_uav_euler(0, 0, 0); // 根据相机安装角度调整
            Quaterniond cam_2_uav_quat = AngleAxisd(cam_2_uav_euler.z(), Vector3d::UnitZ()) *
                                        AngleAxisd(cam_2_uav_euler.y(), Vector3d::UnitY()) *
                                        AngleAxisd(cam_2_uav_euler.x(), Vector3d::UnitX());

            // Vector3d target_2_cam_rad(yaw, pitch, roll);
            Vector3d target_2_cam_rad(roll, pitch,  yaw);
            Quaterniond target_2_cam_quat = AngleAxisd(target_2_cam_rad.z(), Vector3d::UnitZ()) *
                                            AngleAxisd(target_2_cam_rad.y(), Vector3d::UnitY()) *
                                            AngleAxisd(target_2_cam_rad.x(), Vector3d::UnitX());

            Quaterniond target_world_attitude = uav_attitude * cam_2_uav_quat * target_2_cam_quat;
            Eigen::Vector3d euler = target_world_attitude.toRotationMatrix().eulerAngles(0,1,2); // zyx



            // 填充目标消息
            target_msg->timestamp.stamp = frame.ros_time; // 使用图像时间戳
            target_msg->cx[0] = matchedLeft[0].x/1280;
            target_msg->cy[0] = matchedLeft[0].y/720;
            target_msg->cx[1] = matchedLeft[1].x/1280;
            target_msg->cy[1] = matchedLeft[1].y/720;
            target_msg->cx[2] = matchedLeft[2].x/1280;
            target_msg->cy[2] = matchedLeft[2].y/720;
            cout<<matchedRight[0].x<<"  "<<matchedRight[0].y<<endl;
            cout<<matchedRight[1].x<<"  "<<matchedRight[1].y<<endl;
            cout<<matchedRight[2].x<<"  "<<matchedRight[2].y<<endl;


            target_msg->px=target_world[0];
            target_msg->py=target_world[1];
            target_msg->pz=target_world[2];
 
            target_msg->attitude[0]=euler[0];
            target_msg->attitude[1]=euler[1];
            target_msg->attitude[2]=euler[2];

            target_msg->attitude_q.x=target_world_attitude.x();
            target_msg->attitude_q.y=target_world_attitude.y();
            target_msg->attitude_q.z=target_world_attitude.z();
            target_msg->attitude_q.w=target_world_attitude.w();

            // for(int i = 0;i<50;i++){
            //     target_array[i]=*target_msg;
            // }

            for(int i = 0;i<50;i++){
                target_array_msg->targets[i]=*target_msg;
            }
         
            // target_array_msg->targets=target_array;

            // 发布目标信息
            target_pub->publish(std::move(target_msg));
            target_array_pub->publish(std::move(target_array_msg));
            cout<<"发送成功"<<endl;

            // 将处理后的图像添加到发送队列
            {
                std::lock_guard<std::mutex> lock(send_queue_mutex);
                if (img_send_queue.size() >= MAX_QUEUE_SIZE) {
                    img_send_queue.pop(); // 丢弃最旧的帧
                }
                frame.left=left_copy;
                frame.right=right_copy;
                img_send_queue.push(frame);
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
    using ImageCallback = std::function<void(const cv::Mat& left, const cv::Mat& right, uint64_t cam_timestamp, rclcpp::Time ros_time)>;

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
            running_ = false; // 标记状态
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

            // 记录ROS时间戳
            rclcpp::Time ros_time = rclcpp::Clock().now();
            // rclcpp::Time ros_time = this->now();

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
                callback_(left_img, right_img, left_timestamp,ros_time);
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

    // 创建共享数据处理器
    auto data_handler = std::make_shared<ThreadSafeData>();

    // 创建无人机状态订阅节点
    auto uav_node = std::make_shared<UAVSubscriber>(data_handler);

    // 在独立线程中运行无人机订阅
    std::thread uav_thread([uav_node]() {
        rclcpp::spin(uav_node);
    });

    // 创建发布者
    auto img_publisher = node->create_publisher<sensor_msgs::msg::CompressedImage>("/Mynteye/detect_img", 30);
    auto target_pub = node->create_publisher<prometheus_msgs::msg::Target>("target", 10);
    auto target_array_pub = node->create_publisher<prometheus_msgs::msg::TargetArray>("target_array", 10);

    if (!target_pub) {
        RCLCPP_FATAL(node->get_logger(), "Failed to create target publisher!");
    } else {
        RCLCPP_INFO(node->get_logger(), "target publisher created successfully");
    }

    // 启动图像发送线程
    auto publish_thread = std::make_unique<std::thread>([&]() {
        send_img(img_publisher, node);
    });
    publish_thread->detach();

    MynteyeCamera camera;

    camera.start([&](const cv::Mat& left, const cv::Mat& right, 
                   uint64_t cam_timestamp, rclcpp::Time ros_time) {
        // 添加到检测队列
        {
            std::lock_guard<std::mutex> lock(detect_queue_mutex);
            if (img_detect_queue.size() >= MAX_QUEUE_SIZE) {
                img_detect_queue.pop(); // 丢弃最旧的帧
            }
            ImageFrame frame;
            frame.left = left.clone();
            frame.right = right.clone();
            frame.cam_timestamp = cam_timestamp;
            frame.ros_time = ros_time;
            img_detect_queue.push(frame);
        }
        detect_queue_cv.notify_one();
    });

    
    // 启动检测线程
    auto detect_thread = std::make_unique<std::thread>([&]() {
        detect_img(model1, model2, data_handler, target_pub, target_array_pub, node);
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

    // 通知所有线程退出
    {
        std::lock_guard<std::mutex> lock(detect_queue_mutex);
    }
    detect_queue_cv.notify_one();
    
    {
        std::lock_guard<std::mutex> lock(send_queue_mutex);
    }
    send_queue_cv.notify_one();
    
    // 等待线程退出
    if (detect_thread && detect_thread->joinable()) {
        detect_thread->join();
    }
    if (publish_thread && publish_thread->joinable()) {
        publish_thread->join();
    }
    
    rclcpp::shutdown();
    uav_thread.join();
    return 0;
}
