#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <functional>

#include <mynteyed/camera.h>
#include <mynteyed/utils.h>
#include <mynteyed/device/image.h>

#include "util/cam_utils.h"
#include "util/counter.h"
#include "util/cv_painter.h"

// yolo识别的函数
#include <onnxruntime_cxx_api.h>

using namespace mynteyed;
using namespace mynteyed::util;
using namespace std;
using namespace cv;

MYNTEYE_USE_NAMESPACE 

// 全局相机参数
StreamIntrinsics vga_intrinsics;
StreamExtrinsics vga_extrinsics;
static cv::Mat cv_in_left, cv_in_right,cv_in_left_inv,cv_in_right_inv;

auto convertTo3D = [](const cv::Point2f& point2d, const cv::Mat& depth, 
                     const StreamIntrinsics& intrinsics) {
    // 确保坐标在图像范围内
    int x = cvRound(point2d.x);
    int y = cvRound(point2d.y);
    if (x < 0 || x >= depth.cols || y < 0 || y >= depth.rows) {
        return cv::Point3f(NAN, NAN, NAN);
    }

    // 获取深度值（原始值为毫米）
    ushort depth_mm = depth.at<ushort>(y, x);
    if (depth_mm == 0) {
        return cv::Point3f(NAN, NAN, NAN);
    }

    // 坐标转换
    float fx = intrinsics.left.fx;
    float fy = intrinsics.left.fy;
    float cx = intrinsics.left.cx;
    float cy = intrinsics.left.cy;

    return cv::Point3f(
        (x - cx) * depth_mm / fx,
        (y - cy) * depth_mm / fy,
        depth_mm
    );
};

void compareMethods(const cv::Point3f& tri, const cv::Point3f& depth, const string& name) {
    float diff_x = fabs(tri.x - depth.x);
    float diff_y = fabs(tri.y - depth.y);
    float diff_z = fabs(tri.z - depth.z);
    
    cout << name << "差异: "
         << "X差 " << diff_x << "mm, "
         << "Y差 " << diff_y << "mm, "
         << "Z差 " << diff_z << "mm" << endl;
}

cv::Point3f triangulatePoint(
    const cv::Point2f& pt_left,   // 左相机图像点
    const cv::Point2f& pt_right,  // 右相机图像点
    const StreamIntrinsics& intrinsics,
    const StreamExtrinsics& extrinsics
) {
    float fx = intrinsics.left.fx;
    float fy = intrinsics.left.fy;
    float cx = intrinsics.left.cx;
    float cy = intrinsics.left.cy;

    // 基线（Baseline），即左右相机之间的平移量（单位：毫米）
    float baseline = extrinsics.translation[0];  // 通常取 extrinsics.translation[0]

    // 计算视差（disparity）
    float disparity = pt_left.x - pt_right.x;

    // 如果视差 <= 0，说明匹配错误，返回无效点
    if (disparity <= 0) {
        return cv::Point3f(0, 0, 0);
    }

    // 计算深度 Z
    float Z = (fx * baseline) / disparity;

    // 计算 X, Y
    float X = (pt_left.x - cx) * Z / fx;
    float Y = (pt_left.y - cy) * Z / fy;

    return cv::Point3f(X, Y, Z);
}

void Z_YOLO_test(cv::Mat& frame, Ort::Session& session_) {

    // 1. 静态变量初始化（只执行一次）
    static std::vector<std::string> input_node_names;   // 输入节点名称
    static std::vector<std::string> output_node_names; // 输出节点名称
    static int input_w = 0, input_h = 0, output_h = 0, output_w = 0; //  输入输出尺寸
    static bool inited = false;                     // 是否初始化

    if (!inited) {
        Ort::AllocatorWithDefaultOptions allocator; // 分配器
        auto input_name = session_.GetInputNameAllocated(0, allocator); // 获取输入节点名称
        input_node_names.push_back(input_name.get());   // 输入节点名称
        auto input_dims = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(); // 获取输入维度
        input_w = input_dims[3]; // 宽度
        input_h = input_dims[2]; // 高度

        auto out_name = session_.GetOutputNameAllocated(0, allocator);  // 获取输出节点名称
        output_node_names.push_back(out_name.get());                    // 输出节点名称
        auto output_dims = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(); // 获取输出维度
        output_h = output_dims[1];  // 高度
        output_w = output_dims[2];  // 宽度
        inited = true;  
    }

    // 2. 图像预处理
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(input_w, input_h)); // 调整图像大小
    cv::Mat blob = cv::dnn::blobFromImage(resized, 1 / 255.0, cv::Size(), cv::Scalar(), true, false);   // 归一化
    // 为什么要归一化：
    // 1. 提高模型的收敛速度：归一化可以使得输入数据的分布更加均匀，从而加快模型的收敛速度。
    // 2. 减少数值范围：归一化可以将输入数据的数值范围缩小到一个较小的范围内，避免数值过大或过小导致的计算不稳定。
    // 3. 提高模型的鲁棒性：归一化可以使得模型对输入数据的变化更加鲁棒，从而提高模型的泛化能力。

    // 怎么归一化的：
    // 1. 将图像的像素值从[0, 255]范围缩放到[0, 1]范围内。
    // 2. 将图像的通道顺序从BGR转换为RGB。
    // 3. 将图像的通道顺序从HWC转换为CHW。
    // 4. 将图像的通道顺序从HWC转换为NCHW。


    // 3. 推理
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);   // 创建内存信息
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(  
        memory_info, blob.ptr<float>(), blob.total(), 
        std::array<int64_t, 4>{1, 3, input_h, input_w}.data(), 4);      // 创建输入张量

    // Convert std::vector<std::string> to std::vector<const char*>
    std::vector<const char*> input_node_names_cstr, output_node_names_cstr; // 输入输出节点名称
    for (const auto& s : input_node_names) input_node_names_cstr.push_back(s.c_str());  // 输入节点名称
    for (const auto& s : output_node_names) output_node_names_cstr.push_back(s.c_str());    // 输出节点名称

    auto ort_outputs = session_.Run(Ort::RunOptions{ nullptr },     // 运行推理
        input_node_names_cstr.data(), &input_tensor, 1, output_node_names_cstr.data(), 1);  

    // 后处理
    const float* pdata = ort_outputs[0].GetTensorMutableData<float>();  // 获取输出数据
    cv::Mat dout(output_h, output_w, CV_32F, (float*)pdata);    // 转换为cv::Mat
    cv::Mat det_output = dout.t();  // 转置，行列互换

    std::vector<cv::Rect> boxes;    // 检测框
    std::vector<float> confidences; // 置信度

    float scale_x = frame.cols / (float)input_w; // 宽度缩放比例
    float scale_y = frame.rows / (float)input_h; // 高度缩放比例

    for (int i = 0; i < det_output.rows; i++) { // 遍历输出
        float conf = det_output.at<float>(i, 4); // 置信度
        if (conf > 0.25) {
            float cx = det_output.at<float>(i, 0);  // 中心点x坐标
            float cy = det_output.at<float>(i, 1);  // 中心点y坐标
            float ow = det_output.at<float>(i, 2);  // 宽度
            float oh = det_output.at<float>(i, 3);  // 高度
            int x = static_cast<int>((cx - 0.5 * ow) * scale_x);    // 左上角x坐标
            int y = static_cast<int>((cy - 0.5 * oh) * scale_y);    // 左上角y坐标
            int width = static_cast<int>(ow * scale_x);     // 宽度
            int height = static_cast<int>(oh * scale_y);    // 高度
            boxes.emplace_back(x, y, width, height);        // 添加检测框
            confidences.push_back(conf);                    // 添加置信度
        }
    }

    std::vector<int> indexes;           // 存储索引
    cv::dnn::NMSBoxes(boxes, confidences, 0.25, 0.45, indexes); // 非极大值抑制

    for (int idx : indexes) {       // 遍历索引
        cv::rectangle(frame, boxes[idx], cv::Scalar(0, 255, 0), 2); // 绘制检测框
        std::string label = cv::format("Conf: %.2f", confidences[idx]); //  // 标签
        cv::putText(frame, label, cv::Point(boxes[idx].x, boxes[idx].y - 10), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2); // 绘制标签
    }
}

int main(int argc, char** argv) {
    // 初始化相机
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
        params.ir_depth_only = true;

        // Infrared intensity: 0(default), [0,10]
        params.ir_intensity = 10;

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
    int Not_depth=0;
    

    auto depth_info = [](
        const cv::Mat &depth, const cv::Point &point, const std::uint32_t &n,
            double X, double Y, double Z) {
      std::ostringstream os;
      os << "depth pos(" << n << "): [" << point.y << ", " << point.x << "]"
        << " camera pos: [" << X << ", " << Y
        << ", " << Z << "]" << ", unit: mm";
      return os.str();
    };


    util::Counter counter(params.framerate);    // 创建计数器
    auto colorize = cam.GetColorizer();         // 获取颜色化器

    double time=0;
    bool show_time=false;

    // 加载模型
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ONNXRuntimeDemo");
    Ort::Session session(env, "/home/robot/A_ROS2/A_project/runs/weights/carton.onnx", Ort::SessionOptions{});

    for(;;) {
        cam.WaitForStream();

        // 获取图像
        auto left_data = cam.GetStreamData(ImageType::IMAGE_LEFT_COLOR);
        auto right_data = cam.GetStreamData(ImageType::IMAGE_RIGHT_COLOR);
        auto image_depth = cam.GetStreamData(ImageType::IMAGE_DEPTH);
        

        if(!left_data.img || ! right_data.img || !image_depth.img){
            if(!left_data.img)Not_left++;
            if(!right_data.img)Not_right++;
            if(!image_depth.img)Not_depth++;
            cout<<Not_left<<"  "<<Not_right<<"  "<<Not_depth<<endl;
            continue;
        }

        cv::Mat left = left_data.img->To(ImageFormat::COLOR_BGR)->ToMat();
        
        Z_YOLO_test(left, session);




        cv::Mat right = right_data.img->To(ImageFormat::COLOR_BGR)->ToMat();
        auto &&depth_raw = image_depth.img->To(ImageFormat::DEPTH_RAW);
        auto &&depth_color =
            colorize->Process(depth_raw, ImageFormat::DEPTH_BGR)->ToMat();

        cv::imshow("Depth Camera", depth_color);

        cv::Point2f center_left(left.cols / 2, left.rows / 2);
        cv::circle(left, center_left, 5, cv::Scalar(0, 0, 255), -1);
        cv::Point2f center_right(right.cols / 2, right.rows / 2);
        cv::circle(right, center_right, 5, cv::Scalar(0, 0, 255), -1);
        cv::Point2f center_depth(depth_color.cols / 2, depth_color.rows / 2);
        cv::circle(depth_color, center_depth, 5, cv::Scalar(0, 0, 255), -1);

        // 获取中心点的深度值
        int center_y = center_depth.y;
        int center_x = center_depth.x;
        ushort center_depth_value = depth_raw->ToMat().at<ushort>(center_y, center_x);
        // 获取中心点的三维坐标
        cv::Point3f center_point = convertTo3D(center_depth, depth_raw->ToMat(), vga_intrinsics);

        cv::imshow("Left Camera", left);
        cv::imshow("Right Camera", right);
        cv::imshow("Depth Camera", depth_color);
        // 按键处理
        int key = waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;
        if (key=='s') {
            cv::imwrite("../output/left2.png",left);
            cv::imwrite("../output/right2.png",right);
            cv::imwrite("../output/depth2.png",depth_color);
            cout<<"已保存"<<endl;
        }

        // 每两秒显示一次
        if (counter.count() % (params.framerate) == 0) {    // 因为开了红外且需要图像。帧率砍半
            // cout << "图像尺寸:" << left.size() <<right.size()<<depth_color.size()<<endl;
            cout << "当前帧率: " << counter.fps() << " FPS, 运行时长: " << time << " 秒" << endl;
            //cout << "深度点: " << depth_point << endl;
            cout << "中心点 (" << center_x << ", " << center_y << ") 深度值: "
                    << center_depth_value << " mm" <<" 三维坐标："<< center_point<<endl;
            // 输出时间戳以便同步   frame_id    timestamp    exposure_time
            if(left_data.img_info){
                std::uint16_t frame_id = left_data.img_info->frame_id;
                std::uint32_t timestamp = left_data.img_info->timestamp;
                cout << "左图像信息: " << frame_id <<" "<< timestamp <<" "<<left_data.img_info->exposure_time <<endl;
            }else
                cout<<"左图像信息不可用（img_info为NULL）"<<endl;
            if(right_data.img_info)
                cout << "右图像信息: " << right_data.img_info->frame_id <<" "<< right_data.img_info->timestamp <<" "<<right_data.img_info->exposure_time <<endl;
            else
                cout<<"右图像信息不可用（img_info为NULL）"<<endl;
            if(image_depth.img_info)
                cout << "深度图像信息: " << image_depth.img_info->frame_id <<" "<< image_depth.img_info->timestamp <<" "<<image_depth.img_info->exposure_time <<endl;
            else
                cout<<"深度图像信息不可用（img_info为NULL）"<<endl;
        }
        counter.Update();
        time+=1.0/counter.fps();
    }

    // 释放资源
    cam.Close();
    destroyAllWindows();

    return 0;
}
