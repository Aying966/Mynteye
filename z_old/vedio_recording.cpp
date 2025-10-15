#include <iostream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <functional>

#include <mynteyed/camera.h>
#include <mynteyed/utils.h>
#include <mynteyed/device/image.h>
#include "mynteyed/util/rate.h"

#include "util/cam_utils.h"
#include "util/counter.h"
#include "util/cv_painter.h"


#include <thread>
#include <atomic>

std::atomic<bool> isRecording(false);
std::atomic<bool> isRunning(true);

using namespace mynteyed;
using namespace mynteyed::util;
using namespace std;
using namespace cv;

MYNTEYE_USE_NAMESPACE 

// 视频录制相关变量
bool is_recording = false;
VideoWriter left_writer, right_writer;
int video_index = 0;
const int frame_width = 2560/2;  // 根据相机分辨率修改
const int frame_height = 720;
const int codec = VideoWriter::fourcc('M','J','P','G');  // 编解码器
const double fps = 30.0;

// 命令处理线程
void commandHandler() {
    std::string command;
    while (isRunning) {
        std::getline(std::cin, command);
        
        if (command == "start") {
            isRecording = true;

            // 开始录制
            auto now = chrono::system_clock::now();
            auto timestamp = chrono::duration_cast<chrono::milliseconds>(now.time_since_epoch()).count();
            
            string left_path = "/home/jetson/Mynteye/A_project/outputs/left/recording_" + to_string(timestamp) + ".avi";
            string right_path = "/home/jetson/Mynteye/A_project/outputs/right/recording_" + to_string(timestamp) + ".avi";

            left_writer.open(left_path, codec, fps, Size(frame_width, frame_height));
            right_writer.open(right_path, codec, fps, Size(frame_width, frame_height));
            
            if(left_writer.isOpened() && right_writer.isOpened()) {
                is_recording = true;
                cout << "开始录制：" << left_path << endl;
            }
        } else if (command == "stop") {
            // 停止录制
            left_writer.release();
            right_writer.release();
            is_recording = false;
            cout << "停止录制，视频已保存" << endl;
        } else if (command == "exit" || command == "quit") {
            isRunning = false;
            std::cout << "程序退出" << std::endl;
        } else {
            std::cout << "无效命令，可用命令: start, stop, exit" << std::endl;
        }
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
        params.dev_mode = DeviceMode::DEVICE_COLOR;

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
        // params.ir_depth_only = true;

        // Infrared intensity: 0(default), [0,10]
        // params.ir_intensity = 10;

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

    cout << "Press ESC/Q on Windows to terminate" << endl;

    cam.EnableMotionDatas();
    cam.EnableImageInfo(true);

    int Not_left=0;
    int Not_right=0;
    int Not_depth=0;
    int Not_imu=0;
    

    auto depth_info = [](
        const cv::Mat &depth, const cv::Point &point, const std::uint32_t &n,
            double X, double Y, double Z) {
      std::ostringstream os;
      os << "depth pos(" << n << "): [" << point.y << ", " << point.x << "]"
        << " camera pos: [" << X << ", " << Y
        << ", " << Z << "]" << ", unit: mm";
      return os.str();
    };

    Rate rate(params.framerate);                // 创建帧率对象
    util::Counter counter(params.framerate);    // 创建计数器
    auto colorize = cam.GetColorizer();         // 获取颜色化器

    double time=0;
    bool show_time=false;

    // 启动命令处理线程
    std::thread cmd_thread(commandHandler);
    cmd_thread.detach();
    for(;;) {
        cam.WaitForStream();

        // 获取图像
        auto left_data = cam.GetStreamData(ImageType::IMAGE_LEFT_COLOR);
        auto right_data = cam.GetStreamData(ImageType::IMAGE_RIGHT_COLOR);
       
        if(!left_data.img || ! right_data.img)continue;

        cv::Mat left = left_data.img->To(ImageFormat::COLOR_BGR)->ToMat();
        cv::Mat right = right_data.img->To(ImageFormat::COLOR_BGR)->ToMat();

        if(is_recording) {
            left_writer.write(left);
            right_writer.write(right);
        }
    
        // 检查程序是否应退出
        if (!isRunning) break;

        counter.Update();
        time+=1.0/counter.fps(); 
        // 短暂休眠，避免CPU占用过高
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    // 释放资源
    cam.Close();
    counter.PrintCountInfo();
    destroyAllWindows();

    return 0; 
}
