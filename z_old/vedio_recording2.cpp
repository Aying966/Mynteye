#include <iostream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <functional>
#include <chrono>
#include <mutex>
#include <queue>

#include <mynteyed/camera.h>
#include <mynteyed/utils.h>
#include <mynteyed/device/image.h>
#include "mynteyed/util/rate.h"

#include "util/cam_utils.h"
#include "util/counter.h"
#include "util/cv_painter.h"

#include <thread>
#include <atomic>

using namespace mynteyed;
using namespace mynteyed::util;
using namespace std;
using namespace cv;

MYNTEYE_USE_NAMESPACE 

// 帧数据结构
struct FrameData {
    cv::Mat left;
    cv::Mat right;
    int64_t timestamp;  // 时间戳（毫秒）
};

// 全局变量
std::atomic<bool> isRecording(false);
std::atomic<bool> isRunning(true);
std::mutex frameQueueMutex;
std::queue<FrameData> frameQueue;
const int frame_width = 2560/2;
const int frame_height = 720;
const int codec = VideoWriter::fourcc('M','J','P','G');
const double fps = 30.0;

// 视频合成函数
void saveVideoFromFrames() {
    std::queue<FrameData> localQueue;
    
    // 锁定并获取所有帧
    {
        std::lock_guard<std::mutex> lock(frameQueueMutex);
        localQueue = std::move(frameQueue);
    }

    if (localQueue.empty()) {
        cout << "没有帧可保存" << endl;
        return;
    }

    // 获取第一个时间戳作为文件名
    int64_t firstTimestamp = localQueue.front().timestamp;
    string left_path = "/home/jetson/Mynteye/A_project/outputs/left/recording_" + to_string(firstTimestamp) + ".avi";
    string right_path = "/home/jetson/Mynteye/A_project/outputs/right/recording_" + to_string(firstTimestamp) + ".avi";

    VideoWriter left_writer, right_writer;
    left_writer.open(left_path, codec, fps, Size(frame_width, frame_height));
    right_writer.open(right_path, codec, fps, Size(frame_width, frame_height));
    
    if (!left_writer.isOpened() || !right_writer.isOpened()) {
        cerr << "无法创建视频文件" << endl;
        return;
    }

    int frameCount = 0;
    while (!localQueue.empty()) {
        FrameData frame = localQueue.front();
        localQueue.pop();
        
        left_writer.write(frame.left);
        right_writer.write(frame.right);
        frameCount++;
    }

    left_writer.release();
    right_writer.release();
    
    cout << "视频保存完成，共 " << frameCount << " 帧" << endl;
    cout << "左眼视频路径: " << left_path << endl;
    cout << "右眼视频路径: " << right_path << endl;
}

// 命令处理线程
void commandHandler() {
    std::string command;
    while (isRunning) {
        std::getline(std::cin, command);
        
        if (command == "start") {
            if (!isRecording) {
                isRecording = true;
                // 清空之前的帧队列
                std::lock_guard<std::mutex> lock(frameQueueMutex);
                while (!frameQueue.empty()) frameQueue.pop();
                cout << "开始记录帧..." << endl;
            } else {
                cout << "已经在记录中" << endl;
            }
        } else if (command == "stop") {
            if (isRecording) {
                isRecording = false;
                cout << "停止记录，正在合成视频..." << endl;
                saveVideoFromFrames();
            } else {
                cout << "没有正在进行的记录" << endl;
            }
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
    params.framerate = 30;
    params.dev_mode = DeviceMode::DEVICE_COLOR;
    params.color_mode = ColorMode::COLOR_RECTIFIED;
    params.stream_mode = StreamMode::STREAM_2560x720;
    params.colour_depth_value = 5000;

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

    // 启动命令处理线程
    std::thread cmd_thread(commandHandler);
    cmd_thread.detach();

    Rate rate(params.framerate);
    util::Counter counter(params.framerate);
    auto colorize = cam.GetColorizer();

    for(;;) {
        cam.WaitForStream();

        // 获取图像
        auto left_data = cam.GetStreamData(ImageType::IMAGE_LEFT_COLOR);
        auto right_data = cam.GetStreamData(ImageType::IMAGE_RIGHT_COLOR);
       
        if(!left_data.img || !right_data.img) continue;

        cv::Mat left = left_data.img->To(ImageFormat::COLOR_BGR)->ToMat();
        cv::Mat right = right_data.img->To(ImageFormat::COLOR_BGR)->ToMat();

        // 获取当前时间戳
        auto now = chrono::system_clock::now();
        auto timestamp = chrono::duration_cast<chrono::milliseconds>(now.time_since_epoch()).count();

        if (isRecording) {
            FrameData frame;
            frame.left = left.clone();
            frame.right = right.clone();
            frame.timestamp = timestamp;
            
            std::lock_guard<std::mutex> lock(frameQueueMutex);
            frameQueue.push(frame);
        }
    
        // 检查程序是否应退出
        if (!isRunning) break;

        counter.Update();
        // 短暂休眠，避免CPU占用过高
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // 释放资源
    cam.Close();
    counter.PrintCountInfo();
    destroyAllWindows();

    return 0; 
}