#include <iostream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>



#include <mynteyed/camera.h>
#include <mynteyed/utils.h>
#include <mynteyed/device/image.h>
#include <util/rate.h>

#include <util/cam_utils.h>
#include <util/counter.h>
#include <util/cv_painter.h>
#include <opencv2/core/cuda.hpp>

using namespace mynteyed;
using namespace mynteyed::util;
using namespace std;
using namespace cv;

MYNTEYE_USE_NAMESPACE 


// 全局相机参数


int main(int argc, char** argv) {

	// 初始化相机
    Camera cam;
    StreamIntrinsics vga_intrinsics;
    StreamExtrinsics vga_extrinsics;
    cv::Mat cv_in_left, cv_in_right,cv_in_left_inv,cv_in_right_inv;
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
    int Not_imu=0;
    

    Rate rate(params.framerate);                // 创建帧率对象
    util::Counter counter(params.framerate);    // 创建计数器
    auto colorize = cam.GetColorizer();         // 获取颜色化器

    double time=0;
    bool show_time=false;

    for(;;) {
        cam.WaitForStream();

        // 获取图像
        auto left_data = cam.GetStreamData(ImageType::IMAGE_LEFT_COLOR);
        auto right_data = cam.GetStreamData(ImageType::IMAGE_RIGHT_COLOR);

        if(!left_data.img || ! right_data.img){
            if(!left_data.img)Not_left++;
            if(!right_data.img)Not_right++;
            // cout<<Not_left<<"  "<<Not_right<<endl;
            continue;
        }

        cv::Mat left = left_data.img->To(ImageFormat::COLOR_BGR)->ToMat();
        cv::Mat right = right_data.img->To(ImageFormat::COLOR_BGR)->ToMat();

        cv::imshow("left",left);
        cv::imshow("right",right);
       

        // 按键处理
        int key = waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;
        if (key=='s') {
            cv::imwrite("../output/left2.png",left);
            cv::imwrite("../output/right2.png",right);
            cout<<"已保存"<<endl;
        }
        counter.Update();
        time+=1.0/counter.fps(); 
    }
    // 释放资源
    cam.Close();
    counter.PrintCountInfo();
    destroyAllWindows();

    return 0; 
}
