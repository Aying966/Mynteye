// 从 "/home/robot/A_ROS2/A_project/datasets/carton/images/2/" 中依次读取图片
// ONNX模型为 "/home/robot/A_ROS2/A_project/runs/weights/carton.onnx"
// 调用函数 Z_ONNX ，对图片进行识别，框选识别结果，展示imshow
// 等待按键，若按键为d，则下一张；若按键为a，则上一张；若按键为s，则保存roi到 "/home/robot/A_ROS2/A_project/outputs/roi/"，命名为1，2，3... .png

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "module.hpp" // 假设Z_ONNX声明在这里
#include <onnxruntime_cxx_api.h>

namespace fs = std::filesystem;
using namespace std;
using namespace cv;

int main() {
    string img_dir = "/home/robot/A_ROS2/A_project/datasets/carton/images/3/";
    string onnx_1 = "/home/robot/A_ROS2/A_project/runs/weights/carton.onnx";
    string onnx_2 = "/home/robot/A_ROS2/A_project/runs/weights/black_rect.onnx";

    // 读取所有图片路径
    vector<string> img_files;
    for (const auto& entry : fs::directory_iterator(img_dir)) {
        if (entry.is_regular_file()) {
            string ext = entry.path().extension().string();
            if (ext == ".jpg" || ext == ".png" || ext == ".jpeg" || ext == ".bmp")
                img_files.push_back(entry.path().string());
        }
    }
    sort(img_files.begin(), img_files.end());
    if (img_files.empty()) {
        cout << "No images found!" << endl;
        return 0;
    }

    // ONNX初始化
    Ort::Env env1(ORT_LOGGING_LEVEL_WARNING, "roi");
    Ort::SessionOptions session_options1;
    Ort::Session session1(env1, onnx_1.c_str(), session_options1);
    Ort::Env env2(ORT_LOGGING_LEVEL_WARNING, "roi");
    Ort::SessionOptions session_options2;
    Ort::Session session2(env2, onnx_2.c_str(), session_options2);

    int idx = 0;
    while (true) {
        Mat img = imread(img_files[idx]);
        if (img.empty()) {
            cout << "Failed to load: " << img_files[idx] << endl;
            continue;
        }

        // 识别并画框
        vector<cv::Rect> boxes1,boxes2;
        std::vector<int> indexes1,indexes2;
        Z_ONNX(img, session1, boxes1,indexes1);  
        for (int idx_1 : indexes1) {
            cv::rectangle(img, boxes1[idx_1], cv::Scalar(0, 0, 255), 2); // 绘制检测框
            cv::Rect roi = boxes1[idx_1] & cv::Rect(0, 0, img.cols, img.rows);
            if (roi.width > 0 && roi.height > 0) {
                Mat roi_img = img(roi).clone();
                Z_ONNX(roi_img, session2, boxes2,indexes2);  
                for (int idx_2 : indexes2) {
                    // 将boxes2的坐标映射回原图
                    cv::Rect rect_on_img = boxes2[idx_2] + roi.tl();
                    cv::rectangle(img, rect_on_img, cv::Scalar(0, 255, 0), 2); 
                }
            }
        }  
        imshow("detect", img);
        int key = waitKey(0);
        if (key == 'd') { // 下一张
            idx = (idx + 1) % img_files.size();
        } else if (key == 'a') { // 上一张
            idx = (idx - 1 + img_files.size()) % img_files.size();
        } else if (key == 27 || key == 'q') { // ESC或q退出
            break;
        }
    }
    destroyAllWindows();
    return 0;
}
