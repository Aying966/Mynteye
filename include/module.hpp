#ifndef MYNTEYE_MODULE_HPP
#define MYNTEYE_MODULE_HPP

#include <iostream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>


#include <opencv2/cudaimgproc.hpp> 
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp> 



#include <functional>

#include <mynteyed/camera.h>
#include <mynteyed/utils.h>
#include <mynteyed/device/image.h>
#include "mynteyed/util/rate.h"

#include "util/cam_utils.h"
#include "util/counter.h"
#include "util/cv_painter.h"
#include <opencv2/core/cuda.hpp>
// yolo识别的函数
#include <onnxruntime_cxx_api.h>
//#include <cuda_provider_factory.h>
using namespace mynteyed;
using namespace mynteyed::util;
using namespace std;
using namespace cv;

MYNTEYE_USE_NAMESPACE 


// 全局相机参数
extern StreamIntrinsics vga_intrinsics;
extern StreamExtrinsics vga_extrinsics;
static cv::Mat cv_in_left, cv_in_right,cv_in_left_inv,cv_in_right_inv;
struct ModelSession;
extern Ort::Env env;

cv::Point3f convertTo3D(
    const cv::Point2f& point2d,
    const cv::Mat& depth,
    const StreamIntrinsics& intrinsics
);

void compareMethods(const cv::Point3f& tri, const cv::Point3f& depth, const string& name);


// 模型会话结构体
struct ModelSession {
    Ort::Session session{nullptr}; // 使用nullptr初始化
    int input_w = 0;
    int input_h = 0;
    int output_h = 0;
    int output_w = 0;
    std::vector<std::string> input_names_str;  // 存储名称字符串
    std::vector<std::string> output_names_str; // 存储名称字符串
    std::vector<const char*> input_names;      // 指向字符串的指针
    std::vector<const char*> output_names;
};


void load_model(const std::string& model_path, ModelSession& model);
cv::Point3f triangulatePoint(
    const cv::Point2f& pt_left,   // 左相机图像点
    const cv::Point2f& pt_right,  // 右相机图像点
    const StreamIntrinsics& intrinsics,
    const StreamExtrinsics& extrinsics
);

void Z_ONNX(cv::Mat& frame, ModelSession& model, vector<cv::Rect>& boxes, std::vector<int>& indexes);
void window_detection(
        cv::Mat& frame,
        vector<cv::Rect>& boxes, 
        std::vector<int>& indexes,
        cv::Point2f vertices[4]);
std::array<cv::Point2f, 4> key_point_detection(
        cv::Mat& frame,
        ModelSession& model1,
        ModelSession& model2);
#endif
