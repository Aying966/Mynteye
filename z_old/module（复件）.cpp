#include<module.hpp>

StreamIntrinsics vga_intrinsics;        // 定义
StreamExtrinsics vga_extrinsics;


cv::Point3f convertTo3D(
        const cv::Point2f& point2d,
        const cv::Mat& depth,
        const StreamIntrinsics& intrinsics){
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
}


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

void Z_ONNX(cv::Mat& frame, Ort::Session& session_, vector<cv::Rect>& boxes, std::vector<int>& indexes) {

    boxes.clear();
    indexes.clear();

    // 1. 静态变量初始化（只执行一次）
    std::vector<std::string> input_node_names;   // 输入节点名称
    std::vector<std::string> output_node_names; // 输出节点名称
    int input_w = 0, input_h = 0, output_h = 0, output_w = 0; //  输入输出尺寸
    bool inited = false;                     // 是否初始化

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

    // std::vector<cv::Rect> boxes;    // 检测框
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

    // std::vector<int> indexes;           // 存储索引
    cv::dnn::NMSBoxes(boxes, confidences, 0.25, 0.45, indexes); // 非极大值抑制

    for (int idx : indexes) {       // 遍历索引
        cv::rectangle(frame, boxes[idx], cv::Scalar(0, 255, 0), 2); // 绘制检测框
        std::string label = cv::format("Conf: %.2f", confidences[idx]); //  // 标签
        cv::putText(frame, label, cv::Point(boxes[idx].x, boxes[idx].y - 10), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2); // 绘制标签
    }
    for (auto& box : boxes) {
        box = box & cv::Rect(0, 0, frame.cols, frame.rows);
    }
}
std::array<cv::Point2f, 2> key_point_detection(
        cv::Mat& frame,
        Ort::Session& session1,
        Ort::Session& session2){
    std::array<cv::Point2f, 2> vertices;
    
    vector<cv::Rect> boxes1,boxes2;
    std::vector<int> indexes1,indexes2;
    Z_ONNX(frame, session1,boxes1,indexes1);
    for (int idx_1 : indexes1) {
        cv::rectangle(frame, boxes1[idx_1], cv::Scalar(0, 0, 255), 2); // 绘制检测框
        cv::Rect roi = boxes1[idx_1] & cv::Rect(0, 0, frame.cols, frame.rows);
        if (roi.width > 0 && roi.height > 0) {
            Mat roi_img = frame(roi).clone();
            cv::imshow("ROI Image", roi_img); // 显示ROI图像
            Z_ONNX(roi_img, session2, boxes2,indexes2); 
            int save_idx= 0; 
            for (int idx_2 : indexes2) {
                save_idx +=1;
                // 将boxes2的坐标映射回原图
                cv::Rect rect_on_img = boxes2[idx_2] + roi.tl();
                cv::rectangle(frame, rect_on_img, cv::Scalar(0, 255, 0), 2); 
                // 计算中心点
                cv::Point2f center = (rect_on_img.tl() + rect_on_img.br()) * 0.5;
                // 将中心点存储到vertices中
                if (save_idx == 1) {
                    vertices[0] = center; // 左侧检测框的中心点
                } else {
                    vertices[1] = center; // 右侧检测框的中心点
                }
                // 在图像上绘制中心点
                cv::circle(frame, center, 2, cv::Scalar(0, 255, 0), -1); // 绘制中心点
            }
        }
    }  
    return vertices;
}

void window_detection(
        cv::Mat& frame,
        vector<cv::Rect>& boxes, 
        std::vector<int>& indexes,
        cv::Point2f vertices[4]){

    for (int idx : indexes) {
        cv::Rect roi_rect = boxes[idx];
        cv::Rect roi_rect_valid = roi_rect & cv::Rect(0, 0, frame.cols, frame.rows);
        if (roi_rect_valid.width <= 0 || roi_rect_valid.height <= 0) continue;

        // 1. 获取ROI并灰度化
        cv::Mat roi = frame(roi_rect_valid).clone();
        cv::Mat roi_gray;
        cv::cvtColor(roi, roi_gray, cv::COLOR_BGR2GRAY);

        // 2. 二值化
        cv::Mat roi_binary;
        cv::threshold(roi_gray, roi_binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        // 3. 轮廓图
        std::vector<std::vector<cv::Point>> contours;
        std::vector<std::vector<cv::Point>> contours_keep;
        cv::findContours(roi_binary, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        cv::Mat roi_contour = cv::Mat::zeros(roi_binary.size(), roi_binary.type());
        cv::drawContours(roi_contour, contours, -1, cv::Scalar(255), 1, cv::LINE_8);

        cv::Mat roi_binary_keep = cv::Mat::zeros(roi_binary.size(), roi_binary.type());
        double total_area = roi.cols * roi.rows;
        for(size_t i = 0; i < contours.size(); ++i) {
            if (contours[i].size() < 5) continue;
            if(cv::contourArea(contours[i]) / total_area < 0.01){
                contours_keep.push_back(contours[i]);
            }
        }
        for(size_t i = 0; i < contours_keep.size(); ++i) {
            cv::drawContours(roi_binary_keep, contours_keep, i, cv::Scalar(255), cv::FILLED);
        }

        // 5. 计算右侧拼接区域的总高度
        int total_height = roi_binary.rows * 3;
        int x_offset = roi_rect.x + roi_rect.width;
        int y_offset = roi_rect.y;

        // 6. 检查右侧是否越界，扩展原图
        int need_width = x_offset + roi_binary.cols;
        int need_height = std::max(frame.rows, y_offset + total_height);
        if (need_width > frame.cols || need_height > frame.rows) {
            int new_width = std::max(frame.cols, need_width);
            int new_height = std::max(frame.rows, need_height);
            cv::Mat extended;
            if (frame.channels() == 3)
                extended = cv::Mat::zeros(new_height, new_width, CV_8UC3);
            else
                extended = cv::Mat::zeros(new_height, new_width, frame.type());
            frame.copyTo(extended(cv::Rect(0, 0, frame.cols, frame.rows)));
            frame = extended;
        }

        // 7. 粘贴三种图像
        std::vector<cv::Mat> to_paste = {roi_contour, roi_binary, roi_binary_keep};
        for (int i = 0; i < 3; ++i) {
            int paste_y = y_offset + i * roi_binary.rows;
            cv::Rect target_rect(x_offset, paste_y, roi_binary.cols, roi_binary.rows);
             cv::Mat src;
            if (frame.channels() == 3) {
                cv::cvtColor(to_paste[i], src, cv::COLOR_GRAY2BGR);
            } else {
                src = to_paste[i];
            }
            src.copyTo(frame(target_rect));
        }
    }


}