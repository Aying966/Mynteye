#include<module.hpp>

StreamIntrinsics vga_intrinsics;        // 定义
StreamExtrinsics vga_extrinsics;

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ONNXRuntimeDemo");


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

// 添加点坐标检查
    if (pt_left.x < 0 || pt_left.y < 0 || pt_right.x < 0 || pt_right.y < 0) {
        return cv::Point3f(0, 0, 0);
    }
    float fx = intrinsics.left.fx;
    float fy = intrinsics.left.fy;
    float cx = intrinsics.left.cx;
    float cy = intrinsics.left.cy;

    // 基线（Baseline），即左右相机之间的平移量（单位：毫米）
    float baseline = extrinsics.translation[0];  // 通常取 extrinsics.translation[0]

    // 计算视差（disparity）
    float disparity = std::fabs(pt_left.x - pt_right.x); // 确保正值

    // 如果视差 <= 0，说明匹配错误，返回无效点
    if (disparity <= 0) {
        return cv::Point3f(0, 0, 0);
    }
    //if (disparity <= 0) {
//	    std::cerr << "无效视差: " << disparity 
//		      << " 左点: " << pt_left 
//		      << " 右点: " << pt_right << std::endl;
//	    return cv::Point3f(0, 0, 0);
//	}

    // 计算深度 Z
    float Z = (fx * baseline) / disparity;

    // 计算相机坐标系下的 X, Y (相机坐标系: 右, 下, 前)
    float X_cam = (pt_left.x - cx) * Z / fx;
    float Y_cam = (pt_left.y - cy) * Z / fy;
    float Z_cam = Z;
    
    // 转换到世界坐标系 (前, 右, 下)
    // 相机坐标系:   [右, 下, 前]
    // 世界坐标系:   [前, 右, 下]
    // 无人机：       [前，左，上]
    // 坐标变换:     [Z_cam, X_cam, Y_cam]
    float X_world = Y_cam;
    float Y_world = X_cam;
    float Z_world = Z_cam;
    
   

    return cv::Point3f(X_world, Y_world, Z_world);
}
void load_model(const std::string& model_path, ModelSession& model) {
    Ort::SessionOptions session_options;
    OrtCUDAProviderOptions cuda_options;

    cuda_options.device_id = 0;
    cuda_options.arena_extend_strategy = 0;
    cuda_options.gpu_mem_limit = static_cast<size_t>(6) * 1024 * 1024 * 1024; // 4GB
    cuda_options.do_copy_in_default_stream = 1;
    session_options.AppendExecutionProvider_CUDA(cuda_options);
    
    //Ort::SessionOptions session_options;
    
    // 优先使用TensorRT
    //OrtTensorRTProviderOptions trt_options;
    //trt_options.device_id = 0;
    //trt_options.trt_max_workspace_size = 4ULL * 1024 * 1024 * 1024; // 4GB
    //trt_options.trt_fp16_enable = 1; // 启用FP16加速
    //trt_options.trt_engine_cache_enable = 1; // 启用引擎缓存
    //trt_options.trt_engine_cache_path = "/tmp/trt_cache"; // 缓存路径
    
    // 添加TensorRT提供器
    //session_options.AppendExecutionProvider_TensorRT(trt_options);
    
    //// 添加CUDA提供器作为备选
    //OrtCUDAProviderOptions cuda_options;
    //cuda_options.device_id = 0;
    //cuda_options.arena_extend_strategy = 0;
    //cuda_options.gpu_mem_limit = static_cast<size_t>(4) * 1024 * 1024 * 1024;
    //cuda_options.do_copy_in_default_stream = 1;
    //session_options.AppendExecutionProvider_CUDA(cuda_options);
    
    // 其他配置...
    //session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    //session_options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    //session_options.SetInterOpNumThreads(1); // 减少线程竞争
    
    try {
        model.session = Ort::Session(env, model_path.c_str(), session_options);
        
        // 获取模型输入输出信息
        Ort::AllocatorWithDefaultOptions allocator;
        
        // 获取输入名称
        size_t num_input_nodes = model.session.GetInputCount();
        for (size_t i = 0; i < num_input_nodes; i++) {
            auto input_name = model.session.GetInputNameAllocated(i, allocator);
            std::string name_str(input_name.get());
            model.input_names_str.push_back(name_str);
            model.input_names.push_back(model.input_names_str.back().c_str());
        }
        
        // 获取输出名称
        size_t num_output_nodes = model.session.GetOutputCount();
        for (size_t i = 0; i < num_output_nodes; i++) {
            auto output_name = model.session.GetOutputNameAllocated(i, allocator);
            std::string name_str(output_name.get());
            model.output_names_str.push_back(name_str);
            model.output_names.push_back(model.output_names_str.back().c_str());
        }
        // 获取输入维度
        auto input_dims = model.session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        model.input_h = input_dims[2];
        model.input_w = input_dims[3];
        
        // 获取输出维度
        auto output_dims = model.session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        cout<<output_dims.size()<<endl;
        model.output_h = output_dims[1];
        model.output_w = output_dims[2];
        
        std::cout << "Model loaded: " << model_path 
                  << " Input: " << model.input_w << "x" << model.input_h
                  << " Output: " << model.output_w << "x" << model.output_h 
                  <<"  and "<<output_dims[0]<< std::endl;
                  
         // 打印输入输出名称
        std::cout << "Input names: ";
        for (const auto& name : model.input_names) {
            std::cout << name << ", ";
        }
        std::cout << "\nOutput names: ";
        for (const auto& name : model.output_names) {
            std::cout << name << ", ";
        }
        std::cout << std::endl;
    } catch (const Ort::Exception& e) {
        std::cerr << "模型加载失败: " << e.what() << std::endl;
        exit(1);
    }
}
void Z_ONNX(cv::Mat& frame, ModelSession& model, vector<cv::Rect>& boxes, std::vector<int>& indexes) {

    boxes.clear();
    indexes.clear();
    if (frame.empty()) {
        std::cerr << "Empty frame in Z_ONNX!" << std::endl;
        return;
    }
    
	

    // 重用内存
    cv::Mat resized;
    cv::cuda::GpuMat gpu_frame, gpu_resized,gpu_float;
    cv::cuda::GpuMat gpu_blob;
    
    // 上传到GPU
    gpu_frame.upload(frame);
    
    // GPU加速的resize
    cv::cuda::resize(gpu_frame, gpu_resized,cv::Size(model.input_w, model.input_h));
    gpu_resized.download(resized);
    

    // 创建ONNX输入张量（使用GPU内存）
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    
    // 创建blob（确保每次都是新的）
    cv::Mat blob = cv::dnn::blobFromImage(resized, 1/255.0, cv::Size(), cv::Scalar(), true, false);
    

    
    // 创建ONNX输入张量
    std::vector<int64_t> input_shape = {1, 3, model.input_h, model.input_w};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, blob.ptr<float>(), blob.total(), 
        input_shape.data(), input_shape.size());
    
    // 异步推理
    Ort::RunOptions run_options;
    run_options.SetRunLogVerbosityLevel(ORT_LOGGING_LEVEL_WARNING);
    
    auto outputs = model.session.Run(run_options, 
        model.input_names.data(), &input_tensor, 1, 
        model.output_names.data(), 1);
        
    if (outputs.empty() || !outputs[0].IsTensor()) {
        std::cerr << "ONNX Runtime returned invalid output" << std::endl;
        return;
    }

    if (model.output_h <= 0 || model.output_w <= 0) {
        std::cerr << "Invalid output dimensions: " 
                  << model.output_h << "x" << model.output_w << std::endl;
        return;
    }
    
    const float* output_data = outputs[0].GetTensorData<float>();
    cv::Mat det_output(model.output_h, model.output_w, CV_32F, (float*)output_data);
    det_output = det_output.t();

    std::vector<float> confidences; // 置信度

    float scale_x = frame.cols / (float)model.input_w; // 宽度缩放比例
    float scale_y = frame.rows / (float)model.input_h; // 高度缩放比例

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


std::array<cv::Point2f, 4> key_point_detection(
        cv::Mat& frame,
        ModelSession& model1,
        ModelSession& model2){
    std::array<cv::Point2f, 4> vertices = {cv::Point2f(0,0), cv::Point2f(0,0), cv::Point2f(0,0)};
    std::vector<cv::Point2f> all_vertices;
    
    vector<cv::Rect> boxes1,boxes2;
    std::vector<int> indexes1,indexes2;
    
    Z_ONNX(frame, model1,boxes1,indexes1);
    if (indexes1.empty()) return vertices;
    
    for (int idx_1 : indexes1) {
        cv::Rect roi = boxes1[idx_1] & cv::Rect(0, 0, frame.cols, frame.rows);
        if (roi.empty() || roi.width <= 10 || roi.height <= 10) continue;
        cv::rectangle(frame, roi, cv::Scalar(0, 0, 255), 2); // 绘制检测框
        
	
	
	// 直接处理ROI，避免额外的显示与复制
	Mat roi_img=frame(roi).clone();
	Z_ONNX(roi_img,model2,boxes2,indexes2);
	
	// if (indexes2.size()!= 3)continue;

	
    for (int idx_2 : indexes2) {
        cv::Rect rect_in_roi = boxes2[idx_2] & cv::Rect(0, 0, roi_img.cols, roi_img.rows);
	    if (rect_in_roi.empty()) continue;
	    cv::Rect rect_on_img = rect_in_roi + roi.tl();
        
        if (rect_on_img.empty() || rect_on_img.width <= 0 || rect_on_img.height <= 0) continue;
            cv::rectangle(frame, rect_on_img, cv::Scalar(0, 255, 0), 2); 
	    cv::Point2f center = (rect_on_img.tl() + rect_on_img.br()) * 0.5;
		
	    all_vertices.push_back(center);
	    cv::circle(frame, center, 5, cv::Scalar(0, 255, 0), -1);

        }
    }  

    if(all_vertices.empty()) return vertices;
    
    if(all_vertices.size()  == 3) {
        vertices[0] = cv::Point2f(1, 1);  // 有效标志 
        vertices[1] = all_vertices[0];
        vertices[2] = all_vertices[1];
        vertices[3] = all_vertices[2];
        return vertices;
    }
    if(all_vertices.size() > 3) {
        std::vector<cv::Point2f> merged_vertices;
        const float MERGE_DISTANCE_THRESHOLD = 3.0f;  // 融合距离阈值，可根据实际情况调整
        for (const auto& point : all_vertices) {
            bool merged = false;
            for (auto& merged_point : merged_vertices) {
                float dist = cv::norm(point - merged_point);
                if (dist < MERGE_DISTANCE_THRESHOLD) {
                    // 如果距离小于阈值，则取平均值融合
                    merged_point = (merged_point + point) * 0.5f;
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                merged_vertices.push_back(point);
            }
        } 
        vertices[0] = cv::Point2f(1, 1);  // 有效标志 
        vertices[1] = merged_vertices[0];
        vertices[2] = merged_vertices[1];
        vertices[3] = merged_vertices[2];
        return vertices;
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
