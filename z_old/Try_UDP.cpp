
#include <opencv2/opencv.hpp>
using namespace cv;

int main() {
    // 初始化GStreamer发送管道（硬件加速H.264编码）
    // 修改后的GStreamer管道（使用NV12格式）
    // 备用管道（使用NVMM内存接口）
std::string pipeline = "appsrc ! videoconvert ! nvvidconv ! video/x-raw(memory:NVMM),format=NV12 "
                      "! nvv4l2h264enc insert-sps-pps=true ! h264parse "
                      "! rtph264pay ! udpsink host=192.168.1.123 port=5000";
    VideoWriter writer(pipeline, 0, 30, Size(2250*2, 1500), true);  // 30fps, 1280x480

    if (!writer.isOpened()) {
        std::cerr << "Error: Failed to open video writer" << std::endl;
        return -1;
    }

    
    Mat left, right, combined;
    left=cv::imread("/home/bsa/Mynteye/runs/carton/train2/F1_curve.png");
    right=cv::imread("/home/bsa/Mynteye/runs/carton/train2/P_curve.png");

    while (true) {
        // 1. 获取左右图像（替换为实际图像获取代码）
      
        // 2. 水平拼接图像 (640x480 + 640x480 = 1280x480)
        hconcat(left, right, combined);
	std::cout<<1<<std::endl;
        // 3. 通过UDP发送
        writer.write(combined);
	std::cout<<2<<std::endl;

        // 调试：本地显示（可选）
        imshow("Sender", combined);
        if (waitKey(100) == 27) break;  // ESC退出
    }
    return 0;
}

/*
#include<stdio.h>
#include<stdlib.h>
#include<sys/types.h>
#include<netinet/in.h>
#include<sys/socket.h>
#include<string.h>
#include<arpa/inet.h>

int main()
{
	struct sockaddr_i s;
	int sock;
	// IPv4 IPv6
	// PF_INET PF_INET6
	// SOCK_DGRAM
	// SOCK_STREAM CTP
	if((sock=socket(AF_INET,SOCK_DGRAM)==-1){
		perror("error");
	}
	memset(&s,0,sizeof(s));
	s.sin_family=AF_INET;
	s.sin_port=htons(8888);
	s.sin_addr.s_addr=INADDR_ARY;
	
	if(bind(sock,(struct sockaddr *)&s,sizeof(s))==-1)
		perror("error");
	
				
}
*/
