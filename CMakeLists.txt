cmake_minimum_required(VERSION 3.16)
project(yolo_review LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_87,code=sm_87")
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(Threads REQUIRED)
include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
link_directories(/usr/local/cuda/lib64)

add_library(yolo_plugins SHARED
    plugins/deep_fusion_plugin.cu
    plugins/detection_tail_plugin.cpp
    plugins/detection_tail_kernel.cu)
target_link_libraries(yolo_plugins PRIVATE nvinfer nvinfer_plugin cudart)

add_executable(yolo main.cpp inference.cpp kernels.cu)
# 插件靠静态注册生效；即使没有显式符号引用，也要加载本次编译的库。
target_link_libraries(yolo PRIVATE -Wl,--no-as-needed yolo_plugins -Wl,--as-needed
    nvinfer nvinfer_plugin cudart Threads::Threads ${OpenCV_LIBS})
