# Jetson YOLO 检测与语义分割

来自 `max-opt@90cd65d`。这是**单引擎、双输出**的定制 YOLO，不是按框生成掩膜的实例分割。v11 指原项目选定的 INT8/FP16 优化方案，不代表 YOLO 代际。

## 运行

实测 Jetson Orin Nano（SM 8.7）、CUDA 11.4、TensorRT 8.5.2、OpenCV 4.5.4、G++ 9、CMake 3.16。板端审阅目录已放好引擎。GitHub 仅提供代码和示例；独立运行需将以下文件原名放入本目录的 `engine/`：

```text
/home/smy/deploy/yolo_infer/engine/best_1280_m37_residual_b01_concat_deconv_conv_projection_int8_v1.engine
```

```bash
bash run.sh                                      # 两张示例，只在本地推理
bash run.sh examples/scene.jpg --output results   # 也接受图片目录
```

启动先按 [SHA256SUMS](engine/SHA256SUMS) 校验引擎，再编译程序和插件。无需原仓库、ONNX 或原来的 .so。切换 GPU 或 TensorRT 版本时不能假定引擎兼容。启动脚本用 `flock` 防止两个进程同时写同一输出目录；单张图片的结果先写到临时文件，写完后逐个改名。

输出到 `results/`，可对照 [示例输出](sample_output/)：`*_result.jpg` 为红色半透明前景和检测框，`*_mask.png` 为黑底白前景，均为 1280×1280；`.txt` 每行是 `类别 cx cy w h 置信度`，坐标及宽高归一化，无框时为空。

## 上传

默认不上传。加 `--upload` 后，全部结果落盘再逐张发送本次的结果 JPEG。通道 1 至 6，默认 6。失败即非零退出，保留本地文件。

- **本板**：先用独立快捷方式启动 SSH 隧道，再执行 `bash run.sh examples/scene.jpg --upload`。上传脚本自动使用既有配置，默认连接板端 `127.0.0.1:25487`，经隧道转发至主站。`run.sh` 不管理隧道。
- **其他主站**：在运行环境中同时设置 `GW_HOST` 和 `GW_PORT` 覆盖默认目标，不要只设置其中一项。
- **GitHub 独立使用**：仓库内含 `tools/upload_image.py`。请设置上述地址、端口和 `GW_CMD_ID`（17 位 ASCII 字母、数字、下划线或短横线），再执行 `bash run.sh examples/scene.jpg --upload --channel 6`。不要提交实际配置。

`run.sh` 只传 JPEG 路径和通道，配置读取与校验由上传脚本负责。`GW_UPLOADER` 可指定脚本路径；否则优先用仓库内的 `tools/upload_image.py`。板端审阅目录共享 `../02_remote_upgrade/upload_image.py`。

## 审阅与验证

- [main.cpp](main.cpp)：异步读写、分类 NMS（IoU 0.45）、绘图。类名沿用原版：0 ballon、1 kite、2 floater。
- [inference.cpp](inference.cpp)：锁页缓冲、L2 驻留、TensorRT 和按源图尺寸复用的 CUDA Graph。首帧直接执行，捕获失败回退。两种[插件](plugins/)为原版 DeepFusion 和 DetectionTail。
- [kernels.cu](kernels.cu)：双线性直缩、RGB/255。输入 `images [1,3,1280,1280]`，检测 `output0 [1,7,134400]`（分数 > 0.25），语义分割 `1035 [1,2,1280,1280]`（逐像素 argmax）。
- 常规路径预留 1 000 个候选框。若超出容量，从原检测张量按实际数量重新解码，不重复推理，不丢弃候选框。

同一块 Orin Nano、同一引擎与原程序对照：50 张图覆盖 3 种分辨率，78 个框的 TXT 和全部掩膜逐项一致；47 张结果 JPEG 完全一致，另外 3 张调整了贴边文字的位置。这是输出回归检查，不是 mAP 或 mIoU 评测。

测速使用 12 组 ABBA / BAAB 交替运行，每次按相同顺序处理上述图片两遍。去掉前 5 帧后，GPU 流水线均值的中位数由 48.71 变为 48.49 ms/张。计入启动、读写、NMS 和绘图，100 张摊销耗时的中位数由 103.80 变为 104.17 ms/张。两项均不含编译与网络上传。

板端快速核对示例（从本目录运行）：

```bash
bash run.sh
for file in sample_output/*; do cmp "$file" "results/${file##*/}" || exit 1; done
```
