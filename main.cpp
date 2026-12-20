#include "inference.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <set>
#include <unistd.h>

namespace fs = std::filesystem;

static std::vector<fs::path> inputs(const fs::path& path) {
    if (fs::is_regular_file(path)) return {path};
    std::vector<fs::path> files;
    std::set<fs::path> stems;
    for (const auto& entry : fs::directory_iterator(path)) {
        if (!entry.is_regular_file()) continue;
        auto ext = entry.path().extension().string();
        for (char& c : ext) c = std::tolower(static_cast<unsigned char>(c));
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp") continue;
        if (!stems.insert(entry.path().stem()).second)
            throw std::runtime_error("Duplicate image stem: " + entry.path().stem().string());
        files.push_back(entry.path());
    }
    if (files.empty()) throw std::runtime_error("No input images: " + path.string());
    std::sort(files.begin(), files.end());
    return files;
}

static cv::Mat readImage(const fs::path& path) {
    // 固定输入为连续的 8 位 BGR；与原版 JPEG 一样不应用 EXIF 方向。
    auto image = cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (image.empty()) throw std::runtime_error("Cannot decode: " + path.string());
    return image.isContinuous() ? image : image.clone();
}

// 与原版一致，先算浮点端点再求交并比，不用画图时取整后的框。
static float iou(const Box& a, const Box& b) {
    float l = a.cx - a.w / 2, r = a.cx + a.w / 2;
    float t = a.cy - a.h / 2, d = a.cy + a.h / 2;
    float x1 = b.cx - b.w / 2, x2 = b.cx + b.w / 2;
    float y1 = b.cy - b.h / 2, y2 = b.cy + b.h / 2;
    float w = std::min(r, x2) - std::max(l, x1);
    float h = std::min(d, y2) - std::max(t, y1);
    if (w <= 0 || h <= 0) return 0;
    float intersection = w * h;
    return intersection / ((r - l) * (d - t) + (x2 - x1) * (y2 - y1) - intersection);
}

static std::vector<Box> nms(const std::vector<Box>& boxes) {
    std::vector<Box> groups[Classes];
    for (const auto& b : boxes) {
        if (b.label < 0 || b.label >= Classes || !std::isfinite(b.score) ||
            !std::isfinite(b.cx) || !std::isfinite(b.cy) || !std::isfinite(b.w) || !std::isfinite(b.h))
            throw std::runtime_error("Invalid detection");
        groups[b.label].push_back(b);
    }
    std::vector<Box> keep;
    for (auto& group : groups) {
        std::sort(group.begin(), group.end(), [](const Box& a, const Box& b) {
            return a.score > b.score;
        });
        const auto first = keep.size();
        for (const Box& b : group) {
            auto overlaps = [&](const Box& a) { return iou(a, b) > NmsIou; };
            if (std::none_of(keep.begin() + first, keep.end(), overlaps)) keep.push_back(b);
        }
    }
    return keep;
}

static void writeFrame(Frame& frame, const std::vector<Box>& boxes, const std::string& base) {
    const char* names[] = {"ballon", "kite", "floater"};
    const cv::Scalar colors[] = {{0, 0, 255}, {255, 0, 0}, {0, 255, 0}};
    std::ofstream txt;
    txt.exceptions(std::ios::failbit | std::ios::badbit);
    txt.open(base + ".txt");
    for (const Box& b : boxes) {
        txt << b.label << ' ' << b.cx / Side << ' ' << b.cy / Side << ' '
            << b.w / Side << ' ' << b.h / Side << ' ' << b.score << '\n';
        float x = b.cx - b.w / 2, y = b.cy - b.h / 2;
        auto clip = [](float x) { return int(std::clamp(x, 0.f, float(Side - 1))); };
        cv::Rect rect(cv::Point(clip(x), clip(y)), cv::Point(clip(x + b.w), clip(y + b.h)));
        auto color = colors[b.label];
        auto label = names[b.label] + std::string(" ") + std::to_string(b.score).substr(0, 4);
        cv::rectangle(frame.overlay, rect, color, 2);
        auto size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, nullptr);
        // 顶部空间不足时把标签放在框下，不遮住框内的小目标。
        int baseline = rect.y - 5;
        if (baseline < size.height + 1)
            baseline = std::min(rect.br().y + size.height + 5, Side - 6);
        cv::Point origin(std::min(rect.x, Side - size.width - 1), baseline);
        cv::putText(frame.overlay, label, origin, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
    }
    txt.close();
    if (!cv::imwrite(base + "_mask.png", frame.mask) ||
        !cv::imwrite(base + "_result.jpg", frame.overlay))
        throw std::runtime_error("Cannot save: " + base);
}

static void save(Frame frame, const std::string& base) {
    const auto boxes = nms(frame.candidates);
    const std::string tmp = base + ".part-" + std::to_string(getpid());
    const char* suffixes[] = {".txt", "_mask.png", "_result.jpg"};
    for (auto suffix : suffixes) {
        if (fs::is_directory(base + suffix) || fs::exists(fs::symlink_status(tmp + suffix)))
            throw std::runtime_error("Cannot save: " + base);
    }
    try {
        writeFrame(frame, boxes, tmp);
        for (auto suffix : suffixes) fs::rename(tmp + suffix, base + suffix);
    } catch (...) {
        std::error_code ignored;
        for (auto suffix : suffixes) fs::remove(tmp + suffix, ignored);
        throw;
    }
    std::cout << base << "  boxes=" << boxes.size()
              << "  foreground=" << cv::countNonZero(frame.mask) << std::endl;
}

int main(int argc, char** argv) try {
    if (argc != 4 && argc != 5)
        throw std::runtime_error("Usage: yolo ENGINE IMAGE_OR_DIR OUTPUT_DIR [JPEG_LIST]");
    const auto files = inputs(argv[2]);
    const fs::path out = argv[3];
    fs::create_directories(out);
    if (fs::is_directory(argv[2]) && fs::equivalent(argv[2], out))
        throw std::runtime_error("Keep input and output directories separate");
    Inference model(argv[1]);
    auto image = readImage(files.front());
    std::future<void> writer;
    for (size_t i = 0; i < files.size(); ++i) {
        std::future<cv::Mat> next;
        if (i + 1 < files.size())
            next = std::async(std::launch::async, readImage, files[i + 1]);
        auto frame = model.run(image);
        if (writer.valid()) writer.get();
        writer = std::async(std::launch::async, save, std::move(frame),
                            (out / files[i].stem()).string());
        if (next.valid()) image = next.get();
    }
    writer.get();
    // 只有全部写入成功才交付本次的 JPEG 清单，NUL 分隔允许路径含空白。
    if (argc == 5) {
        std::ofstream list;
        list.exceptions(std::ios::failbit | std::ios::badbit);
        list.open(argv[4], std::ios::binary);
        for (const auto& file : files)
            list << (out / file.stem()).string() << "_result.jpg" << '\0';
        list.close();
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "YOLO: " << e.what() << std::endl;
    return 1;
}
