// STEP 20 - The Otsu segmentation pipeline, rewritten in C++.
//
// It does exactly the same steps as otsu_segment() in Python (otsu_baseline.py),
// so we can check the results match AND compare the speed:
//   1 load     read the JPEG                              (OpenCV)
//   2 grey     colour -> grey, same weights as skimage     (written by hand)
//   3 blur     Gaussian filter, sigma = 2                   (OpenCV)
//   4 otsu     histogram + Otsu threshold + compare         (written by hand)
//   5 regions  keep the largest blob, fill its holes        (OpenCV + by hand)
// Then Dice against the dermatologist's mask.
//
// Build and run (from the cpp_otsu folder):
//   mkdir build && cd build
//   cmake ..
//   make
//   ./otsu_seg ../val_list.txt
// Output: a timing table in the terminal + cpp_results.csv + cpp_timing.csv
// Then compare with Python:   python compare_cpp_python.py   (from the cpp_otsu folder)

#include <opencv2/opencv.hpp>   // OpenCV: images, blur, connected components
#include <algorithm>            // std::sort, std::max_element
#include <chrono>               // timing
#include <fstream>              // reading / writing files
#include <iostream>             // printing to the terminal
#include <map>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

// milliseconds between two time points
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---------------------------------------------------------------- 2 grey
// skimage.color.rgb2gray: grey = 0.2125 R + 0.7154 G + 0.0721 B, values 0-1.
// OpenCV stores colour pixels in the order B, G, R.
cv::Mat to_grey(const cv::Mat& bgr) {
    cv::Mat grey(bgr.rows, bgr.cols, CV_32F);
    for (int r = 0; r < bgr.rows; ++r) {
        const cv::Vec3b* in = bgr.ptr<cv::Vec3b>(r);   // pointer to the start of row r
        float* out = grey.ptr<float>(r);
        for (int c = 0; c < bgr.cols; ++c) {
            out[c] = (0.0721f * in[c][0] + 0.7154f * in[c][1] + 0.2125f * in[c][2]) / 255.0f;
        }
    }
    return grey;
}

// ---------------------------------------------------------------- 4 otsu
// Same as skimage.filters.threshold_otsu(image, nbins=256):
// 256 bins between the image's min and max, then pick the threshold that
// maximises the BETWEEN-class variance (= minimises the within-class variance).
float otsu_threshold(const cv::Mat& img) {
    const int nbins = 256;
    double lo, hi;
    cv::minMaxLoc(img, &lo, &hi);
    if (hi <= lo) return static_cast<float>(lo);
    std::vector<double> hist(nbins, 0.0), centre(nbins);
    double width = (hi - lo) / nbins;
    for (int b = 0; b < nbins; ++b) centre[b] = lo + (b + 0.5) * width;
    for (int r = 0; r < img.rows; ++r) {
        const float* p = img.ptr<float>(r);
        for (int c = 0; c < img.cols; ++c) {
            int b = static_cast<int>((p[c] - lo) / (hi - lo) * nbins);
            if (b >= nbins) b = nbins - 1;          // the maximum value goes in the last bin
            hist[b] += 1.0;
        }
    }
    // class 0 = bins 0..i, class 1 = bins i+1..255
    std::vector<double> w0(nbins), m0(nbins), w1(nbins), m1(nbins);
    double cw = 0, cs = 0;
    for (int b = 0; b < nbins; ++b) {               // running totals from the left
        cw += hist[b]; cs += hist[b] * centre[b];
        w0[b] = cw; m0[b] = cw > 0 ? cs / cw : 0;
    }
    cw = 0; cs = 0;
    for (int b = nbins - 1; b >= 0; --b) {          // running totals from the right
        cw += hist[b]; cs += hist[b] * centre[b];
        w1[b] = cw; m1[b] = cw > 0 ? cs / cw : 0;
    }
    int best = 0;
    double best_var = -1;
    for (int i = 0; i < nbins - 1; ++i) {
        double d = m0[i] - m1[i + 1];
        double between = w0[i] * w1[i + 1] * d * d;   // between-class variance (up to a constant)
        if (between > best_var) { best_var = between; best = i; }
    }
    return static_cast<float>(centre[best]);
}

// ---------------------------------------------------------------- 5 regions
// Keep the largest connected blob (8-connectivity, like skimage.measure.label),
// then fill holes (like scipy.ndimage.binary_fill_holes).
cv::Mat largest_blob_filled(const cv::Mat& mask) {
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    if (n <= 1) return mask.clone();                // no lesion found
    int best = 1;
    for (int k = 2; k < n; ++k)
        if (stats.at<int>(k, cv::CC_STAT_AREA) > stats.at<int>(best, cv::CC_STAT_AREA)) best = k;
    cv::Mat blob = (labels == best);                // 255 inside the blob, 0 elsewhere

    // Fill holes: flood the background from outside the image (4-connectivity).
    // Background pixels the flood cannot reach are holes -> make them lesion.
    cv::Mat padded;
    cv::copyMakeBorder(blob, padded, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
    cv::floodFill(padded, cv::Point(0, 0), 128, nullptr, 0, 0, 4);
    cv::Mat inner = padded(cv::Rect(1, 1, blob.cols, blob.rows));
    return (inner != 128);                          // lesion or hole
}

double dice(const cv::Mat& pred, const cv::Mat& truth) {
    double inter = cv::countNonZero(pred & truth);
    double total = cv::countNonZero(pred) + cv::countNonZero(truth);
    return total > 0 ? 2.0 * inter / total : 1.0;
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: ./otsu_seg val_list.txt\n"; return 1; }
    std::ifstream list(argv[1]);
    std::vector<std::pair<std::string, std::string>> items;
    std::string line;
    while (std::getline(list, line)) {
        auto tab = line.find('\t');
        if (tab != std::string::npos) items.push_back({line.substr(0, tab), line.substr(tab + 1)});
    }
    std::cout << "Images: " << items.size() << "\n";

    const int WARMUP = 10;
    const std::vector<std::string> names = {"1 load", "2 grey", "3 blur", "4 otsu", "5 regions", "TOTAL"};
    std::map<std::string, std::vector<double>> t;
    std::vector<double> dices;
    std::ofstream out("cpp_results.csv");
    out << "image_path,cpp_dice,threshold\n";

    for (size_t i = 0; i < items.size(); ++i) {
        auto t0 = Clock::now();
        cv::Mat bgr = cv::imread(items[i].first, cv::IMREAD_COLOR);
        auto t1 = Clock::now();
        if (bgr.empty()) { std::cerr << "Cannot read " << items[i].first << "\n"; continue; }
        cv::Mat grey = to_grey(bgr);
        auto t2 = Clock::now();
        cv::Mat smooth;   // skimage: truncate 4 sigma -> 17 x 17 kernel, edges = "nearest"
        cv::GaussianBlur(grey, smooth, cv::Size(17, 17), 2.0, 2.0, cv::BORDER_REPLICATE);
        auto t3 = Clock::now();
        float thr = otsu_threshold(smooth);
        cv::Mat mask = smooth < thr;               // lesion is DARKER than skin
        auto t4 = Clock::now();
        cv::Mat pred = largest_blob_filled(mask);
        auto t5 = Clock::now();

        cv::Mat truth = cv::imread(items[i].second, cv::IMREAD_GRAYSCALE) > 127;
        double d = dice(pred, truth);
        dices.push_back(d);
        out << items[i].first << "," << d << "," << thr << "\n";

        if (static_cast<int>(i) >= WARMUP) {       // the first 10 images are warm-up
            t["1 load"].push_back(ms(t0, t1));
            t["2 grey"].push_back(ms(t1, t2));
            t["3 blur"].push_back(ms(t2, t3));
            t["4 otsu"].push_back(ms(t3, t4));
            t["5 regions"].push_back(ms(t4, t5));
            t["TOTAL"].push_back(ms(t0, t5));
        }
        if ((i + 1) % 250 == 0) std::cout << "  " << i + 1 << " / " << items.size() << "\n";
    }

    double sum = 0; int fails = 0;
    for (double d : dices) { sum += d; if (d < 0.5) ++fails; }
    std::cout << "\n=== C++ Otsu pipeline (median ms per image, after " << WARMUP << " warm-up) ===\n";
    for (const auto& n : names) {
        if (t[n].empty()) continue;
        double m = median(t[n]);
        printf("  %-10s %7.3f ms   (%5.1f%%)\n", n.c_str(), m, 100.0 * m / median(t["TOTAL"]));
    }
    printf("\nMean Dice: %.4f   Failures (Dice<0.5): %d of %zu\n", sum / dices.size(), fails, dices.size());
    std::ofstream timing("cpp_timing.csv");
    timing << "stage,median_ms\n";
    for (const auto& n : names)
        if (!t[n].empty()) timing << n << "," << median(t[n]) << "\n";
    std::cout << "Saved cpp_results.csv and cpp_timing.csv\n";
    return 0;
}

