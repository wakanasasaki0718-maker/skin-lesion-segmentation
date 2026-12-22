// STEP 22 - Process several images AT THE SAME TIME with OpenMP.
//
// otsu.cpp used ONE CPU core: image 1, then image 2, then image 3 ...
// Here the 1,500 images are shared out between several cores ("threads").
// Each image is independent of the others, so no thread has to wait for
// another one. Problems like this are called "embarrassingly parallel".
//
// The whole job (all 1,500 images: load, grey, blur, Otsu, regions, Dice) is
// timed with 1, 2, 4, ... threads, and for each it reports:
//   images per second    (throughput)
//   speed-up             = time with 1 thread / time with N threads
//   efficiency           = speed-up / N   (100% = perfect use of every core)
// and checks that the Dice is EXACTLY the same as with 1 thread
// (parallel code must not change the result).
//
// The OpenMP part is ONE line:   #pragma omp parallel for schedule(dynamic)
// It tells the compiler: "share the loop's iterations between threads".
//
// Build and run (from cpp_otsu/build):
//   cmake ..  &&  make
//   ./otsu_parallel ../val_list.txt
// Output: a table in the terminal + parallel_results.csv

#include "pipeline.hpp"
#include <omp.h>          // OpenMP
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Everything for ONE image. Returns its Dice score.
double process_one(const std::string& img_path, const std::string& mask_path) {
    cv::Mat bgr = cv::imread(img_path, cv::IMREAD_COLOR);
    if (bgr.empty()) return -1.0;
    cv::Mat grey = to_grey(bgr);
    cv::Mat smooth;
    cv::GaussianBlur(grey, smooth, cv::Size(17, 17), 2.0, 2.0, cv::BORDER_REPLICATE);
    float thr = otsu_threshold(smooth);
    cv::Mat pred = largest_blob_filled(smooth < thr);
    cv::Mat truth = cv::imread(mask_path, cv::IMREAD_GRAYSCALE) > 127;
    return dice(pred, truth);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Usage: ./otsu_parallel val_list.txt\n"; return 1; }
    std::ifstream list(argv[1]);
    std::vector<std::string> imgs, masks;
    std::string line;
    while (std::getline(list, line)) {
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        imgs.push_back(line.substr(0, tab));
        masks.push_back(line.substr(tab + 1));
    }
    const int n = static_cast<int>(imgs.size());

    // OpenCV can use its own threads inside some functions. Switch that off so
    // ONLY our OpenMP threads run, and the comparison is fair.
    cv::setNumThreads(0);

    int max_threads = omp_get_max_threads();
    std::cout << "Images: " << n << "   CPU threads available: " << max_threads << "\n";
    std::vector<int> counts = {1, 2, 4};
    for (int t = 6; t < max_threads; t += 2) counts.push_back(t);
    if (counts.back() != max_threads && max_threads > 4) counts.push_back(max_threads);

    std::vector<double> reference;          // Dice per image with 1 thread
    double t1_seconds = 0;
    std::ofstream out("parallel_results.csv");
    out << "threads,seconds,images_per_s,speedup,efficiency,identical_to_1_thread\n";
    printf("\n%8s %9s %12s %9s %11s %10s\n", "threads", "seconds", "images/s", "speed-up",
           "efficiency", "same Dice?");

    for (int threads : counts) {
        omp_set_num_threads(threads);
        std::vector<double> d(n);

        // warm-up: one untimed pass over the first 50 images
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < std::min(n, 50); ++i) process_one(imgs[i], masks[i]);

        auto start = std::chrono::steady_clock::now();
        // ---- the parallel loop: each thread takes the next free image ----
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; ++i) {
            d[i] = process_one(imgs[i], masks[i]);   // each thread writes only its own d[i]
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        if (threads == 1) { reference = d; t1_seconds = secs; }
        bool same = (d == reference);               // every image's Dice identical?
        double speedup = t1_seconds / secs;
        printf("%8d %9.3f %12.1f %8.2fx %10.0f%% %10s\n", threads, secs, n / secs, speedup,
               100.0 * speedup / threads, same ? "yes" : "NO");
        out << threads << "," << secs << "," << n / secs << "," << speedup << ","
            << speedup / threads << "," << (same ? "yes" : "no") << "\n";
    }

    double sum = 0;
    for (double v : reference) sum += v;
    printf("\nMean Dice: %.4f (should be 0.6762)\n", sum / n);
    std::cout << "Saved parallel_results.csv\n";
    return 0;
}
