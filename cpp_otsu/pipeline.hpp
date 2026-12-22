// pipeline.hpp - the Otsu segmentation steps, shared by otsu_parallel.cpp.
// (Identical to the functions in otsu.cpp.)
#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

// ---------------------------------------------------------------- 2 grey
// skimage.color.rgb2gray: grey = 0.2125 R + 0.7154 G + 0.0721 B, values 0-1.
// OpenCV stores colour pixels in the order B, G, R.
inline cv::Mat to_grey(const cv::Mat& bgr) {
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
inline float otsu_threshold(const cv::Mat& img) {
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
inline cv::Mat largest_blob_filled(const cv::Mat& mask) {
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

inline double dice(const cv::Mat& pred, const cv::Mat& truth) {
    double inter = cv::countNonZero(pred & truth);
    double total = cv::countNonZero(pred) + cv::countNonZero(truth);
    return total > 0 ? 2.0 * inter / total : 1.0;
}

