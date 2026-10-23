#include "V0-homography.hpp"
#include "V0-homography-config.hpp"

#include <iostream>

int main(int argc, char** argv) {
    std::cout << "Image Stitching Pipeline - Stage 5 (Homography Estimation RANSAC V0)" << std::endl;
    std::string config_path = (argc > 1) ? argv[1] : "configs/stage5.ini";
    HomographyConfig config = load_homography_config(config_path);
    std::cout << "Loaded config: max_iterations=" << config.max_iterations
              << ", inlier_threshold=" << config.inlier_threshold
              << ", seed=" << config.seed << std::endl;
    return 0;
}

