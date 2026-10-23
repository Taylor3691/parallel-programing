#include "image.hpp"
#include <iostream>

int main() {
    std::cout << "===========================================\n";
    std::cout << "     TEST IMAGE READER VOI CMAKE          \n";
    std::cout << "===========================================\n";

    ColorImage img;
    std::string inputPath = "data/processed/small/standard/site_03_pair_01_left_1280x720.jpg";

    // Tu dong thu ca 2 duong dan (chay tu thu muc goc hoac chay tu notebooks/)
    if (!img.load(inputPath)) {
        inputPath = "../" + inputPath;
        img.load(inputPath);
    }

    if (!img.empty()) {
        std::cout << "[SUCCESS] Doc anh thanh cong bang CMake target!\n";
        std::cout << img.printInfo() << "\n";
        std::cout << "Kich thuoc: " << img.getWidth() << "x" << img.getHeight() 
                  << ", So kenh: " << img.getChannels() << "\n";
    } else {
        std::cerr << "[ERROR] Khong the doc anh tu ca 2 duong dan:\n"
                  << "  - data/processed/small/standard/site_03_pair_01_left_1280x720.jpg\n"
                  << "  - ../data/processed/small/standard/site_03_pair_01_left_1280x720.jpg\n";
    }
    return 0;
}
