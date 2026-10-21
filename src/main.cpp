#include "V0-BRIEF.hpp"
#include "V0-BRIEF-config.hpp"

#include <iostream>

int main(int argc, char** argv) {
    std::cout << "Image Stitching Pipeline - Stage 3 (BRIEF Description V0)" << std::endl;
    std::string config_path = (argc > 1) ? argv[1] : "configs/stage3.ini";
    BriefConfig config = load_brief_config(config_path);
    std::cout << "Loaded config: descriptor_bits=" << config.descriptor_bits
              << ", patch_radius=" << config.patch_radius
              << ", pattern_seed=0x" << std::hex << config.pattern_seed << std::dec << std::endl;
    return 0;
}
