#pragma once

#include "stage2_types.hpp"
#include "service.hpp"


/**
 * @brief Harris Keypoint Detector Service implementing the Service interface.
 */
class HarrisKeypointService : public Service {
private:
    Stage2Config _config;
    mutable double _execution_time = 0.0;

public:
    explicit HarrisKeypointService(const Stage2Config& config = Stage2Config{})
        : _config(config) {
    }

    Output* execute(const Input* input) const override;
    std::string getName() const override { return "HarrisKeypointService_V0"; }
    double getExecutionTime() const override { return _execution_time; }

    void setConfig(const Stage2Config& config) { _config = config; }
    const Stage2Config& getConfig() const { return _config; }
};


/**
 * @brief Main processing function for Stage 2 sequential on CPU.
 */
Stage2Result V0__keypoint_detection_process(
    const Stage2Input& input,
    const Stage2Config& config
);


/**
 * @brief Harris Corner Detector algorithm for Stage 2 V0 CPU.
 */
Stage2Result V0__keypoint_detection_Harris(
    const Stage2Input& input,
    const Stage2Config& config
);
