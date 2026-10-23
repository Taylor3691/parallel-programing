#pragma once
#include "types.h"
#include "../include/service.h"

Stage2Result V0__keypoint_detection_process(const Stage2Input&, const Stage2Config&);
Stage2Result V0__keypoint_detection_DoG(const Stage2Input&, const Stage2Config&);
#ifdef DOG_WITH_CUDA
Stage2Result V1__keypoint_detection_process(const Stage2Input&, const Stage2Config&);
Stage2Result V1__keypoint_detection_DoG(const Stage2Input&, const Stage2Config&);
#endif

// Giữ tên phương thức Service hiện có trong repository để bảo đảm tương thích.
class DoGService : public Service {
public:

    explicit DoGService(Stage2Config config = {}, int version = 0);

    // Bên gọi chịu trách nhiệm giải phóng Output trả về.
    Output* excute(const Input*) const override;
    std::string getName() const override { return "SIFT-style DoG V" + std::to_string(version_); }
    double getExcutionTime() const override { return last_ms_; }
private:
    Stage2Config config_;
    int version_;
    mutable double last_ms_ = 0;
};
