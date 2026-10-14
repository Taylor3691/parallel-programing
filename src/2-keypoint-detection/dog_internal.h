#pragma once
#include "types.h"
#include <cmath>
#include <chrono>
#include <vector>

// Dùng chung phép tính trên CPU/GPU để hai phiên bản giữ cùng quy tắc phát hiện.
#ifdef __CUDACC__
#define DOG_HD __host__ __device__
#else
#define DOG_HD
#endif

namespace dog {
using Clock = std::chrono::high_resolution_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void validate(const Stage2Input&, const Stage2Config&);
void validate_result(const Stage2Result&, const Stage2Input&, const Stage2Config&);
std::vector<float> weights(float sigma);
void visualize(Stage2Result&, const GrayImage&);

// Gói tham số số học truyền vào mỗi ứng viên, không mang theo phương thức của Data.
struct Params {
    int scales, steps, border, radius, maximum;
    float sigma, contrast, edge;
};
inline Params params(const Stage2Config& c) {
    return {c.scales_per_octave, c.refinement_steps, c.border_size, c.nms_radius,
            c.max_keypoints, c.base_sigma, c.response_threshold, c.edge_threshold};
}

// Ứng viên mặc định không hợp lệ; valid chỉ bật sau khi vượt toàn bộ bộ lọc.
struct Candidate {
    Keypoint point;

    // Chỉ số điểm trên lưới ban đầu: dùng để phân định thứ tự khi bằng điểm.
    int source = 0;
    bool valid = false;
};

// Xếp theo |response| vì blob sáng/tối có dấu khác nhau; octave/source phân định khi bằng nhau.
struct Stronger {
    DOG_HD bool operator()(const Candidate& a, const Candidate& b) const {
        float ar = fabsf(a.point.response), br = fabsf(b.point.response);

        if (ar != br) return ar > br;

        if (a.point.octave != b.point.octave) return a.point.octave < b.point.octave;

        return a.source < b.source;
    }
};

// Điều kiện Thrust dùng để đếm và gom các ứng viên đã vượt bộ lọc.
struct Valid {
    DOG_HD bool operator()(const Candidate& c) const { return c.valid; }
};
// Kiểm tra hữu hạn bằng phép toán dùng được trong cả mã CPU lẫn kernel CUDA.
DOG_HD inline bool finite(float x) { return x == x && fabsf(x) < 3.402823466e38f; }
// Lặp pixel gần nhất khi tích chập đọc ra ngoài biên ảnh.
DOG_HD inline int clamp(int x, int size) { return x < 0 ? 0 : (x >= size ? size - 1 : x); }
// Bộ đệm DoG lưu theo [layer][hàng][cột]; bên gọi phải kiểm tra biên trước khi đọc.
DOG_HD inline float value(const float* d, int w, int h, int s, int x, int y) {
    return d[(static_cast<std::size_t>(s) * h + y) * w + x];
}

// Giải hệ Hessian Taylor 3x3 bằng phép khử có chọn phần tử trụ từng phần.
DOG_HD inline bool solve(float a[3][4], float out[3]) {
    for (int col = 0; col < 3; ++col) {
        // Chọn phần tử trụ lớn nhất trong cột để giảm sai số khi khử Gaussian.
        int pivot = col;

        for (int row = col + 1; row < 3; ++row)
            if (fabsf(a[row][col]) > fabsf(a[pivot][col])) pivot = row;

        // Hessian suy biến hoặc gần suy biến không cho vị trí nội suy đáng tin cậy.
        if (fabsf(a[pivot][col]) < 1e-10f) return false;

        for (int k = col; k < 4; ++k) {
            float t = a[col][k]; a[col][k] = a[pivot][k]; a[pivot][k] = t;
        }

        for (int row = col + 1; row < 3; ++row) {
            float f = a[row][col] / a[col][col];

            for (int k = col; k < 4; ++k) a[row][k] -= f * a[col][k];
        }
    }

    // Thế ngược sau khi khử; nghiệm là offset theo x, y và scale.
    for (int row = 2; row >= 0; --row) {
        float sum = a[row][3];

        for (int col = row + 1; col < 3; ++col) sum -= a[row][col] * out[col];
        out[row] = sum / a[row][row];

        if (!finite(out[row])) return false;
    }

    return true;
}

// Xử lý một điểm: cực trị 3D → Taylor → lọc tương phản/cạnh/biên.
// Nếu bật trace, hai ô lưu cực trị ban đầu và điểm hội tụ trước lọc.
DOG_HD inline Candidate detect(const float* d, int w, int h, int octave,
                                int original_w, int original_h, int index, Params p, Candidate* trace = nullptr) {
    Candidate result;
    int plane = w * h;
    // Giải mã chỉ số trong S layer tìm kiếm; bỏ layer đầu/cuối để có đủ láng giềng theo scale.
    int s = index / plane + 1, y = (index % plane) / w, x = index % w;

    // Cần một pixel lân cận mỗi phía để so sánh cực trị và tính đạo hàm.
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return result;
    float center = value(d, w, h, s, x, y);

    // Sàng lọc nhanh với nửa ngưỡng; kiểm tra tương phản chính xác sau nội suy.
    if (fabsf(center) < 0.5f * p.contrast / p.scales) return result;

    // Cực trị nghiêm ngặt: loại ứng viên có láng giềng bằng giá trị để tránh vùng đáp ứng phẳng.
    for (int ds = -1; ds <= 1; ++ds)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (!ds && !dy && !dx) continue;
                float neighbor = value(d, w, h, s + ds, x + dx, y + dy);

                if (center > 0 ? center <= neighbor : center >= neighbor) return result;
            }

    // Lưu cực trị rời rạc trong hệ tọa độ ảnh gốc để notebook so với kết quả tinh chỉnh.
    if (trace) {
        float factor = static_cast<float>(1 << octave);
        trace[0].point = {x*factor, y*factor, center,
            p.sigma*powf(2.0f, octave+static_cast<float>(s)/p.scales), 0, octave, static_cast<float>(s)};
        trace[0].valid = true;
    }

    float offset[3] = {}, grad[3] = {}, dxx = 0, dyy = 0, dxy = 0;
    bool converged = false;

    // Lặp Taylor; nếu offset chưa nằm trong nửa ô lưới thì chuyển tâm và tính lại.
    for (int iteration = 0; iteration < p.steps; ++iteration) {
        if (s < 1 || s > p.scales || x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return result;
        center = value(d, w, h, s, x, y);
        
        // Sai phân trung tâm ước lượng gradient theo x, y và layer s.
        grad[0] = (value(d,w,h,s,x+1,y) - value(d,w,h,s,x-1,y)) * 0.5f;
        grad[1] = (value(d,w,h,s,x,y+1) - value(d,w,h,s,x,y-1)) * 0.5f;
        grad[2] = (value(d,w,h,s+1,x,y) - value(d,w,h,s-1,x,y)) * 0.5f;
        
        // Đạo hàm bậc hai và đạo hàm hỗn hợp tạo Hessian 3×3 trong không gian–scale.
        dxx = value(d,w,h,s,x+1,y) + value(d,w,h,s,x-1,y) - 2 * center;
        dyy = value(d,w,h,s,x,y+1) + value(d,w,h,s,x,y-1) - 2 * center;
        
        float dss = value(d,w,h,s+1,x,y) + value(d,w,h,s-1,x,y) - 2 * center;
        dxy = (value(d,w,h,s,x+1,y+1) - value(d,w,h,s,x+1,y-1)
              - value(d,w,h,s,x-1,y+1) + value(d,w,h,s,x-1,y-1)) * 0.25f;
        float dxs = (value(d,w,h,s+1,x+1,y) - value(d,w,h,s+1,x-1,y)
                   - value(d,w,h,s-1,x+1,y) + value(d,w,h,s-1,x-1,y)) * 0.25f;
        float dys = (value(d,w,h,s+1,x,y+1) - value(d,w,h,s+1,x,y-1)
                   - value(d,w,h,s-1,x,y+1) + value(d,w,h,s-1,x,y-1)) * 0.25f;
        
        // Giải H·offset = −gradient; cột thứ tư là vế phải của hệ Taylor.
        float matrix[3][4] = {{dxx,dxy,dxs,-grad[0]}, {dxy,dyy,dys,-grad[1]}, {dxs,dys,dss,-grad[2]}};

        if (!solve(matrix, offset)) return result;

        // Offset nhỏ hơn nửa ô ở cả ba chiều nghĩa là cực trị nằm quanh tâm hiện tại.
        if (fabsf(offset[0]) < 0.5f && fabsf(offset[1]) < 0.5f && fabsf(offset[2]) < 0.5f) {
            converged = true; break;
        }

        // Chặn offset quá lớn trước khi đổi sang số nguyên và di chuyển điểm lưới.
        if (fabsf(offset[0]) > w || fabsf(offset[1]) > h || fabsf(offset[2]) > p.scales) return result;
        x += static_cast<int>(roundf(offset[0]));
        y += static_cast<int>(roundf(offset[1]));
        s += static_cast<int>(roundf(offset[2]));
    }

    if (!converged) return result;
    // Đáp ứng nội suy D_hat = D + 1/2·gradient·offset, vẫn giữ dấu DoG.
    float contrast = center + 0.5f * (grad[0]*offset[0] + grad[1]*offset[1] + grad[2]*offset[2]);

    // Ghi điểm hội tụ trước bộ lọc để thấy số ứng viên bị loại ở bước tiếp theo.
    if (trace && finite(contrast)) {
        float factor = static_cast<float>(1 << octave);
        trace[1].point = {(x+offset[0])*factor, (y+offset[1])*factor, contrast,
            p.sigma*powf(2.0f, octave+(s+offset[2])/p.scales), 0, octave, s+offset[2]};
        trace[1].valid = true;
    }

    // Nhân với S để ngưỡng tương phản nhất quán với số khoảng scale trong mỗi octave.
    if (!finite(contrast) || fabsf(contrast) * p.scales < p.contrast) return result;
    float det = dxx*dyy - dxy*dxy, hessian_trace = dxx + dyy;

    // Loại đáp ứng cạnh: trace²/det phải nhỏ hơn (r+1)²/r với r là edge_threshold.
    if (det <= 0 || hessian_trace*hessian_trace*p.edge >= (p.edge+1)*(p.edge+1)*det) return result;
    // Đổi tọa độ và sigma về ảnh gốc; mỗi octave giảm độ phân giải theo hệ số 2.
    float factor = static_cast<float>(1 << octave);
    float px = (x + offset[0]) * factor, py = (y + offset[1]) * factor;
    float scale = p.sigma * powf(2.0f, octave + (s + offset[2]) / p.scales);

    // border_size tính trên ảnh gốc, không phải ảnh nhỏ của từng octave.
    if (!finite(px) || !finite(py) || !finite(scale) || px < p.border || py < p.border
        || px >= original_w-p.border || py >= original_h-p.border) return result;
    // Chưa gán hướng ở Stage 2 nên angle = 0; source giữ chỉ số trước tinh chỉnh để xếp ổn định.
    result.point = {px, py, contrast, scale, 0, octave, s + offset[2]};
    result.source = index;
    result.valid = true;

    return result;
}

// NMS bổ sung dùng khoảng cách trong ảnh gốc, khác với so sánh 26 láng giềng DoG.
DOG_HD inline bool conflicts(const Keypoint& a, const Keypoint& b, int radius) {
    float dx = a.x-b.x, dy = a.y-b.y;

    // Loại điểm trùng hoàn toàn ngay cả khi tắt bước loại điểm gần nhau trong không gian.
    return (dx == 0 && dy == 0 && a.scale == b.scale)
        || (radius > 0 && dx*dx + dy*dy <= static_cast<float>(radius)*radius);
}

// không gian tên dog
}
