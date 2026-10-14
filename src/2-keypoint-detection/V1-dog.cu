#include "service.h"
#include "dog_internal.h"
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <algorithm>
#include <stdexcept>

namespace {
// Chuyển lỗi CUDA thành exception kèm tên thao tác để xác định bước thất bại.
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));
}

// Lấy con trỏ GPU để truyền vào kernel; bộ đệm vẫn do device_vector quản lý.
template<class T> T* ptr(thrust::device_vector<T>& v) { return thrust::raw_pointer_cast(v.data()); }
template<class T> const T* ptr(const thrust::device_vector<T>& v) { return thrust::raw_pointer_cast(v.data()); }

// CUDA event đo trên stream mặc định; đồng bộ cuối khoảng để không chỉ đo thời gian launch.
class Timer {
    cudaEvent_t begin_ = nullptr, end_ = nullptr;
public:
    Timer() {
        check(cudaEventCreate(&begin_),"create begin event");
        // Nếu tạo event thứ hai thất bại, hủy event đầu vì constructor lỗi không gọi destructor.
        auto error = cudaEventCreate(&end_);

        if (error != cudaSuccess) { cudaEventDestroy(begin_); check(error,"create end event"); }
    }

    ~Timer() { cudaEventDestroy(begin_); cudaEventDestroy(end_); }
    void start() { check(cudaEventRecord(begin_),"record begin event"); }
    double stop() {
        check(cudaGetLastError(),"kernel launch");
        check(cudaEventRecord(end_),"record end event");
        check(cudaEventSynchronize(end_),"synchronize stage");
        float ms = 0;
        check(cudaEventElapsedTime(&ms,begin_,end_),"elapsed stage time");

        return ms;
    }
};
// Mỗi block có 256 thread; làm tròn số block lên và chặn thread dư trong từng kernel.
constexpr int threads = 256;
int blocks(std::size_t count) { return static_cast<int>((count+threads-1)/threads); }

// Mỗi thread tính một pixel bằng tích chập 1D; clamp xử lý biên giống V0.
__global__ void convolve(const float* in, float* out, int w, int h,
                         const float* weights, int radius, bool horizontal) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;

    if (i >= w*h) return;
    int x = i%w, y = i/w;
    float sum = 0;

    for (int k = -radius; k <= radius; ++k) {
        int px = horizontal ? dog::clamp(x+k,w) : x;
        int py = horizontal ? y : dog::clamp(y+k,h);
        sum += weights[k+radius]*in[static_cast<std::size_t>(py)*w+px];
    }

    out[i] = sum;
}

// Tạo trọng số trên CPU, chuyển lên GPU rồi chạy lượt ngang/dọc cùng stream.
thrust::device_vector<float> blur(const thrust::device_vector<float>& input, int w, int h, float sigma) {
    auto weights = dog::weights(sigma);
    thrust::device_vector<float> kernel(weights.begin(),weights.end());
    thrust::device_vector<float> temp(input.size()), out(input.size());
    int radius = static_cast<int>(weights.size()/2);
    convolve<<<blocks(input.size()),threads>>>(ptr(input),ptr(temp),w,h,ptr(kernel),radius,true);
    check(cudaGetLastError(),"horizontal blur launch");
    convolve<<<blocks(input.size()),threads>>>(ptr(temp),ptr(out),w,h,ptr(kernel),radius,false);
    check(cudaGetLastError(),"vertical blur launch");

    return out;
}

// Một thread tạo một pixel DoG có dấu: Gaussian sau trừ Gaussian trước.
__global__ void subtract(const float* a, const float* b, float* out, int count) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;

    if (i < count) out[i] = b[i]-a[i];
}

// Giảm mẫu layer đã blur; một thread tạo một pixel của octave kế tiếp.
__global__ void halve(const float* in, float* out, int old_w, int w, int h) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;

    if (i < w*h) out[i] = in[static_cast<std::size_t>(2*(i/w))*old_w+2*(i%w)];
}

// Một thread xử lý một điểm (x,y,s) bằng detect chung; trace có hai ô riêng cho mỗi điểm.
__global__ void extrema(const float* d, dog::Candidate* out, int w, int h, int octave,
                        int original_w, int original_h, dog::Params p, dog::Candidate* trace) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;

    if (i < w*h*p.scales) out[i] = dog::detect(d,w,h,octave,original_w,original_h,i,p,trace ? trace+2*i : nullptr);
}

// Một thread sở hữu một pixel map, lấy max |DoG| qua layer/octave; không cần atomic.
__global__ void response(const float* d, float* map, int w, int h, int octave,
                         int original_w, int original_h, int scales) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;

    if (i >= original_w*original_h) return;
    int x = dog::clamp((i%original_w)>>octave,w), y = dog::clamp((i/original_w)>>octave,h);
    float maximum = map[i];

    for (int s = 1; s <= scales; ++s) maximum = fmaxf(maximum,fabsf(dog::value(d,w,h,s,x,y)));
    map[i] = maximum;
}

// Ứng viên đã xếp mạnh đến yếu; giữ cùng thứ tự quyết định NMS tham lam của V0.
__global__ void select(const dog::Candidate* candidates, std::size_t count,
                       Keypoint* out, int* number, dog::Params p) {
    // shortcut: NMS không gian tham lam chạy tuần tự trên GPU ở V1; song song hóa khi profiling xác định đây là nút thắt hiệu năng.
    int kept = 0;

    for (std::size_t i = 0; i < count && kept < p.maximum; ++i) {
        bool conflict = false;

        for (int j = 0; j < kept; ++j)
            if (dog::conflicts(candidates[i].point,out[j],p.radius)) { conflict = true; break; }

        if (!conflict) out[kept++] = candidates[i].point;
    }

    *number = kept;
}
}

// Điều phối CUDA và đo các nhóm bước; validation và ảnh minh họa cuối chạy trên CPU.
Stage2Result V1__keypoint_detection_DoG(const Stage2Input& input, const Stage2Config& config) {
    auto total = dog::Clock::now();
    dog::validate(input,config);

    Stage2Result result;
    result.version = 1;
    result.config = config;
    result.image_id = input.image_id;
    // Giới hạn phạm vi bộ đệm/event để giải phóng chúng trước khi chốt total_ms.
    {
        int device = 0;
        cudaDeviceProp properties{};
        check(cudaGetDevice(&device),"get device");
        check(cudaGetDeviceProperties(&properties,device),"get device properties");
        result.device_name = properties.name;
        Timer timer;

        timer.start();
        // Truyền ảnh chuẩn hóa lên GPU; map và candidate giữ trên GPU qua các octave.
        thrust::device_vector<float> base(input.image.pixels.begin(),input.image.pixels.end());
        result.timing.transfer_ms += timer.stop();
        thrust::device_vector<float> map(input.image.pixels.size(),0);
        thrust::device_vector<dog::Candidate> candidates;

        timer.start();
        // Bổ sung sigma còn thiếu của input trước khi xây layer 0.
        base = blur(base,input.image.width,input.image.height,
                    std::sqrt(config.base_sigma*config.base_sigma-config.input_sigma*config.input_sigma));
        result.timing.pyramid_ms += timer.stop();
        int w = input.image.width, h = input.image.height;
        auto p = dog::params(config);

        // Octave phụ thuộc nhau; pixel trong kernel chạy song song, kernel/layer theo thứ tự stream.
        for (int octave = 0; octave < config.num_octaves && w >= 3 && h >= 3; ++octave) {
            timer.start();
            std::vector<thrust::device_vector<float>> gaussian;
            gaussian.push_back(std::move(base));

            // Tạo S+3 Gaussian; mỗi lượt blur chỉ bổ sung phần sigma còn thiếu.
            for (int s = 1; s < config.scales_per_octave+3; ++s) {
                float before = config.base_sigma*std::pow(2.0f,static_cast<float>(s-1)/config.scales_per_octave);
                float after = config.base_sigma*std::pow(2.0f,static_cast<float>(s)/config.scales_per_octave);
                gaussian.push_back(blur(gaussian.back(),w,h,std::sqrt(after*after-before*before)));
            }

            int plane = w*h;
            thrust::device_vector<float> differences(static_cast<std::size_t>(plane)*(config.scales_per_octave+2));

            // Ghi S+2 DoG vào các đoạn liên tiếp của cùng bộ đệm GPU.
            for (int s = 0; s < config.scales_per_octave+2; ++s) {
                subtract<<<blocks(plane),threads>>>(ptr(gaussian[s]),ptr(gaussian[s+1]),ptr(differences)+static_cast<std::size_t>(s)*plane,plane);
                check(cudaGetLastError(),"DoG subtraction launch");
            }

            // Giảm mẫu Gaussian layer S để giữ sigma cơ sở sau khi đổi độ phân giải.
            if (octave+1 < config.num_octaves && w/2 > 0 && h/2 > 0) {
                base.resize(static_cast<std::size_t>(w/2)*(h/2));
                halve<<<blocks(base.size()),threads>>>(ptr(gaussian[config.scales_per_octave]),ptr(base),w,w/2,h/2);
                check(cudaGetLastError(),"downsample launch");
            }

            result.timing.pyramid_ms += timer.stop();

            // Xuất layer thật từ GPU cho lần minh họa riêng sau benchmark.
            if (config.capture_trace) {
                DoGOctaveTrace trace;

                for (const auto& layer : gaussian) {
                    GrayImage image{w,h,std::vector<float>(plane)};
                    check(cudaMemcpy(image.pixels.data(),ptr(layer),plane*sizeof(float),cudaMemcpyDeviceToHost),"copy Gaussian trace");
                    trace.gaussian.push_back(std::move(image));
                }

                for (int s = 0; s < config.scales_per_octave+2; ++s) {
                    GrayImage image{w,h,std::vector<float>(plane)};
                    check(cudaMemcpy(image.pixels.data(),ptr(differences)+s*plane,plane*sizeof(float),cudaMemcpyDeviceToHost),"copy DoG trace");
                    trace.differences.push_back(std::move(image));
                }

                result.pyramid_trace.push_back(std::move(trace));
            }

            timer.start();
            // Một ô cho mỗi điểm lưới; kernel đánh dấu valid rồi gom các điểm vượt bộ lọc.
            thrust::device_vector<dog::Candidate> dense(static_cast<std::size_t>(plane)*config.scales_per_octave);
            thrust::device_vector<dog::Candidate> trace(config.capture_trace ? 2*dense.size() : 0);
            extrema<<<blocks(dense.size()),threads>>>(ptr(differences),ptr(dense),w,h,octave,input.image.width,input.image.height,p,config.capture_trace ? ptr(trace) : nullptr);
            check(cudaGetLastError(),"extrema launch");
            // Đếm để cấp phát đủ chỗ; copy_if giữ thứ tự lưới khi nối candidate của các octave.
            auto count = thrust::count_if(dense.begin(),dense.end(),dog::Valid{});
            auto old_size = candidates.size();
            candidates.resize(old_size+count);
            thrust::copy_if(dense.begin(),dense.end(),candidates.begin()+old_size,dog::Valid{});
            result.timing.detection_ms += timer.stop();

            // Chuyển cực trị/tinh chỉnh/lọc sang CPU để hiển thị, không tính lại bằng V0.
            if (config.capture_trace) {
                std::vector<dog::Candidate> host(trace.size()), filtered(dense.size());
                check(cudaMemcpy(host.data(),ptr(trace),host.size()*sizeof(dog::Candidate),cudaMemcpyDeviceToHost),"copy candidate trace");
                check(cudaMemcpy(filtered.data(),ptr(dense),filtered.size()*sizeof(dog::Candidate),cudaMemcpyDeviceToHost),"copy filtered trace");

                for (std::size_t i = 0; i < filtered.size(); ++i) {
                    if (host[2*i].valid) result.extrema_trace.push_back(host[2*i].point);

                    if (host[2*i+1].valid) result.refined_trace.push_back(host[2*i+1].point);

                    if (filtered[i].valid) result.filtered_trace.push_back(filtered[i].point);
                }
            }

            timer.start();
            // Mở rộng gần nhất về ảnh gốc để cập nhật map minh họa, không dùng map này làm descriptor.
            response<<<blocks(map.size()),threads>>>(ptr(differences),ptr(map),w,h,octave,input.image.width,input.image.height,config.scales_per_octave);
            result.timing.response_ms += timer.stop();
            w /= 2; h /= 2;
        }

        timer.start();
        // Xếp trên GPU; select dùng một thread để bảo toàn NMS tham lam.
        thrust::sort(candidates.begin(),candidates.end(),dog::Stronger{});
        thrust::device_vector<Keypoint> selected(config.max_keypoints);
        thrust::device_vector<int> number(1,0);
        select<<<1,1>>>(ptr(candidates),candidates.size(),ptr(selected),ptr(number),p);
        result.timing.selection_ms = timer.stop();

        timer.start();
        // Đọc số điểm được giữ trước rồi chỉ chuyển phần kết quả có dữ liệu về CPU.
        int count = 0;
        check(cudaMemcpy(&count,ptr(number),sizeof(int),cudaMemcpyDeviceToHost),"copy keypoint count");

        if (count < 0 || count > config.max_keypoints) throw std::runtime_error("Invalid GPU keypoint count");
        result.keypoints.resize(count);

        if (count) check(cudaMemcpy(result.keypoints.data(),ptr(selected),count*sizeof(Keypoint),cudaMemcpyDeviceToHost),"copy keypoints");
        result.response_map = {input.image.width,input.image.height,std::vector<float>(map.size())};
        check(cudaMemcpy(result.response_map.pixels.data(),ptr(map),map.size()*sizeof(float),cudaMemcpyDeviceToHost),"copy response map");
        result.timing.transfer_ms += timer.stop();
        // Tổng khoảng xử lý thiết bị gồm Thrust/cấp phát trong khoảng đo, không phải timing kernel thuần.
        result.timing.kernel_ms = result.timing.pyramid_ms+result.timing.detection_ms+result.timing.selection_ms+result.timing.response_ms;

    // Giải phóng bộ đệm và sự kiện CUDA trước khi ghi nhận thời gian toàn bộ stage.
    }

    // Vẽ ảnh phục vụ báo cáo, không thuộc phần phát hiện keypoint trên GPU.
    dog::visualize(result,input.image);
    dog::validate_result(result,input,config);
    result.timing.total_ms = dog::elapsed(total);

    return result;
}

Stage2Result V1__keypoint_detection_process(const Stage2Input& in, const Stage2Config& config) {
    return V1__keypoint_detection_DoG(in,config);
}
