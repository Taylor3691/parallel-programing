// Tác giả: nhóm Stage 2 (có AI hỗ trợ; xem documents/stage2-dog.md).
#include "2-keypoint-detection/service.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
int integer(const std::string& text) {
    std::size_t end = 0;
    int result = std::stoi(text,&end);

    if (end != text.size()) throw std::invalid_argument("Invalid integer: "+text);

    return result;
}

float number(const std::string& text) {
    std::size_t end = 0;
    float result = std::stof(text,&end);

    if (end != text.size()) throw std::invalid_argument("Invalid number: "+text);

    return result;
}

std::string token(std::istream& file) {
    std::string out;
    char ch;

    while (file.get(ch)) {
        if (ch == '#') { file.ignore(std::numeric_limits<std::streamsize>::max(),'\n'); continue; }

        if (!std::isspace(static_cast<unsigned char>(ch))) { out += ch; break; }
    }

    while (file.get(ch)) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (ch == '\r' && file.peek() == '\n') file.get();
            break;
        }

        if (ch == '#') { file.ignore(std::numeric_limits<std::streamsize>::max(),'\n'); break; }
        out += ch;
    }

    if (out.empty()) throw std::runtime_error("Incomplete PGM header/data");

    return out;
}

GrayImage read_pgm(const std::string& path) {
    std::ifstream file(path,std::ios::binary);

    if (!file) throw std::runtime_error("Cannot open input: "+path);
    std::string magic = token(file);
    int w = integer(token(file)), h = integer(token(file)), maximum = integer(token(file));

    if ((magic != "P5" && magic != "P2") || w <= 0 || h <= 0 || w > 16384 || h > 16384 || maximum < 1 || maximum > 65535)
        throw std::runtime_error("Expected P2/P5 grayscale PGM, dimensions <=16384, maxval 1..65535");
    GrayImage image{w,h,std::vector<float>(static_cast<std::size_t>(w)*h)};

    for (float& pixel : image.pixels) {
        int raw = 0;

        if (magic == "P2") raw = integer(token(file));
        else {
            int a = file.get();

            if (a == EOF) throw std::runtime_error("Truncated PGM input");
            raw = a;

            if (maximum > 255) {
                int b = file.get();

                if (b == EOF) throw std::runtime_error("Truncated 16-bit PGM input");
                raw = (a<<8)|b;
            }
        }

        if (raw < 0 || raw > maximum) throw std::runtime_error("Invalid PGM pixel");
        pixel = static_cast<float>(raw)/maximum;
    }

    return image;
}

Stage2Config read_config(const std::string& path) {
    Stage2Config config;
    std::ifstream file(path);

    if (!file) throw std::runtime_error("Cannot open config: "+path);
    std::string line;

    while (std::getline(file,line)) {
        line = line.substr(0,line.find('#'));
        auto equal = line.find('=');
        auto trim = [](std::string s) {
            auto first = s.find_first_not_of(" \t\r\n");

            return first == std::string::npos ? std::string{} : s.substr(first,s.find_last_not_of(" \t\r\n")-first+1);
        };

        if (trim(line).empty()) continue;

        if (equal == std::string::npos) throw std::runtime_error("Config requires key=value");
        auto key = trim(line.substr(0,equal)), val = trim(line.substr(equal+1));

        if (key == "num_octaves") config.num_octaves = integer(val);
        else if (key == "scales_per_octave") config.scales_per_octave = integer(val);
        else if (key == "base_sigma") config.base_sigma = number(val);
        else if (key == "input_sigma") config.input_sigma = number(val);
        else if (key == "response_threshold") config.response_threshold = number(val);
        else if (key == "edge_threshold") config.edge_threshold = number(val);
        else if (key == "refinement_steps") config.refinement_steps = integer(val);
        else if (key == "nms_radius") config.nms_radius = integer(val);
        else if (key == "max_keypoints") config.max_keypoints = integer(val);
        else if (key == "border_size") config.border_size = integer(val);
        else throw std::runtime_error("Unknown DoG parameter: "+key);
    }

    return config;
}

std::string json_string(const std::string& text) {
    std::string out = "\"";
    const char* hex = "0123456789abcdef";

    for (unsigned char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += static_cast<char>(c); }
        else if (c < 32) { out += "\\u00"; out += hex[c>>4]; out += hex[c&15]; }
        else out += static_cast<char>(c);
    }

    return out + '"';
}

std::string csv_string(const std::string& text) {
    std::string out = "\"";

    for (char c : text) { if (c == '"') out += '"'; out += c; }

    return out + '"';
}

std::ofstream output_file(const std::filesystem::path& path, bool binary = false) {
    std::ofstream file;
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file.open(path,binary ? std::ios::out|std::ios::binary : std::ios::out);

    return file;
}

void save_trace(const Stage2Result& r, const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    auto manifest = output_file(directory/"layers.csv");
    manifest << "kind,octave,layer,width,height,sigma,file\n" << std::setprecision(9);

    for (std::size_t o = 0; o < r.pyramid_trace.size(); ++o) {
        const auto& octave = r.pyramid_trace[o];

        for (int kind = 0; kind < 2; ++kind) {
            const auto& layers = kind ? octave.differences : octave.gaussian;

            for (std::size_t s = 0; s < layers.size(); ++s) {
                const auto& image = layers[s];
                std::string name = std::string(kind ? "dog" : "gaussian")+"_"+std::to_string(o)+"_"+std::to_string(s)+".csv";
                auto file = output_file(directory/name);
                file << std::setprecision(9);

                for (int y = 0; y < image.height; ++y) {
                    for (int x = 0; x < image.width; ++x) {
                        if (x) file << ',';
                        file << image.pixels[static_cast<std::size_t>(y)*image.width+x];
                    }

                    file << '\n';
                }

                manifest << (kind ? "dog" : "gaussian") << ',' << o << ',' << s << ',' << image.width << ',' << image.height
                         << ',' << r.config.base_sigma*std::pow(2.0, o+static_cast<double>(s)/r.config.scales_per_octave)
                         << ',' << name << '\n';
            }
        }
    }

    auto points = [&](const char* name, const std::vector<Keypoint>& keys) {
        auto file = output_file(directory/name);
        file << "x,y,response,scale,angle,octave,layer\n" << std::setprecision(9);

        for (const auto& k : keys)
            file << k.x << ',' << k.y << ',' << k.response << ',' << k.scale << ',' << k.angle << ',' << k.octave << ',' << k.layer << '\n';
    };
    points("extrema.csv",r.extrema_trace);
    points("refined.csv",r.refined_trace);
    points("filtered.csv",r.filtered_trace);
    points("selected.csv",r.keypoints);
}

void save(const Stage2Result& r, const std::string& directory, int runs, double minimum) {
    std::filesystem::create_directories(directory);
    auto path = [&](const char* name) { return std::filesystem::path(directory)/name; };
    auto csv = output_file(path("keypoints.csv"));
    csv << "x,y,response,scale,angle,image_id,octave,layer,algorithm,version,width,height\n" << std::setprecision(9);

    for (const auto& k : r.keypoints)
        csv << k.x << ',' << k.y << ',' << k.response << ',' << k.scale << ',' << k.angle << ','
            << csv_string(r.image_id) << ',' << k.octave << ',' << k.layer << ',' << csv_string(r.algorithm)
            << ',' << r.version << ',' << r.response_map.width << ',' << r.response_map.height << '\n';
    csv.close();
    auto ppm = output_file(path("keypoints.ppm"),true);
    ppm << "P6\n" << r.visualization.width << ' ' << r.visualization.height << "\n255\n";
    ppm.write(reinterpret_cast<const char*>(r.visualization.pixels.data()),r.visualization.pixels.size());
    ppm.close();
    auto response = output_file(path("response.csv"));
    response << std::setprecision(9);

    for (int y = 0; y < r.response_map.height; ++y) {
        for (int x = 0; x < r.response_map.width; ++x) {
            if (x) response << ',';
            response << r.response_map.pixels[static_cast<std::size_t>(y)*r.response_map.width+x];
        }

        response << '\n';
    }

    response.close();
    auto pgm = output_file(path("response.pgm"),true);
    pgm << "P5\n" << r.response_map.width << ' ' << r.response_map.height << "\n255\n";
    float maximum = *std::max_element(r.response_map.pixels.begin(),r.response_map.pixels.end());

    for (float value : r.response_map.pixels) pgm.put(static_cast<char>(maximum > 0 ? std::lround(value/maximum*255) : 0));
    pgm.close();
    auto metadata = output_file(path("metadata.json"));
    const auto& t = r.timing;
    const auto& c = r.config;
    metadata << std::setprecision(9)
        << "{\n  \"algorithm\": " << json_string(r.algorithm) << ",\n  \"image_id\": " << json_string(r.image_id)
        << ",\n  \"device\": " << json_string(r.device_name) << ",\n  \"version\": " << r.version
        << ",\n  \"width\": " << r.response_map.width << ",\n  \"height\": " << r.response_map.height
        << ",\n  \"keypoints\": " << r.keypoints.size() << ",\n  \"runs\": " << runs
        << ",\n  \"config\": {\"num_octaves\": " << c.num_octaves << ", \"scales_per_octave\": " << c.scales_per_octave
        << ", \"base_sigma\": " << c.base_sigma << ", \"input_sigma\": " << c.input_sigma
        << ", \"response_threshold\": " << c.response_threshold << ", \"edge_threshold\": " << c.edge_threshold
        << ", \"refinement_steps\": " << c.refinement_steps << ", \"nms_radius\": " << c.nms_radius
        << ", \"max_keypoints\": " << c.max_keypoints << ", \"border_size\": " << c.border_size << "},\n"
        << "  \"mean_ms\": {\"pyramid\": " << t.pyramid_ms << ", \"detection\": " << t.detection_ms
        << ", \"selection\": " << t.selection_ms << ", \"response\": " << t.response_ms
        << ", \"visualization\": " << t.visualization_ms << ", \"device_stages\": " << t.kernel_ms
        << ", \"transfer\": " << t.transfer_ms << ", \"end_to_end\": " << t.total_ms << "},\n"
        << "  \"minimum_end_to_end_ms\": " << minimum << "\n}\n";
    metadata.close();
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "stage2_dog input.pgm output_directory [--version 0|1] [--runs N] [--config dog.conf] [--image-id left|right] [--trace 0|1]\n";

            return 0;
        }

        if (argc < 3 || (argc-3)%2) throw std::invalid_argument("Use --help for usage");
        int version = 0, runs = 5, trace = 0;
        Stage2Config config;
        Stage2Input input;
        input.image_id = std::filesystem::path(argv[1]).stem().string();

        for (int i = 3; i < argc; i += 2) {
            std::string option = argv[i];

            if (option == "--version") version = integer(argv[i+1]);
            else if (option == "--runs") runs = integer(argv[i+1]);
            else if (option == "--config") config = read_config(argv[i+1]);
            else if (option == "--trace") trace = integer(argv[i+1]);
            else if (option == "--image-id") input.image_id = argv[i+1];
            else throw std::invalid_argument("Unknown option: "+option);
        }

        if (runs < 1 || runs > 10000) throw std::invalid_argument("runs must be 1..10000");

        if (trace != 0 && trace != 1) throw std::invalid_argument("trace must be 0 or 1");
        DoGService service(config,version);
        input.image = read_pgm(argv[1]);
        auto run = [&]() {
            std::unique_ptr<Output> output(service.excute(&input));

            return std::move(*dynamic_cast<Stage2Result*>(output.get()));
        };

        // Chạy khởi động một lần không tính thời gian, bao gồm khởi tạo ngữ cảnh CUDA.
        run();
        Stage2Timing sum;

        Stage2Result result;
        double minimum = std::numeric_limits<double>::max();

        for (int i = 0; i < runs; ++i) {
            result = run();
            const auto& t = result.timing;
            sum.pyramid_ms += t.pyramid_ms; sum.detection_ms += t.detection_ms;
            sum.selection_ms += t.selection_ms; sum.response_ms += t.response_ms;
            sum.visualization_ms += t.visualization_ms; sum.kernel_ms += t.kernel_ms;
            sum.transfer_ms += t.transfer_ms; sum.total_ms += t.total_ms;
            minimum = std::min(minimum,t.total_ms);
        }

        sum.pyramid_ms /= runs; sum.detection_ms /= runs; sum.selection_ms /= runs;
        sum.response_ms /= runs; sum.visualization_ms /= runs; sum.kernel_ms /= runs;
        sum.transfer_ms /= runs; sum.total_ms /= runs;
        result.timing = sum;
        save(result,argv[2],runs,minimum);

        if (trace) {
            // Chạy riêng sau benchmark để không tính chi phí thu thập dữ liệu minh họa vào timing.
            config.capture_trace = true;
            DoGService trace_service(config,version);
            std::unique_ptr<Output> traced(trace_service.excute(&input));
            save_trace(*dynamic_cast<Stage2Result*>(traced.get()),std::filesystem::path(argv[2])/"trace");
        }

        std::cout << result.device_name << " | DoG V" << version << " | " << input.image.width << 'x' << input.image.height
                  << " | " << result.keypoints.size() << " keypoints | mean " << sum.total_ms << " ms | min " << minimum << " ms\n";

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Stage 2: " << error.what() << '\n';

        return 1;
    }
}
