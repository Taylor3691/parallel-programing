#include "image_io.hpp"
#include "../2-keypoint-detection/stage2_types.hpp"

#include <fstream>
#include <cmath>
#include <algorithm>
#include <cstring>

namespace ImageIO {

#pragma pack(push, 1)
    struct BMPFileHeader {
        uint16_t file_type{ 0x4D42 }; // 'BM'
        uint32_t file_size{ 0 };
        uint16_t reserved1{ 0 };
        uint16_t reserved2{ 0 };
        uint32_t offset_data{ 0 };
    };

    struct BMPInfoHeader {
        uint32_t size{ 40 };
        int32_t width{ 0 };
        int32_t height{ 0 };
        uint16_t planes{ 1 };
        uint16_t bit_count{ 0 };
        uint32_t compression{ 0 };
        uint32_t size_image{ 0 };
        int32_t x_pixels_per_meter{ 0 };
        int32_t y_pixels_per_meter{ 0 };
        uint32_t colors_used{ 0 };
        uint32_t colors_important{ 0 };
    };
#pragma pack(pop)

    bool saveBMP(const std::string& filename, const ColorImage& img) {
        if (img.empty()) return false;

        int width = img.width;
        int height = img.height;
        int row_stride = (width * 3 + 3) & (~3);
        uint32_t image_size = static_cast<uint32_t>(row_stride * height);
        uint32_t file_size = sizeof(BMPFileHeader) + sizeof(BMPInfoHeader) + image_size;

        BMPFileHeader file_header;
        file_header.file_size = file_size;
        file_header.offset_data = sizeof(BMPFileHeader) + sizeof(BMPInfoHeader);

        BMPInfoHeader info_header;
        info_header.width = width;
        info_header.height = height; // positive height means bottom-up
        info_header.bit_count = 24;
        info_header.size_image = image_size;

        std::ofstream out(filename, std::ios::binary);
        if (!out.is_open()) return false;

        out.write(reinterpret_cast<const char*>(&file_header), sizeof(file_header));
        out.write(reinterpret_cast<const char*>(&info_header), sizeof(info_header));

        std::vector<uint8_t> row_buffer(row_stride, 0);

        // BMP is stored bottom-up
        for (int y = height - 1; y >= 0; --y) {
            for (int x = 0; x < width; ++x) {
                uint8_t r, g, b;
                img.getPixel(x, y, r, g, b);
                // BMP 24-bit expects BGR order
                row_buffer[x * 3 + 0] = b;
                row_buffer[x * 3 + 1] = g;
                row_buffer[x * 3 + 2] = r;
            }
            out.write(reinterpret_cast<const char*>(row_buffer.data()), row_stride);
        }

        return true;
    }

    bool saveBMP(const std::string& filename, const GrayImage& img) {
        if (img.empty()) return false;

        int width = img.width;
        int height = img.height;
        int row_stride = (width + 3) & (~3);
        uint32_t palette_size = 256 * 4;
        uint32_t image_size = static_cast<uint32_t>(row_stride * height);
        uint32_t file_size = sizeof(BMPFileHeader) + sizeof(BMPInfoHeader) + palette_size + image_size;

        BMPFileHeader file_header;
        file_header.file_size = file_size;
        file_header.offset_data = sizeof(BMPFileHeader) + sizeof(BMPInfoHeader) + palette_size;

        BMPInfoHeader info_header;
        info_header.width = width;
        info_header.height = height;
        info_header.bit_count = 8;
        info_header.size_image = image_size;
        info_header.colors_used = 256;

        std::ofstream out(filename, std::ios::binary);
        if (!out.is_open()) return false;

        out.write(reinterpret_cast<const char*>(&file_header), sizeof(file_header));
        out.write(reinterpret_cast<const char*>(&info_header), sizeof(info_header));

        // Write grayscale palette (B, G, R, 0)
        for (int i = 0; i < 256; ++i) {
            uint8_t entry[4] = { static_cast<uint8_t>(i), static_cast<uint8_t>(i), static_cast<uint8_t>(i), 0 };
            out.write(reinterpret_cast<const char*>(entry), 4);
        }

        std::vector<uint8_t> row_buffer(row_stride, 0);
        for (int y = height - 1; y >= 0; --y) {
            for (int x = 0; x < width; ++x) {
                row_buffer[x] = img.at(x, y);
            }
            out.write(reinterpret_cast<const char*>(row_buffer.data()), row_stride);
        }

        return true;
    }

    bool saveNormalizedFloatBMP(const std::string& filename, const FloatImage& img, bool highlight_positive, float gamma) {
        if (img.empty()) return false;

        float min_val = 1e30f;
        float max_val = -1e30f;

        for (float val : img.data) {
            if (highlight_positive) {
                if (val > max_val) max_val = val;
            }
            else {
                if (val < min_val) min_val = val;
                if (val > max_val) max_val = val;
            }
        }

        if (highlight_positive) {
            min_val = 0.0f;
            if (max_val <= 0.0f) max_val = 1.0f;
        }
        else {
            if (max_val <= min_val) max_val = min_val + 1.0f;
        }

        float range = max_val - min_val;
        GrayImage norm_img(img.width, img.height);

        for (int y = 0; y < img.height; ++y) {
            for (int x = 0; x < img.width; ++x) {
                float v = img.at(x, y);
                if (v < min_val) v = min_val;
                if (v > max_val) v = max_val;
                float normalized = (v - min_val) / range;
                if (gamma > 0.0f && gamma != 1.0f && normalized > 0.0f) {
                    normalized = std::pow(normalized, gamma);
                }
                norm_img.at(x, y) = static_cast<uint8_t>(std::clamp(normalized * 255.0f, 0.0f, 255.0f));
            }
        }

        return saveBMP(filename, norm_img);
    }

    bool loadBMP(const std::string& filename, GrayImage& img) {
        ColorImage color;
        if (!loadBMP(filename, color)) return false;

        img.resize(color.width, color.height);
        for (int y = 0; y < color.height; ++y) {
            for (int x = 0; x < color.width; ++x) {
                uint8_t r, g, b;
                color.getPixel(x, y, r, g, b);
                // Standard Luminance conversion: 0.299*R + 0.587*G + 0.114*B
                img.at(x, y) = static_cast<uint8_t>(0.299f * r + 0.587f * g + 0.114f * b);
            }
        }
        return true;
    }

    bool loadBMP(const std::string& filename, ColorImage& img) {
        std::ifstream in(filename, std::ios::binary);
        if (!in.is_open()) return false;

        BMPFileHeader file_header;
        BMPInfoHeader info_header;

        in.read(reinterpret_cast<char*>(&file_header), sizeof(file_header));
        in.read(reinterpret_cast<char*>(&info_header), sizeof(info_header));

        if (file_header.file_type != 0x4D42) return false; // Not a BMP
        if (info_header.bit_count != 24 && info_header.bit_count != 8) return false;

        int width = info_header.width;
        int height = std::abs(info_header.height);
        bool bottom_up = (info_header.height > 0);

        img.resize(width, height);

        if (info_header.bit_count == 24) {
            int row_stride = (width * 3 + 3) & (~3);
            std::vector<uint8_t> row_buffer(row_stride);

            in.seekg(file_header.offset_data, std::ios::beg);

            for (int y = 0; y < height; ++y) {
                in.read(reinterpret_cast<char*>(row_buffer.data()), row_stride);
                int row_y = bottom_up ? (height - 1 - y) : y;
                for (int x = 0; x < width; ++x) {
                    uint8_t b = row_buffer[x * 3 + 0];
                    uint8_t g = row_buffer[x * 3 + 1];
                    uint8_t r = row_buffer[x * 3 + 2];
                    img.setPixel(x, row_y, r, g, b);
                }
            }
            return true;
        }
        else if (info_header.bit_count == 8) {
            // 8-bit palette
            uint32_t palette_entries = info_header.colors_used == 0 ? 256 : info_header.colors_used;
            std::vector<uint8_t> palette(palette_entries * 4);
            in.read(reinterpret_cast<char*>(palette.data()), palette_entries * 4);

            int row_stride = (width + 3) & (~3);
            std::vector<uint8_t> row_buffer(row_stride);

            in.seekg(file_header.offset_data, std::ios::beg);

            for (int y = 0; y < height; ++y) {
                in.read(reinterpret_cast<char*>(row_buffer.data()), row_stride);
                int row_y = bottom_up ? (height - 1 - y) : y;
                for (int x = 0; x < width; ++x) {
                    uint8_t idx = row_buffer[x];
                    uint8_t b = palette[idx * 4 + 0];
                    uint8_t g = palette[idx * 4 + 1];
                    uint8_t r = palette[idx * 4 + 2];
                    img.setPixel(x, row_y, r, g, b);
                }
            }
            return true;
        }

        return false;
    }

    void drawCircle(ColorImage& img, int cx, int cy, int radius, uint8_t r, uint8_t g, uint8_t b) {
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                float dist = std::sqrt(static_cast<float>(dx * dx + dy * dy));
                if (std::abs(dist - radius) < 0.8f || (radius <= 2 && dist <= radius)) {
                    img.setPixel(cx + dx, cy + dy, r, g, b);
                }
            }
        }
    }

    void drawCross(ColorImage& img, int cx, int cy, int radius, uint8_t r, uint8_t g, uint8_t b) {
        for (int d = -radius; d <= radius; ++d) {
            img.setPixel(cx + d, cy, r, g, b);
            img.setPixel(cx, cy + d, r, g, b);
        }
    }

    GrayImage createSyntheticCornerTestImage(int width, int height) {
        GrayImage img(width, height, 220); // light background

        // Checkerboard pattern in top-left
        int cell_size = 30;
        int board_w = 6 * cell_size;
        int board_h = 6 * cell_size;
        int start_x = 40;
        int start_y = 40;

        for (int y = start_y; y < start_y + board_h && y < height; ++y) {
            for (int x = start_x; x < start_x + board_w && x < width; ++x) {
                int cx = (x - start_x) / cell_size;
                int cy = (y - start_y) / cell_size;
                if ((cx + cy) % 2 == 1) {
                    img.at(x, y) = 30; // dark square
                }
            }
        }

        // A high-contrast rectangle in the center-right
        int rect_x = start_x + board_w + 40;
        int rect_y = 60;
        int rect_w = 80;
        int rect_h = 100;
        for (int y = rect_y; y < rect_y + rect_h && y < height; ++y) {
            for (int x = rect_x; x < rect_x + rect_w && x < width; ++x) {
                img.at(x, y) = 20;
            }
        }

        // A white inner diamond inside the rectangle
        int diamond_cx = rect_x + rect_w / 2;
        int diamond_cy = rect_y + rect_h / 2;
        int diamond_r = 25;
        for (int dy = -diamond_r; dy <= diamond_r; ++dy) {
            for (int dx = -diamond_r; dx <= diamond_r; ++dx) {
                if (std::abs(dx) + std::abs(dy) <= diamond_r) {
                    int px = diamond_cx + dx;
                    int py = diamond_cy + dy;
                    if (px >= 0 && px < width && py >= 0 && py < height) {
                        img.at(px, py) = 240;
                    }
                }
            }
        }

        return img;
    }

    GrayImage createSyntheticMultiShapeImage(int width, int height) {
        GrayImage img(width, height, 220); // light gray background

        // 1. Isosceles Triangle (Apex pointing up: sharp acute angle at apex)
        int tri_top_x = 90;
        int tri_top_y = 40;
        int tri_h = 90;
        int tri_half_w = 45;
        for (int y = tri_top_y; y <= tri_top_y + tri_h && y < height; ++y) {
            float progress = static_cast<float>(y - tri_top_y) / tri_h;
            int cur_half_w = static_cast<int>(progress * tri_half_w);
            for (int x = tri_top_x - cur_half_w; x <= tri_top_x + cur_half_w && x < width; ++x) {
                if (x >= 0) img.at(x, y) = 30; // dark triangle
            }
        }

        // 2. High-contrast Plus / Cross shape (tests orthogonal concave interior and exterior corners)
        int cross_cx = 260;
        int cross_cy = 85;
        int arm_len = 35;
        int arm_thick = 12;
        for (int y = cross_cy - arm_len; y <= cross_cy + arm_len && y < height; ++y) {
            for (int x = cross_cx - arm_len; x <= cross_cx + arm_len && x < width; ++x) {
                if (x >= 0 && y >= 0) {
                    bool in_vbar = (std::abs(x - cross_cx) <= arm_thick) && (std::abs(y - cross_cy) <= arm_len);
                    bool in_hbar = (std::abs(y - cross_cy) <= arm_thick) && (std::abs(x - cross_cx) <= arm_len);
                    if (in_vbar || in_hbar) {
                        img.at(x, y) = 25; // dark cross
                    }
                }
            }
        }

        // 3. Step wedge (4 blocks of varying contrast: 35, 85, 145, 250)
        int step_y = 190;
        int step_h = 60;
        int step_w = 40;
        int step_start_x = 40;
        uint8_t gray_levels[4] = {35, 85, 145, 250};
        for (int step = 0; step < 4; ++step) {
            int sx = step_start_x + step * step_w;
            for (int y = step_y; y < step_y + step_h && y < height; ++y) {
                for (int x = sx; x < sx + step_w && x < width; ++x) {
                    if (x >= 0 && y >= 0) {
                        img.at(x, y) = gray_levels[step];
                    }
                }
            }
        }

        // 4. Hexagonal polygon (tests 120-degree obtuse corners)
        int hex_cx = 280;
        int hex_cy = 220;
        int hex_r = 35;
        for (int y = hex_cy - hex_r; y <= hex_cy + hex_r && y < height; ++y) {
            for (int x = hex_cx - hex_r; x <= hex_cx + hex_r && x < width; ++x) {
                if (x >= 0 && y >= 0) {
                    float dx = static_cast<float>(std::abs(x - hex_cx));
                    float dy = static_cast<float>(std::abs(y - hex_cy));
                    if (dy <= hex_r && (0.577f * dx + dy * 0.5f) <= hex_r * 0.5f + 1.0f && dx <= hex_r * 0.866f) {
                        img.at(x, y) = 40;
                    }
                }
            }
        }

        return img;
    }

    ColorImage grayToColor(const GrayImage& gray) {
        ColorImage color(gray.width, gray.height);
        for (int y = 0; y < gray.height; ++y) {
            for (int x = 0; x < gray.width; ++x) {
                uint8_t v = gray.at(x, y);
                color.setPixel(x, y, v, v, v);
            }
        }
        return color;
    }

    ColorImage drawKeypoints(const ColorImage& srcColor, const std::vector<Keypoint>& keypoints, int radius) {
        ColorImage vis = srcColor; // copy
        for (const auto& kp : keypoints) {
            int kx = static_cast<int>(std::round(kp.x));
            int ky = static_cast<int>(std::round(kp.y));
            drawCircle(vis, kx, ky, radius, 255, 0, 0); // Red circle
            drawCross(vis, kx, ky, 1, 0, 255, 0);       // Green cross center
        }
        return vis;
    }

    ColorImage drawKeypoints(const GrayImage& srcGray, const std::vector<Keypoint>& keypoints, int radius) {
        ColorImage color = grayToColor(srcGray);
        return drawKeypoints(color, keypoints, radius);
    }

} // namespace ImageIO
