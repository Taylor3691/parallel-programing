// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Internal helpers shared by the public functions and correctness tests.
#pragma once
#include "stage1.hpp"
namespace stage1_detail {
void validate_config(const Stage1Config&);
void validate_color(const ColorImage&);
void validate_gray(const GrayImage&);
std::vector<double> kernel(const Stage1Config&);
int border_index(int,int,BorderMode);
GrayImage blur_with_kernel(const GrayImage&,const Stage1Config&,const std::vector<double>&);
std::uint8_t quantize(double);
}
