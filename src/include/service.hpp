/**
 * @file service.hpp
 * @brief Declaration of abstract Service interface for pipeline stage execution.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165), Nguyễn Tấn Hùng (23122007), Hoàng Minh Trung (23122014)
 * @date 2026-10-23
 */

#pragma once

#include "data.hpp"

#include <string>


class Service {
public:
    virtual ~Service() = default;

public:
    virtual Output* execute(const Input*) const = 0;
    virtual std::string getName() const = 0;
    virtual double getExecutionTime() const = 0;
};
