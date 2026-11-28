/**
 * @file data.hpp
 * @brief Declarations of base polymorphic Object, Input, and Output classes.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165), Nguyễn Tấn Hùng (23122007), Hoàng Minh Trung (23122014)
 * @date 2026-10-24
 */

#pragma once

#include <string>

class Object {
public:
    virtual ~Object() = default;

public:
    virtual std::string getType() const = 0;
    virtual std::string printInfo() const = 0;
    virtual Object* clone() const = 0;
    virtual void clear() = 0;
};

class Data : public Object {
public:
    virtual ~Data() = default;
};

class Input : public Object {
public:
    virtual ~Input() = default;
};

class Output : public Object {
public:
    virtual ~Output() = default;
};
