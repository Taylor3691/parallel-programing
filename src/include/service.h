#pragma once

#include "data.h"
#include <string>


class Service{


public:
    virtual ~Service() = default;

public:
    virtual Output* execute(const Input*) const = 0;
    virtual std::string getName() const = 0;
    virtual double getExecutionTime() const = 0;
};
