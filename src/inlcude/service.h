#pragma once

#include "data.h"
#include <string>


class Service{


public:
    virtual ~Service() = default;

public:
    virtual Output* excute(const Input*) const = 0;
    virtual std::string getName() const = 0;
    virtual double getExcutionTime() const = 0;
};