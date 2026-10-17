// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Preserves the Service API from the team's service.h.
#pragma once
#include "data.hpp"
class Service {
public:
    virtual ~Service() = default;
    // Caller owns returned Output; use std::unique_ptr<Output>.
    virtual Output* execute(const Input*) const = 0;
    virtual std::string getName() const = 0;
    virtual double getExecutionTime() const = 0;
};
