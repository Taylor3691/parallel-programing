<<<<<<< HEAD
// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Preserves the Service API from the team's service.h.
#pragma once
#include "data.hpp"
class Service {
public:
    virtual ~Service() = default;
    // Caller owns returned Output; use std::unique_ptr<Output>.
=======
#pragma once

#include "data.hpp"

#include <string>


class Service {
public:
    virtual ~Service() = default;

public:
>>>>>>> 2e9aaed56f8cb3f9bee890c6ad094800364a2546
    virtual Output* execute(const Input*) const = 0;
    virtual std::string getName() const = 0;
    virtual double getExecutionTime() const = 0;
};
