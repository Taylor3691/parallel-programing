#pragma once

#include <string>

class Object{

public: 
    virtual ~Object() = default;

public:
    virtual std::string getType() const = 0;
    virtual std::string printInfo() const = 0;
    virtual Object* clone() const = 0;
    virtual void clear() const = 0;
};

