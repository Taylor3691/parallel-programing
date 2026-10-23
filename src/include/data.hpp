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


class Input : public Object {
public:
    virtual ~Input() = default;
};


class Output : public Object {
public:
    virtual ~Output() = default;
};
#pragma once

#include <string>

class Object{

public: 
    virtual ~Object() = default;

public:
    virtual std::string getType() const = 0;
    virtual std::string printInfo() const = 0;
    virtual Object* clone() const = 0;
    virtual void clear() = 0;
};

using Data = Object;


class Input : public Object{

public: 
    virtual ~Input() = default;

};

class Output : public Object{

public: 
    virtual ~Output() = default;
    
};
