// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Extends the team's Object/Input/Output contract; clear() matches stage2-Harris.
#pragma once
#include <string>
class Object {
public:
    virtual ~Object() = default;
    virtual std::string getType() const = 0;
    virtual std::string printInfo() const = 0;
    virtual Object* clone() const = 0;
    virtual void clear() = 0;
};
class Data : public Object { public: ~Data() override = default; };
class Input : public Data { public: ~Input() override = default; };
class Output : public Data { public: ~Output() override = default; };
