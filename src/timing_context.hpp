#ifndef TIMING_CONTEXT_HPP
#define TIMING_CONTEXT_HPP

#include <string>
#include <chrono>
#include <iostream>

class TimingContext {
private:
    std::string name;
    std::chrono::high_resolution_clock::time_point start;

public:
    TimingContext(std::string name) : name(name), start(std::chrono::high_resolution_clock::now()) {
        std::cerr << name << "." << std::endl;
    }

    ~TimingContext() {
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration<double>(end - start);
        std::cerr << name << " took " << duration.count() << " seconds." << std::endl;
    }

    TimingContext(const TimingContext&) = delete;
    TimingContext& operator=(const TimingContext&) = delete;

    TimingContext(TimingContext&&) = delete;
    TimingContext& operator=(TimingContext&&) = delete;

};

#endif // TIMING_CONTEXT_HPP