#pragma once
#include <ctime>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

inline int64_t now_ns() {
    timespec stamp{};
    if (clock_gettime(CLOCK_MONOTONIC, &stamp)) throw std::runtime_error("CLOCK_MONOTONIC failed");
    return int64_t(stamp.tv_sec)*1000000000 + stamp.tv_nsec;
}

inline void marker(const std::string &path, const std::string &id, uint64_t count,
                   int64_t start, int64_t end) {
    std::ofstream out(path);
    out << "run_id,logical_ops,start_mono_ns,end_mono_ns\n"
        << id << ',' << count << ',' << start << ',' << end << '\n';
    if (!out) throw std::runtime_error("marker write failed");
}

inline std::vector<float> read_floats(const std::string &path, size_t count) {
    std::vector<float> values(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(values.data()), count * sizeof(float));
    if (!in || in.peek() != EOF) throw std::runtime_error("invalid operand " + path);
    return values;
}

inline void write_floats(const std::string &path, const std::vector<float> &values) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    if (!out) throw std::runtime_error("output write failed");
}
