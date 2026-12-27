// Error checks, command-line options and small helpers.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

typedef unsigned long long u64;

[[noreturn]] inline void die(const std::string& message) {
    fprintf(stderr, "error: %s\n", message.c_str());
    fflush(stdout);
    std::_Exit(1);
}

[[noreturn]] inline void die_at(const char* file, int line, const char* call, const char* reason) {
    die(std::string(file) + ":" + std::to_string(line) + ": " + call + ": " + (reason ? reason : "unknown error"));
}

// CUDA runtime, CUDA driver, cuBLASLt and cuBLAS calls.
#define CUDA(call) do { cudaError_t status_ = (call); if (status_ != cudaSuccess) die_at(__FILE__, __LINE__, #call, cudaGetErrorString(status_)); } while (0)
#define DRV(call) do { CUresult status_ = (call); if (status_ != CUDA_SUCCESS) { const char* s = nullptr; cuGetErrorString(status_, &s); die_at(__FILE__, __LINE__, #call, s); } } while (0)
#define BLASLT(call) do { cublasStatus_t status_ = (call); if (status_ != CUBLAS_STATUS_SUCCESS) die_at(__FILE__, __LINE__, #call, cublasLtGetStatusString(status_)); } while (0)
#define BLAS(call) do { cublasStatus_t status_ = (call); if (status_ != CUBLAS_STATUS_SUCCESS) die_at(__FILE__, __LINE__, #call, cublasGetStatusString(status_)); } while (0)

// Options of the form --name value.
struct Options {
    std::map<std::string, std::string> values;

    std::string text(const std::string& name, const std::string& fallback) const {
        auto it = values.find(name);
        return it == values.end() ? fallback : it->second;
    }
    int number(const std::string& name, int fallback) const {
        auto it = values.find(name);
        if (it == values.end()) return fallback;
        char* end = nullptr;
        long v = strtol(it->second.c_str(), &end, 10);
        if (it->second.empty() || *end) die("--" + name + " needs a whole number, got '" + it->second + "'");
        return (int)v;
    }
};

inline double median(std::vector<double> v) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

inline FILE* open_output(const std::string& path) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) die("cannot write " + path);
    return f;
}

// run.json: one flat JSON object with the settings and per-run results.
class RunInfo {
    std::vector<std::pair<std::string, std::string>> fields;
public:
    void raw(const std::string& key, const std::string& json) { fields.push_back({key, json}); }
    void text(const std::string& key, const std::string& value) {
        std::string s = "\"";
        for (char c : value) { if (c == '"' || c == '\\') s += '\\'; s += c; }
        raw(key, s + "\"");
    }
    void number(const std::string& key, double value) {
        char b[64];
        snprintf(b, sizeof b, "%.10g", value);
        raw(key, std::isfinite(value) ? b : "null");
    }
    void write(const std::string& path) const {
        FILE* f = open_output(path);
        fprintf(f, "{\n");
        for (size_t i = 0; i < fields.size(); ++i)
            fprintf(f, "  \"%s\": %s%s\n", fields[i].first.c_str(), fields[i].second.c_str(), i + 1 < fields.size() ? "," : "");
        fprintf(f, "}\n");
        fclose(f);
    }
};
