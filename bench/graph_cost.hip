#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

__global__ void empty_wave() {
    asm volatile("");
}

__global__ void stream_copy(const uint4 * __restrict__ src, uint4 * __restrict__ dst) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i]       = src[i];
}

// Consume every vector, but only write one checksum per wave.
__global__ void stream_read(const uint4 * __restrict__ src, unsigned * __restrict__ dst) {
    const auto i   = blockIdx.x * blockDim.x + threadIdx.x;
    const auto v   = src[i];
    unsigned   sum = v.x + v.y + v.z + v.w;
    for (int shift = 16; shift; shift >>= 1) {
        sum += __shfl_xor(sum, shift, 32);
    }
    if (threadIdx.x % 32 == 0) {
        dst[i / 32] = sum;
    }
}

struct Shape {
    dim3 grid, block;
};

// rocprofv3 grid dimensions count threads. HIP launches count blocks.
std::vector<Shape> read_shapes() {
    std::vector<Shape> shapes;
    unsigned           x, y, z, a, b, c;
    while (std::cin >> x) {
        if (!(std::cin >> y >> z >> a >> b >> c) || !x || !y || !z || !a || !b || !c || x % a || y % b || z % c) {
            throw std::runtime_error("invalid grid or workgroup");
        }
        shapes.push_back({ dim3(x / a, y / b, z / c), dim3(a, b, c) });
    }
    if (!std::cin.eof() || shapes.empty()) {
        throw std::runtime_error("expected a whitespace-separated dispatch list");
    }
    return shapes;
}

template <class Launch> void measure(hipStream_t stream, const char * label, int count, Launch launch) {
    hipEvent_t start, end;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    std::array<float, 11> samples{};
    launch();
    check(hipStreamSynchronize(stream));
    for (auto & ms : samples) {
        check(hipEventRecord(start, stream));
        launch();
        check(hipEventRecord(end, stream));
        check(hipEventSynchronize(end));
        check(hipEventElapsedTime(&ms, start, end));
    }
    std::sort(samples.begin(), samples.end());
    std::printf("%s n=%d ms=%.6f range=[%.6f,%.6f]\n", label, count, samples[5], samples.front(), samples.back());
    check(hipEventDestroy(start));
    check(hipEventDestroy(end));
}

void graph_test(hipStream_t stream) {
    const auto shapes = read_shapes();
    for (int mode : { 0, 1, 2 }) {
        hipGraph_t     graph;
        hipGraphExec_t exec;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        int count = 0;
        for (const auto & s : shapes) {
            empty_wave<<<mode == 2 ? s.grid : dim3(1), mode == 2 ? s.block : dim3(32), 0, stream>>>();
            ++count;
            if (mode == 0) {
                break;
            }
        }
        check(hipStreamEndCapture(stream, &graph));
        size_t nodes = 0;
        check(hipGraphGetNodes(graph, nullptr, &nodes));
        if (nodes != size_t(count)) {
            throw std::runtime_error("capture lost dispatches");
        }
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        measure(stream, mode == 2 ? "original-grids" : "one-wave", count, [&] { check(hipGraphLaunch(exec, stream)); });
        check(hipGraphExecDestroy(exec));
        check(hipGraphDestroy(graph));
    }
}

void copy_test(hipStream_t stream) {
    constexpr size_t MiB = 1024 * 1024;
    uint4 *          src;
    uint4 *          dst;
    check(hipMalloc(&src, 512 * MiB));
    check(hipMalloc(&dst, 512 * MiB));
    check(hipMemsetAsync(src, 0x5a, 512 * MiB, stream));
    check(hipMemsetAsync(dst, 0, 512 * MiB, stream));
    for (int mib : { 64, 128, 256, 512 }) {
        const size_t elements = mib * MiB / sizeof(uint4);
        measure(stream, "copy-MiB", mib, [&] {
            stream_copy<<<elements / 256, 256, 0, stream>>>(src, dst);
            check(hipGetLastError());
        });
        uint4 last{};
        check(hipMemcpy(&last, dst + elements - 1, sizeof(last), hipMemcpyDeviceToHost));
        if (last.x != 0x5a5a5a5a || last.w != last.x) {
            throw std::runtime_error("copy tail mismatch");
        }
        auto * sums = reinterpret_cast<unsigned *>(dst);
        measure(stream, "read-MiB", mib, [&] {
            stream_read<<<elements / 256, 256, 0, stream>>>(src, sums);
            check(hipGetLastError());
        });
        unsigned tail = 0;
        check(hipMemcpy(&tail, sums + elements / 32 - 1, sizeof(tail), hipMemcpyDeviceToHost));
        if (tail != 128u * 0x5a5a5a5au) {
            throw std::runtime_error("read tail mismatch");
        }
    }
    check(hipFree(dst));
    check(hipFree(src));
}
}  // namespace

int main(int argc, char ** argv) try {
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (argc == 2 && std::string(argv[1]) == "copy") {
        copy_test(stream);
    } else if (argc == 2 && std::string(argv[1]) == "graph") {
        graph_test(stream);
    } else {
        throw std::runtime_error("usage: graph_cost copy | graph_cost graph < shapes.txt");
    }
    check(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
