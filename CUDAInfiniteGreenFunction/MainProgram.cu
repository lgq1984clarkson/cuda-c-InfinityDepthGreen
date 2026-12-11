
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "C:\Users\lgq98\Dropbox\clarkson_disk\research\Conference\ISOPE 2025\PAPER\2ndrevision\cuda-c-InfinityDepthGreen\CUDAInfiniteGreenFunction/Source/InfinityDepthGaussLaguerre.cuh"
#include "C:\Users\lgq98\Dropbox\clarkson_disk\research\Conference\ISOPE 2025\PAPER\2ndrevision\cuda-c-InfinityDepthGreen\CUDAInfiniteGreenFunction/Source/InfinityDepthGaussLegendre.cuh"
#include "C:\Users\lgq98\Dropbox\clarkson_disk\research\Conference\ISOPE 2025\PAPER\2ndrevision\cuda-c-InfinityDepthGreen\CUDAInfiniteGreenFunction/Source/InfinityDepthRegularGaussLegendreAdaptive.cuh"
#include "C:\Users\lgq98\Dropbox\clarkson_disk\research\Conference\ISOPE 2025\PAPER\2ndrevision\cuda-c-InfinityDepthGreen\CUDAInfiniteGreenFunction/Source/InfinityGlobal.cuh"
#include "C:\Users\lgq98\Dropbox\clarkson_disk\research\Conference\ISOPE 2025\PAPER\2ndrevision\cuda-c-InfinityDepthGreen\CUDAInfiniteGreenFunction/Source/InfinityDepthPolynominal.cuh"





#include <cuComplex.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>


#define CUDA_CHECK(call)                                                     \
do                                                                           \
{                                                                            \
    const cudaError_t errorCode = (call);                                    \
    if (errorCode != cudaSuccess)                                            \
    {                                                                        \
        std::cerr << "CUDA error at "                                        \
                  << __FILE__ << ":" << __LINE__                             \
                  << "\nError name: " << cudaGetErrorName(errorCode)         \
                  << "\nDescription: " << cudaGetErrorString(errorCode)      \
                  << std::endl;                                              \
        std::exit(EXIT_FAILURE);                                             \
    }                                                                        \
} while (false)


constexpr int NUM_FIRST_COMPONENTS = 3;
constexpr int NUM_SECOND_COMPONENTS = 3;


// ============================================================
// Test settings  (edit here)
// ============================================================
const std::vector<int> NUM_X_LIST =
{
    200, 500, 1000, 2000, 5000, 10000, 20000
};

constexpr int NUM_TRIALS = 5;                 // repetitions per numX
constexpr int THREADS_PER_BLOCK = 512;        // reduced automatically if a
// kernel cannot launch with it

constexpr int NUM_GAUSS_REGULAR = 125;        // Laguerre / Legendre nodes
constexpr int NUM_GAUSS_ADAPTIVE = 4;         // fixed nodes per sub-interval

// Turn individual methods on/off
constexpr bool RUN_REGULAR_LAGUERRE = true;
constexpr bool RUN_REGULAR_LEGENDRE = true;
constexpr bool RUN_GLOBAL = true;
constexpr bool RUN_ADAPTIVE = true;

constexpr double X_MIN = 0.001;
constexpr double X_MAX = 20.0;
constexpr double Y_MIN = 0.001;
constexpr double Y_MAX = 15.0;

// Fraction of currently free GPU memory that may be used.
constexpr double MEMORY_SAFETY_FRACTION = 0.85;

// Upper limit on points per chunk. This also limits HOST memory:
// host buffers = MAX_CHUNK_POINTS * 112 bytes (50M -> ~5.6 GB).
constexpr std::size_t MAX_CHUNK_POINTS = 50000000;

const std::string OUTPUT_FILE_NAME = "TIME_GPU_Sweep_AllMethods.dat";


// ============================================================
// Generic CUDA kernel
//   GreenFunction : class that evaluates the Green function
//   View          : table view passed to its constructor
// Each thread processes one (x, y) point.
// ============================================================
template <class GreenFunction, class View>
__global__
void TestGreenFunctionKernel(
    const View view,
    const double* __restrict__ xValues,
    const double* __restrict__ yValues,
    const int numPoints,
    cuDoubleComplex* __restrict__ green1st,
    cuDoubleComplex* __restrict__ green2nd)
{
    const int k =
        static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);

    if (k >= numPoints)
    {
        return;
    }

    const double x = xValues[k];
    const double y = yValues[k];

    cuDoubleComplex localGreen1st[NUM_FIRST_COMPONENTS];
    cuDoubleComplex localGreen2nd[NUM_SECOND_COMPONENTS];

#pragma unroll
    for (int c = 0; c < NUM_FIRST_COMPONENTS; ++c)
    {
        localGreen1st[c] = make_cuDoubleComplex(0.0, 0.0);
    }

#pragma unroll
    for (int c = 0; c < NUM_SECOND_COMPONENTS; ++c)
    {
        localGreen2nd[c] = make_cuDoubleComplex(0.0, 0.0);
    }

    GreenFunction greenFunction(view);

    greenFunction.CalculateInfinityGFHVNondimension(
        x, y, localGreen1st, localGreen2nd);

    const std::size_t firstOffset =
        static_cast<std::size_t>(k) * NUM_FIRST_COMPONENTS;
    const std::size_t secondOffset =
        static_cast<std::size_t>(k) * NUM_SECOND_COMPONENTS;

#pragma unroll
    for (int c = 0; c < NUM_FIRST_COMPONENTS; ++c)
    {
        green1st[firstOffset + c] = localGreen1st[c];
    }

#pragma unroll
    for (int c = 0; c < NUM_SECOND_COMPONENTS; ++c)
    {
        green2nd[secondOffset + c] = localGreen2nd[c];
    }
}


// ============================================================
// Reusable buffers (allocated once, before any timing)
// ============================================================
struct Workspace
{
    std::size_t chunkCapacity = 0;

    double* d_xValues = nullptr;
    double* d_yValues = nullptr;
    cuDoubleComplex* d_green1st = nullptr;
    cuDoubleComplex* d_green2nd = nullptr;

    std::vector<double> h_xValues;
    std::vector<double> h_yValues;
    std::vector<cuDoubleComplex> h_green1st;
    std::vector<cuDoubleComplex> h_green2nd;

    cudaEvent_t h2dStart = nullptr, h2dStop = nullptr;
    cudaEvent_t kernelStart = nullptr, kernelStop = nullptr;
    cudaEvent_t d2hStart = nullptr, d2hStop = nullptr;
};


// Result of one run
struct RunResult
{
    std::string method;
    int numX = 0;
    int threadsPerBlock = 0;
    std::size_t numPoints = 0;
    std::size_t numChunks = 0;
    double h2dMs = 0.0;
    double kernelMs = 0.0;
    double d2hMs = 0.0;
    double totalGpuMs = 0.0;
    double kernelUsPerPoint = 0.0;
    double wallClockMs = 0.0;   // host (CPU) wall-clock time
    std::size_t invalidCount = 0;
};


static float ElapsedMs(cudaEvent_t start, cudaEvent_t stop)
{
    float ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}


// Largest usable block size (multiple of 32, <= THREADS_PER_BLOCK)
template <class GreenFunction, class View>
static int ChooseThreadsPerBlock()
{
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(
        &attr, TestGreenFunctionKernel<GreenFunction, View>));

    int threads = std::min(THREADS_PER_BLOCK, attr.maxThreadsPerBlock);
    threads = (threads / 32) * 32;
    return std::max(threads, 32);
}


// ============================================================
// One complete run for one method and one numX
// ============================================================
template <class GreenFunction, class View>
RunResult RunOneTest(
    const std::string& methodName,
    const int numX,
    const int threadsPerBlock,
    const View& view,
    Workspace& ws)
{
    using Clock = std::chrono::steady_clock;

    const int numY = numX;
    const std::size_t numPoints =
        static_cast<std::size_t>(numX) * static_cast<std::size_t>(numY);

    const double xStep = (X_MAX - X_MIN) / static_cast<double>(numX - 1);
    const double yStep = (Y_MAX - Y_MIN) / static_cast<double>(numY - 1);

    const std::size_t numChunks =
        (numPoints + ws.chunkCapacity - 1) / ws.chunkCapacity;

    RunResult result;
    result.method = methodName;
    result.numX = numX;
    result.threadsPerBlock = threadsPerBlock;
    result.numPoints = numPoints;
    result.numChunks = numChunks;

    std::size_t processedPoints = 0;
    double wallMs = 0.0;

    for (std::size_t chunkIndex = 0; chunkIndex < numChunks; ++chunkIndex)
    {
        const std::size_t n =
            std::min(ws.chunkCapacity, numPoints - processedPoints);
        const int nInt = static_cast<int>(n);

        const std::size_t inputBytes = n * sizeof(double);
        const std::size_t green1stBytes =
            n * NUM_FIRST_COMPONENTS * sizeof(cuDoubleComplex);
        const std::size_t green2ndBytes =
            n * NUM_SECOND_COMPONENTS * sizeof(cuDoubleComplex);

        const int blocksPerGrid =
            (nInt + threadsPerBlock - 1) / threadsPerBlock;

        const auto wallStart = Clock::now();

        // ---- Build this chunk's grid on the host ----
        // global index g = i * numY + j (same layout as before)
        for (std::size_t local = 0; local < n; ++local)
        {
            const std::size_t g = processedPoints + local;
            const std::size_t i = g / static_cast<std::size_t>(numY);
            const std::size_t j = g - i * static_cast<std::size_t>(numY);

            ws.h_xValues[local] = X_MIN + static_cast<double>(i) * xStep;
            ws.h_yValues[local] = Y_MIN + static_cast<double>(j) * yStep;
        }

        // ---- Host -> Device ----
        CUDA_CHECK(cudaEventRecord(ws.h2dStart));
        CUDA_CHECK(cudaMemcpy(ws.d_xValues, ws.h_xValues.data(),
            inputBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.d_yValues, ws.h_yValues.data(),
            inputBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ws.h2dStop));
        CUDA_CHECK(cudaEventSynchronize(ws.h2dStop));
        result.h2dMs += ElapsedMs(ws.h2dStart, ws.h2dStop);

        // ---- Clear outputs (not timed by events) ----
        CUDA_CHECK(cudaMemset(ws.d_green1st, 0, green1stBytes));
        CUDA_CHECK(cudaMemset(ws.d_green2nd, 0, green2ndBytes));

        // ---- Kernel ----
        CUDA_CHECK(cudaEventRecord(ws.kernelStart));
        TestGreenFunctionKernel<GreenFunction, View>
            << <blocksPerGrid, threadsPerBlock >> > (
                view,
                ws.d_xValues,
                ws.d_yValues,
                nInt,
                ws.d_green1st,
                ws.d_green2nd);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ws.kernelStop));
        CUDA_CHECK(cudaEventSynchronize(ws.kernelStop));
        result.kernelMs += ElapsedMs(ws.kernelStart, ws.kernelStop);

        // ---- Device -> Host ----
        CUDA_CHECK(cudaEventRecord(ws.d2hStart));
        CUDA_CHECK(cudaMemcpy(ws.h_green1st.data(), ws.d_green1st,
            green1stBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ws.h_green2nd.data(), ws.d_green2nd,
            green2ndBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(ws.d2hStop));
        CUDA_CHECK(cudaEventSynchronize(ws.d2hStop));
        result.d2hMs += ElapsedMs(ws.d2hStart, ws.d2hStop);

        const auto wallStop = Clock::now();
        wallMs += std::chrono::duration<double, std::milli>(
            wallStop - wallStart).count();

        // ---- NaN / Inf check (not included in any timing) ----
        for (std::size_t m = 0; m < n * NUM_FIRST_COMPONENTS; ++m)
        {
            const cuDoubleComplex v = ws.h_green1st[m];
            if (!std::isfinite(v.x) || !std::isfinite(v.y))
            {
                ++result.invalidCount;
            }
        }
        for (std::size_t m = 0; m < n * NUM_SECOND_COMPONENTS; ++m)
        {
            const cuDoubleComplex v = ws.h_green2nd[m];
            if (!std::isfinite(v.x) || !std::isfinite(v.y))
            {
                ++result.invalidCount;
            }
        }

        processedPoints += n;
    }

    result.totalGpuMs = result.h2dMs + result.kernelMs + result.d2hMs;
    result.kernelUsPerPoint =
        result.kernelMs * 1000.0 / static_cast<double>(numPoints);
    result.wallClockMs = wallMs;

    return result;
}


// ============================================================
// Output helpers
// ============================================================
static void WriteHeader(std::ostream& out)
{
    out << std::left
        << std::setw(28) << "Method"
        << std::setw(8) << "numX"
        << std::setw(14) << "numPoints"
        << std::setw(8) << "trial"
        << std::setw(8) << "threads"
        << std::setw(8) << "chunks"
        << std::setw(18) << "H2D_ms"
        << std::setw(18) << "Kernel_ms"
        << std::setw(18) << "D2H_ms"
        << std::setw(18) << "TotalGPU_ms"
        << std::setw(18) << "Kernel_us/pt"
        << std::setw(18) << "WallClock_ms"
        << "Invalid"
        << '\n';
}

static void WriteRow(std::ostream& out, const RunResult& r,
    const std::string& trialLabel)
{
    out << std::left
        << std::setw(28) << r.method
        << std::setw(8) << r.numX
        << std::setw(14) << r.numPoints
        << std::setw(8) << trialLabel
        << std::setw(8) << r.threadsPerBlock
        << std::setw(8) << r.numChunks
        << std::scientific << std::setprecision(8)
        << std::setw(18) << r.h2dMs
        << std::setw(18) << r.kernelMs
        << std::setw(18) << r.d2hMs
        << std::setw(18) << r.totalGpuMs
        << std::setw(18) << r.kernelUsPerPoint
        << std::setw(18) << r.wallClockMs
        << r.invalidCount
        << '\n';
}

template <typename Getter>
static double Mean(const std::vector<RunResult>& v, Getter get)
{
    double s = 0.0;
    for (const auto& r : v) s += get(r);
    return s / static_cast<double>(v.size());
}

template <typename Getter>
static double StdDev(const std::vector<RunResult>& v, Getter get)
{
    if (v.size() < 2) return 0.0;
    const double m = Mean(v, get);
    double s = 0.0;
    for (const auto& r : v) s += (get(r) - m) * (get(r) - m);
    return std::sqrt(s / static_cast<double>(v.size() - 1));
}

template <typename Getter>
static double Min(const std::vector<RunResult>& v, Getter get)
{
    double m = get(v.front());
    for (const auto& r : v) m = std::min(m, get(r));
    return m;
}

// Build a summary row (mean / std / min) from the trials of one case
template <typename Reducer>
static RunResult Reduce(const std::vector<RunResult>& v, Reducer reduce)
{
    RunResult s = v.front();
    s.h2dMs = reduce(v, [](const RunResult& r) { return r.h2dMs; });
    s.kernelMs = reduce(v, [](const RunResult& r) { return r.kernelMs; });
    s.d2hMs = reduce(v, [](const RunResult& r) { return r.d2hMs; });
    s.totalGpuMs = reduce(v, [](const RunResult& r) { return r.totalGpuMs; });
    s.kernelUsPerPoint = reduce(v, [](const RunResult& r) { return r.kernelUsPerPoint; });
    s.wallClockMs = reduce(v, [](const RunResult& r) { return r.wallClockMs; });
    s.invalidCount = 0;
    for (const auto& r : v) s.invalidCount = std::max(s.invalidCount, r.invalidCount);
    return s;
}


// ============================================================
// Run every numX x every trial for one method
// ============================================================
template <class GreenFunction, class View>
void RunMethod(
    const std::string& methodName,
    const View& view,
    Workspace& ws,
    std::ofstream& outFile,
    std::vector<std::vector<RunResult>>& allResults)
{
    const int threads = ChooseThreadsPerBlock<GreenFunction, View>();

    std::cout << "\n=== " << methodName
        << "  (threads/block = " << threads << ") ===\n";

    // Warm-up (discarded): loads this kernel and removes one-time cost
    RunOneTest<GreenFunction, View>(methodName, 200, threads, view, ws);

    for (const int numX : NUM_X_LIST)
    {
        std::vector<RunResult> trials;

        for (int t = 1; t <= NUM_TRIALS; ++t)
        {
            const RunResult r = RunOneTest<GreenFunction, View>(
                methodName, numX, threads, view, ws);
            trials.push_back(r);

            // Write immediately so data survives if a later run fails
            WriteRow(outFile, r, std::to_string(t));
            outFile.flush();

            std::cout << std::fixed << std::setprecision(3)
                << "numX = " << std::setw(6) << numX
                << "  trial " << t << "/" << NUM_TRIALS
                << "  total GPU = " << std::setw(12) << r.totalGpuMs << " ms"
                << "  kernel = " << std::setw(12) << r.kernelMs << " ms"
                << "  wall = " << std::setw(12) << r.wallClockMs << " ms"
                << "  invalid = " << r.invalidCount << '\n';
        }

        allResults.push_back(trials);
    }
}


// ============================================================
// Main program
// ============================================================
int main()
{
    constexpr double bytesPerGiB = 1024.0 * 1024.0 * 1024.0;

    // --------------------------------------------------------
    // Build and upload all tables first (small), so the big
    // chunk buffers are sized from what is left afterwards.
    // --------------------------------------------------------
    GaussLaguerreHostTable   hostLaguerre(NUM_GAUSS_REGULAR);
    GaussLaguerreDeviceTable deviceLaguerre(hostLaguerre);
    const GaussView laguerreView = deviceLaguerre.View();

    GaussLegendreHostTable   hostLegendre(NUM_GAUSS_REGULAR);
    GaussLegendreDeviceTable deviceLegendre(hostLegendre);
    const GaussView legendreView = deviceLegendre.View();

    GaussLegendreHostTable   hostAdaptive(NUM_GAUSS_ADAPTIVE);
    GaussLegendreDeviceTable deviceAdaptive(hostAdaptive);
    const GaussView adaptiveView = deviceAdaptive.View();

    InfiniteDepthPolynominalHostTable   hostPolynomial;
    InfiniteDepthPolynominalDeviceTable devicePolynomial(hostPolynomial);
    const InfiniteDepthPolynominalView polynomialView =
        devicePolynomial.View();

    // --------------------------------------------------------
    // Chunk capacity: sized for the largest numX
    // --------------------------------------------------------
    int maxNumX = 0;
    for (int nx : NUM_X_LIST) maxNumX = std::max(maxNumX, nx);

    const std::size_t maxNumPoints =
        static_cast<std::size_t>(maxNumX) * static_cast<std::size_t>(maxNumX);

    const std::size_t bytesPerPoint =
        2 * sizeof(double) +
        NUM_FIRST_COMPONENTS * sizeof(cuDoubleComplex) +
        NUM_SECOND_COMPONENTS * sizeof(cuDoubleComplex);

    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));

    const std::size_t usableGpuBytes = static_cast<std::size_t>(
        static_cast<double>(freeBytes) * MEMORY_SAFETY_FRACTION);

    if (usableGpuBytes < bytesPerPoint)
    {
        std::cerr << "Error: insufficient GPU memory for one data point.\n";
        return EXIT_FAILURE;
    }

    Workspace ws;
    ws.chunkCapacity = usableGpuBytes / bytesPerPoint;
    ws.chunkCapacity = std::min(ws.chunkCapacity, maxNumPoints);
    ws.chunkCapacity = std::min(ws.chunkCapacity, MAX_CHUNK_POINTS);
    ws.chunkCapacity = std::min(ws.chunkCapacity,
        static_cast<std::size_t>(INT_MAX));

    std::cout << std::fixed << std::setprecision(3)
        << "GPU total memory   : " << totalBytes / bytesPerGiB << " GiB\n"
        << "GPU free memory    : " << freeBytes / bytesPerGiB << " GiB\n"
        << "Points per chunk   : " << ws.chunkCapacity << '\n'
        << "Chunk buffer size  : "
        << ws.chunkCapacity * bytesPerPoint / bytesPerGiB
        << " GiB (on GPU and on host)\n"
        << "Trials per numX    : " << NUM_TRIALS << '\n';

    // --------------------------------------------------------
    // Allocate buffers once (not part of timing)
    // --------------------------------------------------------
    const std::size_t cap = ws.chunkCapacity;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ws.d_xValues),
        cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ws.d_yValues),
        cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ws.d_green1st),
        cap * NUM_FIRST_COMPONENTS * sizeof(cuDoubleComplex)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ws.d_green2nd),
        cap * NUM_SECOND_COMPONENTS * sizeof(cuDoubleComplex)));

    ws.h_xValues.resize(cap);
    ws.h_yValues.resize(cap);
    ws.h_green1st.resize(cap * NUM_FIRST_COMPONENTS);
    ws.h_green2nd.resize(cap * NUM_SECOND_COMPONENTS);

    CUDA_CHECK(cudaEventCreate(&ws.h2dStart));
    CUDA_CHECK(cudaEventCreate(&ws.h2dStop));
    CUDA_CHECK(cudaEventCreate(&ws.kernelStart));
    CUDA_CHECK(cudaEventCreate(&ws.kernelStop));
    CUDA_CHECK(cudaEventCreate(&ws.d2hStart));
    CUDA_CHECK(cudaEventCreate(&ws.d2hStop));

    // --------------------------------------------------------
    // Output file: all trials first, then the summary
    // --------------------------------------------------------
    std::ofstream outFile(OUTPUT_FILE_NAME);
    if (!outFile)
    {
        std::cerr << "Error: cannot open " << OUTPUT_FILE_NAME << '\n';
        return EXIT_FAILURE;
    }

    outFile << "# GPU timing sweep, all methods\n"
        << "# Trials per numX : " << NUM_TRIALS << '\n'
        << "# Regular Gauss   : " << NUM_GAUSS_REGULAR << " nodes"
        << " (Laguerre and Legendre)\n"
        << "# Adaptive Gauss  : " << NUM_GAUSS_ADAPTIVE
        << " fixed Gauss-Legendre nodes\n"
        << "# Points per chunk: " << ws.chunkCapacity << '\n'
        << "# x range         : " << X_MIN << " .. " << X_MAX << '\n'
        << "# y range         : " << Y_MIN << " .. " << Y_MAX << '\n'
        << "# Times in ms (CUDA events). Kernel_us/pt in microseconds.\n"
        << "# WallClock_ms = host wall-clock time of grid generation\n"
        << "#                + copies + kernel (excludes NaN check).\n"
        << "#\n"
        << "# ===== All trials =====\n";
    WriteHeader(outFile);
    outFile.flush();

    std::vector<std::vector<RunResult>> allResults;

    // --------------------------------------------------------
    // Methods
    // --------------------------------------------------------
    if (RUN_REGULAR_LAGUERRE)
    {
        RunMethod<InfinityDepthRegular, GaussView>(
            "Regular_GaussLaguerre_" + std::to_string(NUM_GAUSS_REGULAR),
            laguerreView, ws, outFile, allResults);
    }

    if (RUN_REGULAR_LEGENDRE)
    {
        RunMethod<InfinityDepthRegular, GaussView>(
            "Regular_GaussLegendre_" + std::to_string(NUM_GAUSS_REGULAR),
            legendreView, ws, outFile, allResults);
    }

    if (RUN_GLOBAL)
    {
        RunMethod<InfiniteGreenFunctionGlobal, InfiniteDepthPolynominalView>(
            "Global_Polynomial",
            polynomialView, ws, outFile, allResults);
    }

    if (RUN_ADAPTIVE)
    {
        RunMethod<InfinityDepthRegularGaussLegendreAdaptive, GaussView>(
            "Adaptive_GaussLegendre_" + std::to_string(NUM_GAUSS_ADAPTIVE),
            adaptiveView, ws, outFile, allResults);
    }

    // --------------------------------------------------------
    // Summary: mean, standard deviation, minimum
    // --------------------------------------------------------
    auto meanReducer = [](const std::vector<RunResult>& v, auto get)
        { return Mean(v, get); };
    auto stdReducer = [](const std::vector<RunResult>& v, auto get)
        { return StdDev(v, get); };
    auto minReducer = [](const std::vector<RunResult>& v, auto get)
        { return Min(v, get); };

    outFile << "\n# ===== Summary over " << NUM_TRIALS << " trials =====\n";
    WriteHeader(outFile);

    for (const auto& trials : allResults)
    {
        WriteRow(outFile, Reduce(trials, meanReducer), "mean");
        WriteRow(outFile, Reduce(trials, stdReducer), "std");
        WriteRow(outFile, Reduce(trials, minReducer), "min");
    }
    outFile.close();

    std::cout << "\nResults written to " << OUTPUT_FILE_NAME << '\n';

    // --------------------------------------------------------
    // Cleanup
    // --------------------------------------------------------
    CUDA_CHECK(cudaEventDestroy(ws.h2dStart));
    CUDA_CHECK(cudaEventDestroy(ws.h2dStop));
    CUDA_CHECK(cudaEventDestroy(ws.kernelStart));
    CUDA_CHECK(cudaEventDestroy(ws.kernelStop));
    CUDA_CHECK(cudaEventDestroy(ws.d2hStart));
    CUDA_CHECK(cudaEventDestroy(ws.d2hStop));

    CUDA_CHECK(cudaFree(ws.d_xValues));
    CUDA_CHECK(cudaFree(ws.d_yValues));
    CUDA_CHECK(cudaFree(ws.d_green1st));
    CUDA_CHECK(cudaFree(ws.d_green2nd));

    // The table objects free their device arrays automatically.
    return EXIT_SUCCESS;
}
