
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "D:\BEM_2025\JANZEN_SUMMER_GPUModify/Source/InfinityDepthGaussLaguerre.cuh" 
#include "D:\BEM_2025\JANZEN_SUMMER_GPUModify/Source/InfinityDepthGaussLegendre.cuh"
#include "D:\BEM_2025\JANZEN_SUMMER_GPUModify/Source/InfinityDepthRegularGaussLegendreAdaptive.cuh"
#include "D:\BEM_2025\JANZEN_SUMMER_GPUModify/Source/InfinityGlobal.cuh"
#include "D:\BEM_2025\JANZEN_SUMMER_GPUModify/Source/InfinityDepthPolynominal.cuh"
 

#include <cuComplex.h>
#include "device_launch_parameters.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#define TEST_OPTION 1
 
 
  
 

 
 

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
// CUDA kernel
// Each thread processes one (x, y) point.
// ============================================================
__global__
void TestGreenFunctionKernel(
    const GaussView gaussView,
//onst InfiniteDepthPolynominalView polynomialView,
    const double* __restrict__ xValues,
    const double* __restrict__ yValues,
    const int numPoints,
    cuDoubleComplex* __restrict__ green1st,
    cuDoubleComplex* __restrict__ green2nd)
{
    const int k =
        static_cast<int>(
            blockIdx.x * blockDim.x + threadIdx.x);

    if (k >= numPoints)
    {
        return;
    }

    const double x = xValues[k];
    const double y = yValues[k];

    cuDoubleComplex localGreen1st[NUM_FIRST_COMPONENTS];
    cuDoubleComplex localGreen2nd[NUM_SECOND_COMPONENTS];

#pragma unroll
    for (int component = 0;
        component < NUM_FIRST_COMPONENTS;
        ++component)
    {
        localGreen1st[component] =
            make_cuDoubleComplex(0.0, 0.0);
    }

#pragma unroll
    for (int component = 0;
        component < NUM_SECOND_COMPONENTS;
        ++component)
    {
        localGreen2nd[component] =
            make_cuDoubleComplex(0.0, 0.0);
    }

    // Lightweight object. It only stores GaussView.
  InfinityDepthRegular regularGFGauss(
      gaussView);
   // InfiniteGreenFunctionGlobal greenFunction(
     //   polynomialView);

  regularGFGauss.CalculateInfinityGFHVNondimension(
        x,
        y,
        localGreen1st,
        localGreen2nd);

    const int firstOffset =
        k * NUM_FIRST_COMPONENTS;

    const int secondOffset =
        k * NUM_SECOND_COMPONENTS;

#pragma unroll
    for (int component = 0;
        component < NUM_FIRST_COMPONENTS;
        ++component)
    {
        green1st[firstOffset + component] =
            localGreen1st[component];
    }

#pragma unroll
    for (int component = 0;
        component < NUM_SECOND_COMPONENTS;
        ++component)
    {
        green2nd[secondOffset + component] =
            localGreen2nd[component];
    }
}


// ============================================================
// Main program
// ============================================================
int main()
{
    // --------------------------------------------------------
    // Grid settings
    // --------------------------------------------------------
    constexpr int numX = 20000;
    constexpr int numY = numX;

    constexpr std::size_t numPoints =
        static_cast<std::size_t>(numX) *
        static_cast<std::size_t>(numY);

    constexpr int threadsPerBlock = 512;
    constexpr int numberGaussPoints = 4;

    const double xMin = 0.001;
    const double xMax = 20.0;

    const double yMin = 0.001;
    const double yMax = 15.0;

    const double xStep =
        (xMax - xMin) /
        static_cast<double>(numX - 1);

    const double yStep =
        (yMax - yMin) /
        static_cast<double>(numY - 1);

    constexpr double bytesPerGiB =
        1024.0 * 1024.0 * 1024.0;


    // --------------------------------------------------------
    // Build and upload the Gauss-Laguerre table once
    // --------------------------------------------------------

  //  if (TEST_OPTION == 1)
  //  {
  //      GaussLaguerreHostTable hostGaussTable(
  //          numberGaussPoints);
  //
  //      GaussLaguerreDeviceTable deviceGaussTable(
  //          hostGaussTable);
  //
  //      const GaussView deviceGaussView =
  //          deviceGaussTable.View();
  //      // --------------------------------------------------------
  //  // Print basic settings
  //  // --------------------------------------------------------
  //      std::cout
  //          << std::scientific
  //          << std::setprecision(15);
  //
  //      std::cout
  //          << "Grid size              : "
  //          << numX << " x " << numY << '\n';
  //
  //      std::cout
  //          << "Total points           : "
  //          << numPoints << '\n';
  //
  //      std::cout
  //          << "Gauss-Laguerre points  : "
  //          << hostGaussTable.Count() << '\n';
  //
  //      std::cout
  //          << "Threads per block      : "
  //          << threadsPerBlock << '\n';
  //
  //      std::cout
  //          << "x step                 : "
  //          << xStep << '\n';
  //
  //      std::cout
  //          << "y step                 : "
  //          << yStep << '\n';
  //
  //
  //      // --------------------------------------------------------
  //      // Optional Gauss table check
  //      // --------------------------------------------------------
  //      double gaussWeightSum = 0.0;
  //
  //      for (int i = 0;
  //          i < hostGaussTable.Count();
  //          ++i)
  //      {
  //          gaussWeightSum +=
  //              hostGaussTable.Weights()[i];
  //      }
  //
  //      std::cout
  //          << "Gauss weight sum       : "
  //          << gaussWeightSum << '\n';
  //  }
  //  else if (TEST_OPTION == 2)
  //  {

   // InfiniteDepthPolynominalHostTable


 //  InfiniteDepthPolynominalHostTable hostPolynomialTable;
 //
 //  InfiniteDepthPolynominalDeviceTable devicePolynomialTable(
 //      hostPolynomialTable);
 //
 //  const InfiniteDepthPolynominalView devicePolynomialView =
 //      devicePolynomialTable.View();


        GaussLegendreHostTable hostGaussTable(
            numberGaussPoints);
     
        GaussLegendreDeviceTable deviceGaussTable(
            hostGaussTable);
     
        const GaussView deviceGaussView =   deviceGaussTable.View();
        // --------------------------------------------------------
    // Print basic settings
    // --------------------------------------------------------
        std::cout
            << std::scientific
            << std::setprecision(15);

        std::cout
            << "Grid size              : "
            << numX << " x " << numY << '\n';

        std::cout
            << "Total points           : "
            << numPoints << '\n';

      //  std::cout
      //      << "Gauss-Laguerre points  : "
      //      << hostGaussTable.Count() << '\n';
      //
        std::cout
            << "Threads per block      : "
            << threadsPerBlock << '\n';

        std::cout
            << "x step                 : "
            << xStep << '\n';

        std::cout
            << "y step                 : "
            << yStep << '\n';


        // --------------------------------------------------------
        // Optional Gauss table check
        // --------------------------------------------------------
        double gaussWeightSum = 0.0;

     // for (int i = 0;
     //     i < hostGaussTable.Count();
     //     ++i)
     // {
     //     gaussWeightSum +=
     //         hostGaussTable.Weights()[i];
     // }

        std::cout
            << "Gauss weight sum       : "
            << gaussWeightSum << '\n';
   
 

    // --------------------------------------------------------
    // Host arrays
    // --------------------------------------------------------
    std::vector<double> h_xValues(numPoints);
    std::vector<double> h_yValues(numPoints);

    std::vector<cuDoubleComplex> h_green1st(
        numPoints * NUM_FIRST_COMPONENTS);

    std::vector<cuDoubleComplex> h_green2nd(
        numPoints * NUM_SECOND_COMPONENTS);


    // --------------------------------------------------------
    // Generate flattened grid
    //
    // Global index:
    // k = i * numY + j
    // --------------------------------------------------------
    for (int i = 0; i < numX; ++i)
    {
        const double x =
            xMin +
            static_cast<double>(i) * xStep;

        for (int j = 0; j < numY; ++j)
        {
            const double y =
                yMin +
                static_cast<double>(j) * yStep;

            const std::size_t k =
                static_cast<std::size_t>(i) *
                static_cast<std::size_t>(numY) +
                static_cast<std::size_t>(j);

            h_xValues[k] = x;
            h_yValues[k] = y;
        }
    }


    // --------------------------------------------------------
    // Full-problem memory requirement
    // --------------------------------------------------------
    const std::size_t bytesPerPoint =
        2 * sizeof(double) +
        NUM_FIRST_COMPONENTS *
        sizeof(cuDoubleComplex) +
        NUM_SECOND_COMPONENTS *
        sizeof(cuDoubleComplex);

    const std::size_t totalRequiredBytes =
        numPoints * bytesPerPoint;

    std::cout
        << "\nFull GPU array memory required: "
        << totalRequiredBytes / bytesPerGiB
        << " GiB\n";


    // --------------------------------------------------------
    // Query current GPU memory
    // --------------------------------------------------------
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;

    CUDA_CHECK(cudaMemGetInfo(
        &freeBytes,
        &totalBytes));

    std::cout
        << "\nGPU memory information\n";

    std::cout
        << "Total memory : "
        << totalBytes / bytesPerGiB
        << " GiB\n";

    std::cout
        << "Free memory  : "
        << freeBytes / bytesPerGiB
        << " GiB\n";

    std::cout
        << "Used memory  : "
        << (totalBytes - freeBytes) /
        bytesPerGiB
        << " GiB\n";


    // --------------------------------------------------------
    // Determine chunk capacity
    //
    // Keep 20% of currently free GPU memory unused.
    // --------------------------------------------------------
    constexpr double memorySafetyFraction = 0.85;

    const std::size_t usableGpuBytes =
        static_cast<std::size_t>(
            static_cast<double>(freeBytes) *
            memorySafetyFraction);

    if (usableGpuBytes < bytesPerPoint)
    {
        std::cerr
            << "Error: insufficient GPU memory "
            << "for one data point.\n";

        return EXIT_FAILURE;
    }

    std::size_t chunkCapacity =
        usableGpuBytes / bytesPerPoint;

    chunkCapacity =
        std::min(
            chunkCapacity,
            numPoints);

    const std::size_t maximumKernelChunk =
        static_cast<std::size_t>(INT_MAX);

    chunkCapacity =
        std::min(
            chunkCapacity,
            maximumKernelChunk);

    const std::size_t numberOfChunks =
        (numPoints + chunkCapacity - 1) /
        chunkCapacity;

    std::cout
        << "\nChunk information\n";

    std::cout
        << "Usable GPU memory : "
        << usableGpuBytes / bytesPerGiB
        << " GiB\n";

    std::cout
        << "Points per chunk  : "
        << chunkCapacity << '\n';

    std::cout
        << "Number of chunks  : "
        << numberOfChunks << '\n';


    // --------------------------------------------------------
    // Allocate reusable device buffers
    // --------------------------------------------------------
    const std::size_t chunkInputBytes =
        chunkCapacity * sizeof(double);

    const std::size_t chunkGreen1stBytes =
        chunkCapacity *
        NUM_FIRST_COMPONENTS *
        sizeof(cuDoubleComplex);

    const std::size_t chunkGreen2ndBytes =
        chunkCapacity *
        NUM_SECOND_COMPONENTS *
        sizeof(cuDoubleComplex);

    double* d_xValues = nullptr;
    double* d_yValues = nullptr;

    cuDoubleComplex* d_green1st = nullptr;
    cuDoubleComplex* d_green2nd = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_xValues),
        chunkInputBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_yValues),
        chunkInputBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_green1st),
        chunkGreen1stBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_green2nd),
        chunkGreen2ndBytes));


    // --------------------------------------------------------
    // Create CUDA events
    // --------------------------------------------------------
    cudaEvent_t h2dStart = nullptr;
    cudaEvent_t h2dStop = nullptr;

    cudaEvent_t kernelStart = nullptr;
    cudaEvent_t kernelStop = nullptr;

    cudaEvent_t d2hStart = nullptr;
    cudaEvent_t d2hStop = nullptr;

    CUDA_CHECK(cudaEventCreate(&h2dStart));
    CUDA_CHECK(cudaEventCreate(&h2dStop));

    CUDA_CHECK(cudaEventCreate(&kernelStart));
    CUDA_CHECK(cudaEventCreate(&kernelStop));

    CUDA_CHECK(cudaEventCreate(&d2hStart));
    CUDA_CHECK(cudaEventCreate(&d2hStop));


    // --------------------------------------------------------
    // Process all chunks
    // --------------------------------------------------------
    float totalH2DTime = 0.0F;
    float totalKernelTime = 0.0F;
    float totalD2HTime = 0.0F;

    std::size_t processedPoints = 0;

    for (std::size_t chunkIndex = 0;
        chunkIndex < numberOfChunks;
        ++chunkIndex)
    {
        const std::size_t remainingPoints =
            numPoints - processedPoints;

        const std::size_t currentChunkPoints =
            std::min(
                chunkCapacity,
                remainingPoints);

        const int currentChunkPointsInt =
            static_cast<int>(
                currentChunkPoints);

        const std::size_t currentInputBytes =
            currentChunkPoints *
            sizeof(double);

        const std::size_t currentGreen1stBytes =
            currentChunkPoints *
            NUM_FIRST_COMPONENTS *
            sizeof(cuDoubleComplex);

        const std::size_t currentGreen2ndBytes =
            currentChunkPoints *
            NUM_SECOND_COMPONENTS *
            sizeof(cuDoubleComplex);

        const int blocksPerGrid =
            (currentChunkPointsInt +
                threadsPerBlock - 1) /
            threadsPerBlock;

        std::cout
            << "\nProcessing chunk "
            << chunkIndex + 1
            << " / "
            << numberOfChunks
            << '\n';

        std::cout
            << "Starting global index : "
            << processedPoints
            << '\n';

        std::cout
            << "Points in chunk       : "
            << currentChunkPoints
            << '\n';

        std::cout
            << "Blocks per grid       : "
            << blocksPerGrid
            << '\n';


        // ----------------------------------------------------
        // Host-to-device copy
        // ----------------------------------------------------
        CUDA_CHECK(cudaEventRecord(h2dStart));

        CUDA_CHECK(cudaMemcpy(
            d_xValues,
            h_xValues.data() + processedPoints,
            currentInputBytes,
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_yValues,
            h_yValues.data() + processedPoints,
            currentInputBytes,
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(h2dStop));
        CUDA_CHECK(cudaEventSynchronize(h2dStop));

        float currentH2DTime = 0.0F;

        CUDA_CHECK(cudaEventElapsedTime(
            &currentH2DTime,
            h2dStart,
            h2dStop));

        totalH2DTime +=
            currentH2DTime;


        // ----------------------------------------------------
        // Initialize device output arrays
        // ----------------------------------------------------
        CUDA_CHECK(cudaMemset(
            d_green1st,
            0,
            currentGreen1stBytes));

        CUDA_CHECK(cudaMemset(
            d_green2nd,
            0,
            currentGreen2ndBytes));


        // ----------------------------------------------------
        // Kernel execution
        // ----------------------------------------------------
        CUDA_CHECK(cudaEventRecord(kernelStart));

        TestGreenFunctionKernel
            << <blocksPerGrid, threadsPerBlock >> > (
        
             //   devicePolynomialView,
                deviceGaussView,
                d_xValues,
                d_yValues,
                currentChunkPointsInt,
                d_green1st,
                d_green2nd);

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(kernelStop));
        CUDA_CHECK(cudaEventSynchronize(kernelStop));

        float currentKernelTime = 0.0F;

        CUDA_CHECK(cudaEventElapsedTime(
            &currentKernelTime,
            kernelStart,
            kernelStop));

        totalKernelTime +=
            currentKernelTime;


        // ----------------------------------------------------
        // Device-to-host copy
        // ----------------------------------------------------
        CUDA_CHECK(cudaEventRecord(d2hStart));

        CUDA_CHECK(cudaMemcpy(
            h_green1st.data() +
            processedPoints *
            NUM_FIRST_COMPONENTS,
            d_green1st,
            currentGreen1stBytes,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            h_green2nd.data() +
            processedPoints *
            NUM_SECOND_COMPONENTS,
            d_green2nd,
            currentGreen2ndBytes,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaEventRecord(d2hStop));
        CUDA_CHECK(cudaEventSynchronize(d2hStop));

        float currentD2HTime = 0.0F;

        CUDA_CHECK(cudaEventElapsedTime(
            &currentD2HTime,
            d2hStart,
            d2hStop));

        totalD2HTime +=
            currentD2HTime;

        processedPoints +=
            currentChunkPoints;

        std::cout
            << "Completed points       : "
            << processedPoints
            << " / "
            << numPoints
            << '\n';
    }


    // --------------------------------------------------------
    // Timing summary
    // --------------------------------------------------------
    const float totalGpuTime =
        totalH2DTime +
        totalKernelTime +
        totalD2HTime;

    const double kernelMicrosecondsPerPoint =
        static_cast<double>(totalKernelTime) *
        1000.0 /
        static_cast<double>(numPoints);

    std::cout
        << std::fixed
        << std::setprecision(6);

    std::cout
        << "\n========================================\n";

    std::cout
        << "Host -> Device copy time : "
        << totalH2DTime
        << " ms\n";

    std::cout
        << "Kernel execution time    : "
        << totalKernelTime
        << " ms\n";

    std::cout
        << "Device -> Host copy time : "
        << totalD2HTime
        << " ms\n";

    std::cout
        << "Total GPU processing time: "
        << totalGpuTime
        << " ms\n";

    std::cout
        << "Kernel time per point    : "
        << kernelMicrosecondsPerPoint
        << " microseconds\n";

    std::cout
        << "========================================\n";


    // --------------------------------------------------------
    // Write timing information
    // --------------------------------------------------------
    const std::string timeFileName =
        "TIME_GPULaptopMG_"
        + std::to_string(numX)
        + ".dat";

    std::ofstream timeFile(
        timeFileName);

    if (!timeFile)
    {
        std::cerr
            << "Warning: cannot open "
            << timeFileName
            << '\n';
    }
    else
    {
        timeFile
            << std::scientific
            << std::setprecision(15);

        timeFile
            << "Number of points:                    "
            << numPoints
            << '\n';

        timeFile
            << "Threads per block:                   "
            << threadsPerBlock
            << '\n';

        timeFile
            << "Number of chunks:                    "
            << numberOfChunks
            << '\n';

        timeFile
            << "Host->Device copy time:              "
            << totalH2DTime
            << " ms\n";

        timeFile
            << "Kernel execution time:               "
            << totalKernelTime
            << " ms\n";

        timeFile
            << "Device->Host copy time:              "
            << totalD2HTime
            << " ms\n";

        timeFile
            << "Total GPU processing time:           "
            << totalGpuTime
            << " ms\n";

        timeFile
            << "Kernel time per point:               "
            << kernelMicrosecondsPerPoint
            << " microseconds\n";
    }


    // --------------------------------------------------------
    // Check output for NaN and infinity
    // --------------------------------------------------------
    std::size_t invalidOutputCount = 0;

    for (const cuDoubleComplex& value :
        h_green1st)
    {
        if (!std::isfinite(value.x) ||
            !std::isfinite(value.y))
        {
            ++invalidOutputCount;
        }
    }

    for (const cuDoubleComplex& value :
        h_green2nd)
    {
        if (!std::isfinite(value.x) ||
            !std::isfinite(value.y))
        {
            ++invalidOutputCount;
        }
    }

    std::cout
        << "Invalid output values    : "
        << invalidOutputCount
        << '\n';


    // --------------------------------------------------------
    // Print one sample point
    // --------------------------------------------------------
    constexpr std::size_t samplePoint = 0;

    std::cout
        << std::scientific
        << std::setprecision(15);

    std::cout
        << "\nSample point\n"
        << "x = " << h_xValues[samplePoint] << '\n'
        << "y = " << h_yValues[samplePoint] << '\n';

    for (int component = 0;
        component < NUM_FIRST_COMPONENTS;
        ++component)
    {
        const cuDoubleComplex value =
            h_green1st[
                samplePoint *
                    NUM_FIRST_COMPONENTS +
                    component];

        std::cout
            << "green1st[" << component << "] = "
            << value.x
            << " + "
            << value.y
            << " i\n";
    }

    for (int component = 0;
        component < NUM_SECOND_COMPONENTS;
        ++component)
    {
        const cuDoubleComplex value =
            h_green2nd[
                samplePoint *
                    NUM_SECOND_COMPONENTS +
                    component];

        std::cout
            << "green2nd[" << component << "] = "
            << value.x
            << " + "
            << value.y
            << " i\n";
    }


    // --------------------------------------------------------
    // Optional output file
    // --------------------------------------------------------
    /*
    std::ofstream outputFile(
        "green1st_component0.dat");

    if (outputFile)
    {
        outputFile
            << std::scientific
            << std::setprecision(15);

        outputFile << 0.0;

        for (int j = 0; j < numY; ++j)
        {
            outputFile
                << ' '
                << h_yValues[
                    static_cast<std::size_t>(j)];
        }

        outputFile << '\n';

        for (int i = 0; i < numX; ++i)
        {
            const std::size_t firstIndexInRow =
                static_cast<std::size_t>(i) *
                static_cast<std::size_t>(numY);

            outputFile
                << h_xValues[firstIndexInRow];

            for (int j = 0; j < numY; ++j)
            {
                const std::size_t k =
                    firstIndexInRow +
                    static_cast<std::size_t>(j);

                const std::size_t outputIndex =
                    k * NUM_FIRST_COMPONENTS;

                outputFile
                    << ' '
                    << cuCreal(
                        h_green1st[outputIndex]);
            }

            outputFile << '\n';
        }
    }
    */

 
    // --------------------------------------------------------
    // Cleanup
    // --------------------------------------------------------
    CUDA_CHECK(cudaEventDestroy(h2dStart));
    CUDA_CHECK(cudaEventDestroy(h2dStop));

    CUDA_CHECK(cudaEventDestroy(kernelStart));
    CUDA_CHECK(cudaEventDestroy(kernelStop));

    CUDA_CHECK(cudaEventDestroy(d2hStart));
    CUDA_CHECK(cudaEventDestroy(d2hStop));

    CUDA_CHECK(cudaFree(d_xValues));
    CUDA_CHECK(cudaFree(d_yValues));

    CUDA_CHECK(cudaFree(d_green1st));
    CUDA_CHECK(cudaFree(d_green2nd));

    // deviceGaussTable automatically frees its device arrays.

    return EXIT_SUCCESS;
}

 


 /*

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
// CUDA kernel
// Each thread processes one (x, y) point.
// ============================================================
__global__
void TestGreenFunctionKernel(
    const double* xValues,
    const double* yValues,
    int numPoints,
    cuDoubleComplex* green1st,
    cuDoubleComplex* green2nd)
{
    const int k =
        static_cast<int>(
            blockIdx.x * blockDim.x + threadIdx.x);

    if (k >= numPoints)
    {
        return;
    }

    const double x = xValues[k];
    const double y = yValues[k];
    const double d = sqrt(x * x + y * y);


    cuDoubleComplex localGreen1st[NUM_FIRST_COMPONENTS];
    cuDoubleComplex localGreen2nd[NUM_SECOND_COMPONENTS];

    for (int component = 0;
        component < NUM_FIRST_COMPONENTS;
        ++component)
    {
        localGreen1st[component] =
            make_cuDoubleComplex(0.0, 0.0);
    }

    for (int component = 0;
        component < NUM_SECOND_COMPONENTS;
        ++component)
    {
        localGreen2nd[component] =
            make_cuDoubleComplex(0.0, 0.0);
    }

    InfinityDepthRegular regularGFGauss;

    regularGFGauss.CalculateInfinityGFHVNondimension(
        x,
        y,
        localGreen1st,
        localGreen2nd);

    for (int component = 0;
        component < NUM_FIRST_COMPONENTS;
        ++component)
    {
        green1st[
            k * NUM_FIRST_COMPONENTS + component] =
            localGreen1st[component];
    }

    for (int component = 0;
        component < NUM_SECOND_COMPONENTS;
        ++component)
    {
        green2nd[
            k * NUM_SECOND_COMPONENTS + component] =
            localGreen2nd[component];
    }
}


// ============================================================
// Main program
// ============================================================
int main()
{
    // --------------------------------------------------------
    // Grid settings
    // --------------------------------------------------------
    constexpr int numX = 200;
    constexpr int numY = numX;
    constexpr std::size_t numPoints =
        static_cast<std::size_t>(numX) *
        static_cast<std::size_t>(numY);

    constexpr int threadsPerBlock =512;

    const double xMin = 0.001;
    const double xMax = 20.0;

    const double yMin = 0.001;
    const double yMax = 15.0;

    const double xStep =
        (xMax - xMin) /
        static_cast<double>(numX - 1);

    const double yStep =
        (yMax - yMin) /
        static_cast<double>(numY - 1);

   // constexpr double bytesPerMiB =
    //    1024.0 * 1024.0;

    constexpr double bytesPerGiB =
        1024.0 * 1024.0 * 1024.0;

    std::cout << std::scientific
        << std::setprecision(15);

    std::cout << "Grid size    : "
        << numX << " x " << numY << '\n';

    std::cout << "Total points : "
        << numPoints << '\n';

    std::cout << "x step       : "
        << xStep << '\n';

    std::cout << "y step       : "
        << yStep << '\n';


    // --------------------------------------------------------
    // Host arrays
    // --------------------------------------------------------
    std::vector<double> h_xValues(numPoints);
    std::vector<double> h_yValues(numPoints);

    std::vector<cuDoubleComplex> h_green1st(
        numPoints * NUM_FIRST_COMPONENTS);     //-------------------------NUM_FIRST_COMPONENTS MEANS HOW MANY COMPONENTS---------------------//

    std::vector<cuDoubleComplex> h_green2nd(
        numPoints * NUM_SECOND_COMPONENTS);      //-------------------------NUM_SECOND_COMPONENTS MEANS HOW MANY COMPONENTS---------------------//


    // --------------------------------------------------------
    // Generate flattened grid
    //
    // Global index:
    // k = i * numY + j
    // --------------------------------------------------------
    for (int i = 0; i < numX; ++i)
    {
        const double x =
            xMin + static_cast<double>(i) * xStep;

        for (int j = 0; j < numY; ++j)
        {
            const double y =
                yMin + static_cast<double>(j) * yStep;

            const std::size_t k =
                static_cast<std::size_t>(i) *
                static_cast<std::size_t>(numY) +
                static_cast<std::size_t>(j);

            h_xValues[k] = x;
            h_yValues[k] = y;
        }
    }


    // --------------------------------------------------------
    // Full-problem memory requirement
    // --------------------------------------------------------
    const std::size_t bytesPerPoint =      // TOTAL REQUIRED MEMORY FOR ONE POINT DATA-----------------//
        2 * sizeof(double) +                 // X, Y ALL DOUBLE 
        NUM_FIRST_COMPONENTS *
        sizeof(cuDoubleComplex) +
        NUM_SECOND_COMPONENTS *
        sizeof(cuDoubleComplex);

    const std::size_t totalRequiredBytes =      // ALL THE REQUIRED MEMORY FOR ALL THE DATA---------------------//
        numPoints * bytesPerPoint;

    std::cout << "\nFull GPU array memory required: "
        << totalRequiredBytes / bytesPerGiB
        << " GiB\n";


    // --------------------------------------------------------
    // Query current GPU memory
    // --------------------------------------------------------
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;

    CUDA_CHECK(cudaMemGetInfo(
        &freeBytes,
        &totalBytes));

    std::cout << "\nGPU memory information\n";

    std::cout << "Total memory : "
        << totalBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "Free memory  : "
        << freeBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "Used memory  : "
        << (totalBytes - freeBytes) /
        bytesPerGiB
        << " GiB\n";


    // --------------------------------------------------------
    // Determine chunk capacity
    //
    // Keep 20% of currently free GPU memory unused.
    // --------------------------------------------------------
    constexpr double memorySafetyFraction = 0.80;

    const std::size_t usableGpuBytes =
        static_cast<std::size_t>(
            static_cast<double>(freeBytes) *
            memorySafetyFraction);

    if (usableGpuBytes < bytesPerPoint)
    {
        std::cerr
            << "Error: insufficient GPU memory "
            << "for one data point.\n";

        return EXIT_FAILURE;
    }

    std::size_t chunkCapacity =
        usableGpuBytes / bytesPerPoint;

    chunkCapacity =
        std::min(chunkCapacity, numPoints);

    // Kernel argument numPoints is int.
    // Therefore, no individual chunk may exceed INT_MAX.
    const std::size_t maximumKernelChunk =
        static_cast<std::size_t>(INT_MAX);

    chunkCapacity =
        std::min(chunkCapacity, maximumKernelChunk);

    const std::size_t numberOfChunks =
        (numPoints + chunkCapacity - 1) /
        chunkCapacity;

    std::cout << "\nChunk information\n";

    std::cout << "Usable GPU memory : "
        << usableGpuBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "Points per chunk  : "
        << chunkCapacity << '\n';

    std::cout << "Number of chunks  : "
        << numberOfChunks << '\n';


    // --------------------------------------------------------
    // Allocate reusable device buffers
    // --------------------------------------------------------
    const std::size_t chunkInputBytes =
        chunkCapacity * sizeof(double);

    const std::size_t chunkGreen1stBytes =
        chunkCapacity *
        NUM_FIRST_COMPONENTS *
        sizeof(cuDoubleComplex);

    const std::size_t chunkGreen2ndBytes =
        chunkCapacity *
        NUM_SECOND_COMPONENTS *
        sizeof(cuDoubleComplex);

    double* d_xValues = nullptr;
    double* d_yValues = nullptr;

    cuDoubleComplex* d_green1st = nullptr;
    cuDoubleComplex* d_green2nd = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_xValues),
        chunkInputBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_yValues),
        chunkInputBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_green1st),
        chunkGreen1stBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_green2nd),
        chunkGreen2ndBytes));


    // --------------------------------------------------------
    // Create CUDA events
    // --------------------------------------------------------
    cudaEvent_t h2dStart = nullptr;
    cudaEvent_t h2dStop = nullptr;

    cudaEvent_t kernelStart = nullptr;
    cudaEvent_t kernelStop = nullptr;

    cudaEvent_t d2hStart = nullptr;
    cudaEvent_t d2hStop = nullptr;

    CUDA_CHECK(cudaEventCreate(&h2dStart));
    CUDA_CHECK(cudaEventCreate(&h2dStop));

    CUDA_CHECK(cudaEventCreate(&kernelStart));
    CUDA_CHECK(cudaEventCreate(&kernelStop));

    CUDA_CHECK(cudaEventCreate(&d2hStart));
    CUDA_CHECK(cudaEventCreate(&d2hStop));


    // --------------------------------------------------------
    // Process all chunks
    // --------------------------------------------------------
    float totalH2DTime = 0.0F;
    float totalKernelTime = 0.0F;
    float totalD2HTime = 0.0F;

    std::size_t processedPoints = 0;

    for (std::size_t chunkIndex = 0;
        chunkIndex < numberOfChunks;
        ++chunkIndex)
    {
        const std::size_t remainingPoints =
            numPoints - processedPoints;

        const std::size_t currentChunkPoints =
            std::min(
                chunkCapacity,
                remainingPoints);

        const int currentChunkPointsInt =
            static_cast<int>(currentChunkPoints);

        const std::size_t currentInputBytes =
            currentChunkPoints *
            sizeof(double);

        const std::size_t currentGreen1stBytes =
            currentChunkPoints *
            NUM_FIRST_COMPONENTS *
            sizeof(cuDoubleComplex);

        const std::size_t currentGreen2ndBytes =
            currentChunkPoints *
            NUM_SECOND_COMPONENTS *
            sizeof(cuDoubleComplex);

        const int blocksPerGrid =
            (currentChunkPointsInt +
                threadsPerBlock - 1) /
            threadsPerBlock;

        std::cout << "\nProcessing chunk "
            << chunkIndex + 1
            << " / "
            << numberOfChunks
            << '\n';

        std::cout << "Starting global index : "
            << processedPoints
            << '\n';

        std::cout << "Points in chunk       : "
            << currentChunkPoints
            << '\n';


        // ----------------------------------------------------
        // Host-to-device copy
        // ----------------------------------------------------
        CUDA_CHECK(cudaEventRecord(h2dStart));

        CUDA_CHECK(cudaMemcpy(
            d_xValues,
            h_xValues.data() + processedPoints,
            currentInputBytes,
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_yValues,
            h_yValues.data() + processedPoints,
            currentInputBytes,
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(h2dStop));
        CUDA_CHECK(cudaEventSynchronize(h2dStop));

        float currentH2DTime = 0.0F;

        CUDA_CHECK(cudaEventElapsedTime(
            &currentH2DTime,
            h2dStart,
            h2dStop));

        totalH2DTime += currentH2DTime;


        // ----------------------------------------------------
        // Initialize device output arrays
        // ----------------------------------------------------
        CUDA_CHECK(cudaMemset(
            d_green1st,
            0,
            currentGreen1stBytes));

        CUDA_CHECK(cudaMemset(
            d_green2nd,
            0,
            currentGreen2ndBytes));


        // ----------------------------------------------------
        // Kernel execution
        // ----------------------------------------------------
        CUDA_CHECK(cudaEventRecord(kernelStart));

        TestGreenFunctionKernel << <
            blocksPerGrid,
            threadsPerBlock >> > (
                d_xValues,
                d_yValues,
                currentChunkPointsInt,
                d_green1st,
                d_green2nd);

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(kernelStop));
        CUDA_CHECK(cudaEventSynchronize(kernelStop));

        float currentKernelTime = 0.0F;

        CUDA_CHECK(cudaEventElapsedTime(
            &currentKernelTime,
            kernelStart,
            kernelStop));

        totalKernelTime += currentKernelTime;


        // ----------------------------------------------------
        // Device-to-host copy
        // ----------------------------------------------------
        CUDA_CHECK(cudaEventRecord(d2hStart));

        CUDA_CHECK(cudaMemcpy(
            h_green1st.data() +
            processedPoints *
            NUM_FIRST_COMPONENTS,
            d_green1st,
            currentGreen1stBytes,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            h_green2nd.data() +
            processedPoints *
            NUM_SECOND_COMPONENTS,
            d_green2nd,
            currentGreen2ndBytes,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaEventRecord(d2hStop));
        CUDA_CHECK(cudaEventSynchronize(d2hStop));

        float currentD2HTime = 0.0F;

        CUDA_CHECK(cudaEventElapsedTime(
            &currentD2HTime,
            d2hStart,
            d2hStop));

        totalD2HTime += currentD2HTime;

        processedPoints += currentChunkPoints;

        std::cout << "Completed points       : "
            << processedPoints
            << " / "
            << numPoints
            << '\n';
    }


    // --------------------------------------------------------
    // Timing summary
    // --------------------------------------------------------
    const float totalGpuTime =
        totalH2DTime +
        totalKernelTime +
        totalD2HTime;

    const double kernelMicrosecondsPerPoint =
        static_cast<double>(totalKernelTime) *
        1000.0 /
        static_cast<double>(numPoints);

    std::cout << std::fixed
        << std::setprecision(6);

    std::cout
        << "\n========================================\n";

    std::cout << "Host -> Device copy time : "
        << totalH2DTime
        << " ms\n";

    std::cout << "Kernel execution time    : "
        << totalKernelTime
        << " ms\n";

    std::cout << "Device -> Host copy time : "
        << totalD2HTime
        << " ms\n";

    std::cout << "Total GPU processing time: "
        << totalGpuTime
        << " ms\n";

    std::cout << "Kernel time per point    : "
        << kernelMicrosecondsPerPoint
        << " microseconds\n";

    std::cout
        << "========================================\n";


    // --------------------------------------------------------
    // Write timing information
    // --------------------------------------------------------
    std::ofstream timeFile("TIME_GPULaptopMG_50000.dat");

    if (!timeFile)
    {
        std::cerr
            << "Warning: cannot open TIME_GPU.dat\n";
    }
    else
    {
        timeFile << std::scientific
            << std::setprecision(15);

        timeFile
            << "Host->Device copy time:             "   
            << totalH2DTime  
            << "                       ms\n";

        timeFile
            << "Kernel execution time:              "
            << totalKernelTime
            << "                       ms\n";

        timeFile
            << "Device->Host copy time:             "
            << totalD2HTime
            << "                        ms\n";

        timeFile
            << "Total GPU processing time:          "
            << totalGpuTime
            << "                        ms\n";

        timeFile
            << "Kernel time per point:              "
            << kernelMicrosecondsPerPoint
            << "                        microseconds\n";
    }

    /*
    // --------------------------------------------------------
    // Write the real part of green1st component 0
    // --------------------------------------------------------
    std::ofstream outputFile(
        "green1st_component0.dat");

    if (!outputFile)
    {
        std::cerr
            << "Error: cannot open output file.\n";

        CUDA_CHECK(cudaEventDestroy(h2dStart));
        CUDA_CHECK(cudaEventDestroy(h2dStop));

        CUDA_CHECK(cudaEventDestroy(kernelStart));
        CUDA_CHECK(cudaEventDestroy(kernelStop));

        CUDA_CHECK(cudaEventDestroy(d2hStart));
        CUDA_CHECK(cudaEventDestroy(d2hStop));

        CUDA_CHECK(cudaFree(d_xValues));
        CUDA_CHECK(cudaFree(d_yValues));
        CUDA_CHECK(cudaFree(d_green1st));
        CUDA_CHECK(cudaFree(d_green2nd));

        return EXIT_FAILURE;
    }

    outputFile << std::scientific
        << std::setprecision(15);

    // First row contains all y coordinates.
    outputFile << 0.0;

    for (int j = 0; j < numY; ++j)
    {
        outputFile << ' '
            << h_yValues[
                static_cast<std::size_t>(j)];
    }

    outputFile << '\n';
    
    // Remaining rows contain x and Green-function values.
    for (int i = 0; i < numX; ++i)
    {
        const std::size_t firstIndexInRow =
            static_cast<std::size_t>(i) *
            static_cast<std::size_t>(numY);

        outputFile
            << h_xValues[firstIndexInRow];

        for (int j = 0; j < numY; ++j)
        {
            const std::size_t k =
                firstIndexInRow +
                static_cast<std::size_t>(j);

            const std::size_t outputIndex =
                k * NUM_FIRST_COMPONENTS;

            outputFile << ' '
                << cuCreal(
                    h_green1st[outputIndex]);
        }

        outputFile << '\n';
    }

    std::cout
        << "\nResults written to "
        << "green1st_component0.dat\n";

   
    // --------------------------------------------------------
    // Cleanup
    // --------------------------------------------------------
    CUDA_CHECK(cudaEventDestroy(h2dStart));
    CUDA_CHECK(cudaEventDestroy(h2dStop));

    CUDA_CHECK(cudaEventDestroy(kernelStart));
    CUDA_CHECK(cudaEventDestroy(kernelStop));

    CUDA_CHECK(cudaEventDestroy(d2hStart));
    CUDA_CHECK(cudaEventDestroy(d2hStop));

    CUDA_CHECK(cudaFree(d_xValues));
    CUDA_CHECK(cudaFree(d_yValues));
    CUDA_CHECK(cudaFree(d_green1st));
    CUDA_CHECK(cudaFree(d_green2nd));

    return EXIT_SUCCESS;
}
*/

 

















/*
#define CUDA_CHECK(call)                                                     \
do                                                                           \
{                                                                            \
    const cudaError_t errorCode = (call);                                    \
    if (errorCode != cudaSuccess)                                            \
    {                                                                        \
        std::cerr << "CUDA error at "                                        \
                  << __FILE__ << ":" << __LINE__                             \
                  << "\nError name: "                                        \
                  << cudaGetErrorName(errorCode)                             \
                  << "\nDescription: "                                       \
                  << cudaGetErrorString(errorCode)                           \
                  << std::endl;                                              \
        std::exit(EXIT_FAILURE);                                             \
    }                                                                        \
} while (false)


// Each CUDA thread processes one (x,y) point.
__global__
void TestGreenFunctionKernel(
    const double* xValues,
    const double* yValues,
    int numPoints,
    cuDoubleComplex* green1st,
    cuDoubleComplex* green2nd)
{
    constexpr int numFirstComponents = 3;
    constexpr int numSecondComponents = 3;

    const int k =
        static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);

    if (k >= numPoints)
    {
        return;
    }

    const double x = xValues[k];
    const double y = yValues[k];

    cuDoubleComplex localGreen1st[numFirstComponents];
    cuDoubleComplex localGreen2nd[numSecondComponents];

    for (int component = 0;
        component < numFirstComponents;
        ++component)
    {
        localGreen1st[component] =
            make_cuDoubleComplex(0.0, 0.0);
    }

    for (int component = 0;
        component < numSecondComponents;
        ++component)
    {
        localGreen2nd[component] =
            make_cuDoubleComplex(0.0, 0.0);
    }

    InfiniteDepthCombination regularGFGlobal(2);
   // InfiniteDepthCombination regularGFGaussLague(2, 1, 125);

    regularGFGlobal.CalculateWaveTermHRVNondimensionalGlobal(
        x,
        y,
        localGreen1st,
        localGreen2nd);

    for (int component = 0;
        component < numFirstComponents;
        ++component)
    {
        green1st[
            k * numFirstComponents + component] =
            localGreen1st[component];
    }

    for (int component = 0;
        component < numSecondComponents;
        ++component)
    {
        green2nd[
            k * numSecondComponents + component] =
            localGreen2nd[component];
    }
}


int main()
{
    // ========================================================
    // Grid settings
    // ========================================================
    constexpr int numX = 5000;
    constexpr int numY = 5000;
    constexpr int numPoints = numX * numY;

    constexpr int numFirstComponents = 3;
    constexpr int numSecondComponents = 3;

    constexpr int threadsPerBlock = 512;

    const double xMin = 0.001;
    const double xMax = 20.0;

    const double yMin = 0.001;
    const double yMax = 15.0;

    const double xStep =
        (xMax - xMin) / static_cast<double>(numX - 1);

    const double yStep =
        (yMax - yMin) / static_cast<double>(numY - 1);

    std::cout << std::scientific
        << std::setprecision(15);

    std::cout << "Grid size       : "
        << numX << " x " << numY << '\n';

    std::cout << "Total points    : "
        << numPoints << '\n';

    std::cout << "x step          : "
        << xStep << '\n';

    std::cout << "y step          : "
        << yStep << '\n';


    // ========================================================
    // Host arrays
    // ========================================================
    std::vector<double> h_xValues(numPoints);
    std::vector<double> h_yValues(numPoints);

    std::vector<cuDoubleComplex> h_green1st(
        static_cast<std::size_t>(numPoints) *
        numFirstComponents);

    std::vector<cuDoubleComplex> h_green2nd(
        static_cast<std::size_t>(numPoints) *
        numSecondComponents);


    // ========================================================
    // Generate flattened 200 x 200 grid
    //
    // k = i * numY + j
    // ========================================================
    for (int i = 0; i < numX; ++i)
    {
        const double x =
            xMin + static_cast<double>(i) * xStep;

        for (int j = 0; j < numY; ++j)
        {
            const double y =
                yMin + static_cast<double>(j) * yStep;

            const int k = i * numY + j;

            h_xValues[k] = x;
            h_yValues[k] = y;
        }
    }


    // ========================================================
    // Verify grid
    // ========================================================
    const int middleIndex =
        (numX / 2) * numY + numY / 2;

    std::cout << "\nGrid checks\n";

    std::cout << "First point     : ("
        << h_xValues.front() << ", "
        << h_yValues.front() << ")\n";

    std::cout << "Middle point    : ("
        << h_xValues[middleIndex] << ", "
        << h_yValues[middleIndex] << ")\n";

    std::cout << "Last point      : ("
        << h_xValues.back() << ", "
        << h_yValues.back() << ")\n";


    // ========================================================
    // Memory sizes
    // ========================================================
    const std::size_t inputBytes =
        static_cast<std::size_t>(numPoints) *
        sizeof(double);

    const std::size_t green1stBytes =
        static_cast<std::size_t>(numPoints) *
        numFirstComponents *
        sizeof(cuDoubleComplex);

    const std::size_t green2ndBytes =
        static_cast<std::size_t>(numPoints) *
        numSecondComponents *
        sizeof(cuDoubleComplex);

    const std::size_t totalRequiredBytes =
        2 * inputBytes +
        green1stBytes +
        green2ndBytes;

    constexpr double bytesPerMiB =
        1024.0 * 1024.0;

    constexpr double bytesPerGiB =
        1024.0 * 1024.0 * 1024.0;

    std::cout << "\nGPU array memory requirements\n";

    std::cout << "x input       : "
        << inputBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "y input       : "
        << inputBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "green1st      : "
        << green1stBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "green2nd      : "
        << green2ndBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "Total required: "
        << totalRequiredBytes / bytesPerGiB
        << " GiB\n";

    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;

    CUDA_CHECK(cudaMemGetInfo(
        &freeBytes,
        &totalBytes));

    std::cout << "\nGPU memory information\n";

    std::cout << "Total GPU memory : "
        << totalBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "Free GPU memory  : "
        << freeBytes / bytesPerGiB
        << " GiB\n";

    std::cout << "Used GPU memory  : "
        << (totalBytes - freeBytes) / bytesPerGiB
        << " GiB\n";

    if (totalRequiredBytes > freeBytes)
    {
        std::cerr
            << "Error: insufficient GPU memory.\n";

        std::cerr
            << "Required: "
            << totalRequiredBytes / bytesPerMiB
            << " MiB\n";

        std::cerr
            << "Available: "
            << freeBytes / bytesPerMiB
            << " MiB\n";

        return EXIT_FAILURE;
    }
    // ========================================================
    // Device pointers
    // ========================================================
    double* d_xValues = nullptr;
    double* d_yValues = nullptr;

    cuDoubleComplex* d_green1st = nullptr;
    cuDoubleComplex* d_green2nd = nullptr;


    // ========================================================
    // Allocate GPU memory
    //
    // cudaMalloc time is not included in the three timings.
    // ========================================================
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_xValues),
        inputBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_yValues),
        inputBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_green1st),
        green1stBytes));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_green2nd),
        green2ndBytes));


    // ========================================================
    // Create CUDA timing events
    // ========================================================
    cudaEvent_t startCopyH2D = nullptr;
    cudaEvent_t stopCopyH2D = nullptr;

    cudaEvent_t startKernel = nullptr;
    cudaEvent_t stopKernel = nullptr;

    cudaEvent_t startCopyD2H = nullptr;
    cudaEvent_t stopCopyD2H = nullptr;

    CUDA_CHECK(cudaEventCreate(&startCopyH2D));
    CUDA_CHECK(cudaEventCreate(&stopCopyH2D));

    CUDA_CHECK(cudaEventCreate(&startKernel));
    CUDA_CHECK(cudaEventCreate(&stopKernel));

    CUDA_CHECK(cudaEventCreate(&startCopyD2H));
    CUDA_CHECK(cudaEventCreate(&stopCopyD2H));


    // ========================================================
    // 1. Measure Host-to-Device copy time
    // ========================================================
    CUDA_CHECK(cudaEventRecord(startCopyH2D));

    CUDA_CHECK(cudaMemcpy(
        d_xValues,
        h_xValues.data(),
        inputBytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_yValues,
        h_yValues.data(),
        inputBytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(stopCopyH2D));
    CUDA_CHECK(cudaEventSynchronize(stopCopyH2D));

    float copyH2DTime = 0.0F;

    CUDA_CHECK(cudaEventElapsedTime(
        &copyH2DTime,
        startCopyH2D,
        stopCopyH2D));


    // ========================================================
    // Initialize output arrays on GPU
    //
    // Not included in the copy timing.
    // ========================================================
    CUDA_CHECK(cudaMemset(
        d_green1st,
        0,
        green1stBytes));

    CUDA_CHECK(cudaMemset(
        d_green2nd,
        0,
        green2ndBytes));


    // ========================================================
    // Kernel configuration
    // ========================================================
    const int blocksPerGrid =
        (numPoints + threadsPerBlock - 1) /
        threadsPerBlock;

    std::cout << "\nCUDA launch\n";

    std::cout << "Blocks          : "
        << blocksPerGrid << '\n';

    std::cout << "Threads/block   : "
        << threadsPerBlock << '\n';


    // ========================================================
    // Optional warm-up kernel
    //
    // This removes much of the one-time CUDA initialization
    // overhead from the measured kernel time.
    // ========================================================
   // TestGreenFunctionKernel << <blocksPerGrid, threadsPerBlock >> > (
   //     d_xValues,
   //     d_yValues,
   //     numPoints,
   //     d_green1st,
   //     d_green2nd);
   //
   // CUDA_CHECK(cudaGetLastError());
   // CUDA_CHECK(cudaDeviceSynchronize());


    // ========================================================
    // 2. Measure GPU kernel execution time
    // ========================================================
    CUDA_CHECK(cudaEventRecord(startKernel));

    TestGreenFunctionKernel << <blocksPerGrid, threadsPerBlock >> > (
        d_xValues,
        d_yValues,
        numPoints,
        d_green1st,
        d_green2nd);

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stopKernel));
    CUDA_CHECK(cudaEventSynchronize(stopKernel));

    float kernelTime = 0.0F;

    CUDA_CHECK(cudaEventElapsedTime(
        &kernelTime,
        startKernel,
        stopKernel));


    // ========================================================
    // 3. Measure Device-to-Host copy time
    // ========================================================
    CUDA_CHECK(cudaEventRecord(startCopyD2H));

    CUDA_CHECK(cudaMemcpy(
        h_green1st.data(),
        d_green1st,
        green1stBytes,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        h_green2nd.data(),
        d_green2nd,
        green2ndBytes,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(stopCopyD2H));
    CUDA_CHECK(cudaEventSynchronize(stopCopyD2H));

    float copyD2HTime = 0.0F;

    CUDA_CHECK(cudaEventElapsedTime(
        &copyD2HTime,
        startCopyD2H,
        stopCopyD2H));


    // ========================================================
    // Timing summary
    // ========================================================
    const float totalGpuTime =
        copyH2DTime +
        kernelTime +
        copyD2HTime;

    const double averageKernelMicroseconds =
        static_cast<double>(kernelTime) *
        1000.0 /
        static_cast<double>(numPoints);

    std::cout << std::fixed
        << std::setprecision(6);

    std::cout << "\n========================================\n";

    std::cout << "Host -> Device copy time :     "
        << copyH2DTime
        << " ms\n";

    std::cout << "Kernel execution time   :      "
        << kernelTime
        << " ms\n";

    std::cout << "Device -> Host copy time :     "
        << copyD2HTime
        << " ms\n";

    std::cout << "Total GPU processing time:     "
        << totalGpuTime
        << " ms\n";

    std::cout << "Kernel time per point    :     "
        << averageKernelMicroseconds
        << " microseconds\n";

    std::cout << "========================================\n";


    std::ofstream GPUTIME(
        "TIME_GPU.dat");

    GPUTIME << std::scientific
        << std::setprecision(15);

    // First row contains y coordinates.
 

   
    GPUTIME << "Host->Device copy time :               " << copyH2DTime <<"       ms        ";
    GPUTIME << '\n';                                                              
                                                                                  
    GPUTIME << "Kernel execution time    :             " << kernelTime << "       ms        ";
    GPUTIME << '\n';                                 
                                                       
                                                       
    GPUTIME << "Device -> Host copy time :             " << copyD2HTime << "      ms        ";
    GPUTIME << '\n';                                 
                                                       
                                                       
    GPUTIME << "Total GPU processing time:             "  << totalGpuTime << "      ms        ";
    GPUTIME << '\n';                                 
                                                       
                                                       
    GPUTIME << "Kernel time per point    :             " << averageKernelMicroseconds << "       ms        ";;
    GPUTIME << '\n';
    GPUTIME.close();
/*
    // ========================================================
    // Print selected results
    // ========================================================
    const int testIndices[] =
    {
        0,
        middleIndex,
        numPoints - 1
    };

    std::cout << std::scientific
        << std::setprecision(15);

    std::cout << "\nSelected output values\n";

    for (const int k : testIndices)
    {
        std::cout << "\nk = " << k
            << ", x = " << h_xValues[k]
            << ", y = " << h_yValues[k]
            << '\n';

        for (int component = 0;
            component < numFirstComponents;
            ++component)
        {
            const int index =
                k * numFirstComponents +
                component;

            const cuDoubleComplex value =
                h_green1st[index];

            std::cout
                << "green1st[" << component << "] = "
                << cuCreal(value)
                << " + i*" << cuCimag(value)
                << '\n';
        }

        for (int component = 0;
            component < numSecondComponents;
            ++component)
        {
            const int index =
                k * numSecondComponents +
                component;

            const cuDoubleComplex value =
                h_green2nd[index];

            std::cout
                << "green2nd[" << component << "] = "
                << cuCreal(value)
                << " + i*" << cuCimag(value)
                << '\n';
        }
    }


    // ========================================================
    // Write first Green-function component to file
    //
    // First row:
    // 0, y(1), y(2), ..., y(numY)
    //
    // Other rows:
    // x(i), G(x(i),y(1)), ..., G(x(i),y(numY))
    // ========================================================
    std::ofstream outputFile(
        "green1st_component0.dat");

    if (!outputFile)
    {
        std::cerr
            << "Error: cannot open output file.\n";

        CUDA_CHECK(cudaEventDestroy(startCopyH2D));
        CUDA_CHECK(cudaEventDestroy(stopCopyH2D));

        CUDA_CHECK(cudaEventDestroy(startKernel));
        CUDA_CHECK(cudaEventDestroy(stopKernel));

        CUDA_CHECK(cudaEventDestroy(startCopyD2H));
        CUDA_CHECK(cudaEventDestroy(stopCopyD2H));

        CUDA_CHECK(cudaFree(d_xValues));
        CUDA_CHECK(cudaFree(d_yValues));
        CUDA_CHECK(cudaFree(d_green1st));
        CUDA_CHECK(cudaFree(d_green2nd));

        return EXIT_FAILURE;
    }

    outputFile << std::scientific
        << std::setprecision(15);

    // First row contains y coordinates.
    outputFile << 0.0;

    for (int j = 0; j < numY; ++j)
    {
        outputFile << ' '
            << h_yValues[j];
    }

    outputFile << '\n';

    // Write each x row.
    for (int i = 0; i < numX; ++i)
    {
        const int firstIndexInRow =
            i * numY;

        outputFile
            << h_xValues[firstIndexInRow];

        for (int j = 0; j < numY; ++j)
        {
            const int k =
                i * numY + j;

            const int outputIndex =
                k * numFirstComponents;

            outputFile << ' '
                << cuCreal(
                    h_green1st[outputIndex]);
        }

        outputFile << '\n';
    }

    outputFile.close();

    std::cout
        << "\nResults written to "
        << "green1st_component0.dat\n";


    // ========================================================
    // Destroy CUDA events
    // ========================================================
    CUDA_CHECK(cudaEventDestroy(startCopyH2D));
    CUDA_CHECK(cudaEventDestroy(stopCopyH2D));

    CUDA_CHECK(cudaEventDestroy(startKernel));
    CUDA_CHECK(cudaEventDestroy(stopKernel));

    CUDA_CHECK(cudaEventDestroy(startCopyD2H));
    CUDA_CHECK(cudaEventDestroy(stopCopyD2H));


    // ========================================================
    // Free GPU memory
    // ========================================================
    CUDA_CHECK(cudaFree(d_xValues));
    CUDA_CHECK(cudaFree(d_yValues));
    CUDA_CHECK(cudaFree(d_green1st));
    CUDA_CHECK(cudaFree(d_green2nd));

    return EXIT_SUCCESS;
}
     */
 
/*
int main()
{
    //-----------------------------------------
       // Geometry
       //-----------------------------------------

    double fieldPosition[3] =
    {
        0.50,
        0.30,
       -0.20
    };

    double sourcePosition[3] =
    {
        0.00,
        0.00,
       -1.00
    };

    //-----------------------------------------
    // Parameters
    //-----------------------------------------

    size_t freeMem = 0;
    size_t totalMem = 0;

    cudaMemGetInfo(&freeMem, &totalMem);

    std::cout << "GPU total memory = "
        << totalMem / 1024.0 / 1024.0/1024.0   << " GB\n";

    std::cout << "GPU free memory  = "
        << freeMem / 1024.0 / 1024.0 /1024.0  << " GB\n";

    std::cout << "GPU used memory  = "
        << (totalMem - freeMem) / 1024.0 / 1024.0/1024.0 << " GB\n";
   


    double waveNumber = 1.25;

    // 1 = include singular Rankine term
    int singularFlag = 1;

    //-----------------------------------------
    // Output arrays
    //-----------------------------------------

    cuDoubleComplex green1st[4];
    cuDoubleComplex green2nd[6];

    for (int i = 0; i < 4; i++)
        green1st[i] = make_cuDoubleComplex(0.0, 0.0);

    for (int i = 0; i < 6; i++)
        green2nd[i] = make_cuDoubleComplex(0.0, 0.0);

    //-----------------------------------------
    // Test Global Method
    //-----------------------------------------

    InfiniteDepthCombination globalGF(1);

    globalGF.CalculateGFFieldField(
        fieldPosition,
        sourcePosition,
        waveNumber,
        singularFlag,
        green1st,
        green2nd);

    std::cout << "\n========== Global Method ==========\n";

    for (int i = 0; i < 4; i++)
    {
        std::cout
            << "green1st[" << i << "] = "
            << green1st[i].x
            << " + "
            << green1st[i].y
            << "i\n";
    }

    for (int i = 0; i < 6; i++)
    {
        std::cout
            << "green2nd[" << i << "] = "
            << green2nd[i].x
            << " + "
            << green2nd[i].y
            << "i\n";
    }

    //-----------------------------------------
    // Test Regular Method (gauss laguerre method)
    //------------------------- ----------------

    for (int i = 0; i < 4; i++)
        green1st[i] = make_cuDoubleComplex(0.0, 0.0);

    for (int i = 0; i < 6; i++)
        green2nd[i] = make_cuDoubleComplex(0.0, 0.0);

    InfiniteDepthCombination regularGF(2);

 //   InfiniteDepthCombination(const int method, const int gaussMethod, const int numSeeds = 40)

    regularGF.CalculateGFFieldField(
        fieldPosition,
        sourcePosition,
        waveNumber,
        singularFlag,
        green1st,
        green2nd);




    std::cout << "\n========== Regular Method (  fixed order gauss-Laguerre) ==========\n";

    for (int i = 0; i < 4; i++)
    {
        std::cout
            << "green1st[" << i << "] = "
            << green1st[i].x
            << " + "
            << green1st[i].y
            << "i\n";
    }

    for (int i = 0; i < 6; i++)
    {
        std::cout
            << "green2nd[" << i << "] = "
            << green2nd[i].x
            << " + "
            << green2nd[i].y
            << "i\n";
    }


    //-----------------------------------------
   // Test Regular Method (gauss Legendre method)
   //-----------------------------------------

    for (int i = 0; i < 4; i++)
        green1st[i] = make_cuDoubleComplex(0.0, 0.0);

    for (int i = 0; i < 6; i++)
        green2nd[i] = make_cuDoubleComplex(0.0, 0.0);

    InfiniteDepthCombination regularGF2(2, 2);

    //   InfiniteDepthCombination(const int method, const int gaussMethod, const int numSeeds = 40)

    regularGF2.CalculateGFFieldField(
        fieldPosition,
        sourcePosition,
        waveNumber,
        singularFlag,
        green1st,
        green2nd);

    std::cout << "\n========== Regular Method (fixed order gauss-legendre) ==========\n";

    for (int i = 0; i < 4; i++)
    {
        std::cout
            << "green1st[" << i << "] = "
            << green1st[i].x
            << " + "
            << green1st[i].y
            << "i\n";
    }

    for (int i = 0; i < 6; i++)
    {
        std::cout
            << "green2nd[" << i << "] = "
            << green2nd[i].x
            << " + "
            << green2nd[i].y
            << "i\n";
    }


    //-----------------------------------------
 // Test Regular Method (adaptive gauss fixed order mthod)
 //-----------------------------------------

    for (int i = 0; i < 4; i++)
        green1st[i] = make_cuDoubleComplex(0.0, 0.0);

    for (int i = 0; i < 6; i++)
        green2nd[i] = make_cuDoubleComplex(0.0, 0.0);

    InfiniteDepthCombination regularGF3(2, 3,8);

    //   InfiniteDepthCombination(const int method, const int gaussMethod, const int numSeeds = 40)

    regularGF3.CalculateGFFieldField(
        fieldPosition,
        sourcePosition,
        waveNumber,
        singularFlag,
        green1st,
        green2nd);

    std::cout << "\n========== Regular Method (adaptive fixed order gauss-legendre)==========\n";

    for (int i = 0; i < 4; i++)
    {
        std::cout
            << "green1st[" << i << "] = "
            << green1st[i].x
            << " + "
            << green1st[i].y
            << "i\n";
    }

    for (int i = 0; i < 6; i++)
    {
        std::cout
            << "green2nd[" << i << "] = "
            << green2nd[i].x
            << " + "
            << green2nd[i].y
            << "i\n";
    }

    //---------------------------------------------
    std::ofstream foutGreen("GreenFunctionM1.dat");
    std::ofstream foutGreenDX("GreenFunctionM11stX.dat");
    std::ofstream foutGreenDY("GreenFunctionM11stY.dat");
                                            
    std::ofstream foutGreenDXDX("GreenFunctionM12ndXX.dat");
    std::ofstream foutGreenDXDY("GreenFunctionM12ndXY.dat");
    std::ofstream foutGreenDYDY("GreenFunctionM12ndYY.dat");

    foutGreen << std::scientific << std::setprecision(16);
    foutGreenDX << std::scientific << std::setprecision(16);
    foutGreenDY << std::scientific << std::setprecision(16);

    foutGreenDXDX << std::scientific << std::setprecision(16);
    foutGreenDXDY << std::scientific << std::setprecision(16);
    foutGreenDYDY << std::scientific << std::setprecision(16);



    int numberSize = 200;
    double xMin = 0.001, xMax = 15.0;
    double yMin = 0.001, yMax = 22.0;

    double xStep = (xMax - xMin) / (numberSize - 1);
    double yStep = (yMax - yMin) / (numberSize - 1);

    InfiniteDepthCombination regularGFGaussLague(2,1,125);

 
  
    cuDoubleComplex  greenHRV1ST[3], greenHRV2nd[3];

    foutGreen     << "xinput               " << " ";
    foutGreenDX   << "xinput               "  << " ";
    foutGreenDY   << "xinput               "  << " ";

    foutGreenDXDX << "xinput               "  << " ";
    foutGreenDXDY << "xinput               "  << " ";
    foutGreenDYDY << "xinput               "  << " ";


    for (int j = 0; j < numberSize; ++j)
    {
        double yInput = yMin + j * yStep;
        foutGreen << yInput << " ";
        foutGreenDX << yInput << " ";
        foutGreenDY << yInput << " ";

        foutGreenDXDX << yInput << " ";
        foutGreenDXDY << yInput << " ";
        foutGreenDYDY << yInput << " ";

    }
    foutGreen << std::endl;
    foutGreenDX << std::endl;
    foutGreenDY << std::endl;

    foutGreenDXDX << std::endl;
    foutGreenDXDY << std::endl;
    foutGreenDYDY << std::endl;

    // first mehtod----------------------using the Gauss-laguerre method----------------//
    for (int i = 0; i < numberSize; ++i)
    {
        double xInput = xMin + i * xStep;

        foutGreen    << xInput << " ";
        foutGreenDX << xInput << " ";
        foutGreenDY << xInput << " ";

        foutGreenDXDX << xInput << " ";
        foutGreenDXDY << xInput << " ";
        foutGreenDYDY << xInput << " ";

        for (int j = 0; j < numberSize; ++j)
        {
            double yInput = yMin + j * yStep;

            regularGFGaussLague.CalculateWaveTermHRVNondimensionalRegular(xInput, yInput, greenHRV1ST, greenHRV2nd);

            //-------------------Green function---------------------//

            foutGreen   << greenHRV1ST[0].x << " ";       //-------------------Green function  ---------------------//
            foutGreenDX << greenHRV1ST[1].x << " ";       //-------------------Green function DX---------------------//
            foutGreenDY << greenHRV1ST[2].x << " ";       //-------------------Green function DY---------------------//
            foutGreenDXDX << greenHRV2nd[0].x << " ";     //-------------------Green function DXDX---------------------//
            foutGreenDXDY << greenHRV2nd[1].x << " ";     //-------------------Green function DXDY---------------------//
            foutGreenDYDY << greenHRV2nd[2].x << " ";     //-------------------Green function DYDY---------------------//
  
        }
        foutGreen << std::endl;
        foutGreenDX << std::endl;
        foutGreenDY << std::endl;

        foutGreenDXDX << std::endl;
        foutGreenDXDY << std::endl;
        foutGreenDYDY << std::endl;


    }
    foutGreen.close();

  
    foutGreenDX.close();
    foutGreenDY.close();

    foutGreenDXDX.close();
    foutGreenDXDY.close();
    foutGreenDYDY.close();


    //---------------------------------------------
    std::ofstream foutGreenM2("GreenFunctionM2.dat");
    std::ofstream foutGreenM2DX("GreenFunctionM21stX.dat");
    std::ofstream foutGreenM2DY("GreenFunctionM21stY.dat");

    std::ofstream foutGreenM2DXDX("GreenFunctionM22ndXX.dat");
    std::ofstream foutGreenM2DXDY("GreenFunctionM22ndXY.dat");
    std::ofstream foutGreenM2DYDY("GreenFunctionM22ndYY.dat");

    foutGreenM2 << std::scientific << std::setprecision(16);
    foutGreenM2DX << std::scientific << std::setprecision(16);
    foutGreenM2DY << std::scientific << std::setprecision(16);

    foutGreenM2DXDX << std::scientific << std::setprecision(16);
    foutGreenM2DXDY << std::scientific << std::setprecision(16);
    foutGreenM2DYDY << std::scientific << std::setprecision(16);



    numberSize = 200;
    xMin = 0.001, xMax = 15.0;
    yMin = 0.001, yMax = 22.0;

    xStep = (xMax - xMin) / (numberSize - 1);
    yStep = (yMax - yMin) / (numberSize - 1);

    InfiniteDepthCombination regularGFGaussLege(2, 2, 156);
     

    foutGreenM2 << "xinput               " << " ";
    foutGreenM2DX << "xinput               " << " ";
    foutGreenM2DY << "xinput               " << " ";

    foutGreenM2DXDX << "xinput               " << " ";
    foutGreenM2DXDY << "xinput               " << " ";
    foutGreenM2DYDY << "xinput               " << " ";


    for (int j = 0; j < numberSize; ++j)
    {
        double yInput = yMin + j * yStep;
        foutGreenM2 << yInput << " ";
        foutGreenM2DX << yInput << " ";
        foutGreenM2DY << yInput << " ";

        foutGreenM2DXDX << yInput << " ";
        foutGreenM2DXDY << yInput << " ";
        foutGreenM2DYDY << yInput << " ";

    }
    foutGreenM2 << std::endl;
    foutGreenM2DX << std::endl;
    foutGreenM2DY << std::endl;

    foutGreenM2DXDX << std::endl;
    foutGreenM2DXDY << std::endl;
    foutGreenM2DYDY << std::endl;

    // first mehtod----------------------using the Gauss-laguerre method----------------//
    for (int i = 0; i < numberSize; ++i)
    {
        double xInput = xMin + i * xStep;

        foutGreenM2 << xInput << " ";
        foutGreenM2DX << xInput << " ";
        foutGreenM2DY << xInput << " ";

        foutGreenM2DXDX << xInput << " ";
        foutGreenM2DXDY << xInput << " ";
        foutGreenM2DYDY << xInput << " ";

        for (int j = 0; j < numberSize; ++j)
        {
            double yInput = yMin + j * yStep;

            regularGFGaussLege.CalculateWaveTermHRVNondimensionalRegular(xInput, yInput, greenHRV1ST, greenHRV2nd);

            //-------------------Green function---------------------//

            foutGreenM2 << greenHRV1ST[0].x << " ";       //-------------------Green function  ---------------------//
            foutGreenM2DX << greenHRV1ST[1].x << " ";       //-------------------Green function DX---------------------//
            foutGreenM2DY << greenHRV1ST[2].x << " ";       //-------------------Green function DY---------------------//
            foutGreenM2DXDX << greenHRV2nd[0].x << " ";     //-------------------Green function DXDX---------------------//
            foutGreenM2DXDY << greenHRV2nd[1].x << " ";     //-------------------Green function DXDY---------------------//
            foutGreenM2DYDY << greenHRV2nd[2].x << " ";     //-------------------Green function DYDY---------------------//

        }
        foutGreenM2 << std::endl;
        foutGreenM2DX << std::endl;
        foutGreenM2DY << std::endl;

        foutGreenM2DXDX << std::endl;
        foutGreenM2DXDY << std::endl;
        foutGreenM2DYDY << std::endl;


    }
    foutGreenM2.close();


    foutGreenM2DX.close();
    foutGreenM2DY.close();

    foutGreenM2DXDX.close();
    foutGreenM2DXDY.close();
    foutGreenM2DYDY.close();


    //---------------------------------------------
    std::ofstream foutGreenM3("GreenFunctionM3.dat");
    std::ofstream foutGreenM3DX("GreenFunctionM31stX.dat");
    std::ofstream foutGreenM3DY("GreenFunctionM31stY.dat");

    std::ofstream foutGreenM3DXDX("GreenFunctionM32ndXX.dat");
    std::ofstream foutGreenM3DXDY("GreenFunctionM32ndXY.dat");
    std::ofstream foutGreenM3DYDY("GreenFunctionM32ndYY.dat");

    foutGreenM3 << std::scientific << std::setprecision(16);
    foutGreenM3DX << std::scientific << std::setprecision(16);
    foutGreenM3DY << std::scientific << std::setprecision(16);

    foutGreenM3DXDX << std::scientific << std::setprecision(16);
    foutGreenM3DXDY << std::scientific << std::setprecision(16);
    foutGreenM3DYDY << std::scientific << std::setprecision(16);



   numberSize = 200;
    xMin = 0.001, xMax = 15.0;
    yMin = 0.001, yMax = 22.0;

    xStep = (xMax - xMin) / (numberSize - 1);
    yStep = (yMax - yMin) / (numberSize - 1);

    InfiniteDepthCombination regularGFGaussAdaptLege(2, 3, 5);


 

    foutGreenM3 << "xinput               " << " ";
    foutGreenM3DX << "xinput               " << " ";
    foutGreenM3DY << "xinput               " << " ";

    foutGreenM3DXDX << "xinput               " << " ";
    foutGreenM3DXDY << "xinput               " << " ";
    foutGreenM3DYDY << "xinput               " << " ";


    for (int j = 0; j < numberSize; ++j)
    {
        double yInput = yMin + j * yStep;
        foutGreenM3 << yInput << " ";
        foutGreenM3DX << yInput << " ";
        foutGreenM3DY << yInput << " ";

        foutGreenM3DXDX << yInput << " ";
        foutGreenM3DXDY << yInput << " ";
        foutGreenM3DYDY << yInput << " ";

    }
    foutGreenM3 << std::endl;
    foutGreenM3DX << std::endl;
    foutGreenM3DY << std::endl;

    foutGreenM3DXDX << std::endl;
    foutGreenM3DXDY << std::endl;
    foutGreenM3DYDY << std::endl;

    // first mehtod----------------------using the Gauss-laguerre method----------------//
    for (int i = 0; i < numberSize; ++i)
    {
        double xInput = xMin + i * xStep;

        foutGreenM3 << xInput << " ";
        foutGreenM3DX << xInput << " ";
        foutGreenM3DY << xInput << " ";

        foutGreenM3DXDX << xInput << " ";
        foutGreenM3DXDY << xInput << " ";
        foutGreenM3DYDY << xInput << " ";

        for (int j = 0; j < numberSize; ++j)
        {
            double yInput = yMin + j * yStep;

            xInput = 0.02;
            yInput = 0.05;

            regularGFGaussAdaptLege.CalculateWaveTermHRVNondimensionalRegular(xInput, yInput, greenHRV1ST, greenHRV2nd);

            //-------------------Green function---------------------//

            foutGreenM3 << greenHRV1ST[0].x << " ";       //-------------------Green function  ---------------------//
            foutGreenM3DX << greenHRV1ST[1].x << " ";       //-------------------Green function DX---------------------//
            foutGreenM3DY << greenHRV1ST[2].x << " ";       //-------------------Green function DY---------------------//
            foutGreenM3DXDX << greenHRV2nd[0].x << " ";     //-------------------Green function DXDX---------------------//
            foutGreenM3DXDY << greenHRV2nd[1].x << " ";     //-------------------Green function DXDY---------------------//
            foutGreenM3DYDY << greenHRV2nd[2].x << " ";     //-------------------Green function DYDY---------------------//

        }
        foutGreenM3 << std::endl;
        foutGreenM3DX << std::endl;
        foutGreenM3DY << std::endl;

        foutGreenM3DXDX << std::endl;
        foutGreenM3DXDY << std::endl;
        foutGreenM3DYDY << std::endl;


    }
    foutGreenM3.close();


    foutGreenM3DX.close();
    foutGreenM3DY.close();

    foutGreenM3DXDX.close();
    foutGreenM3DXDY.close();
    foutGreenM3DYDY.close();
    //---------------------------------------------
    std::ofstream foutGreenM4("GreenFunctionMG.dat");
    std::ofstream foutGreenM4DX("GreenFunctionMG1stX.dat");
    std::ofstream foutGreenM4DY("GreenFunctionMG1stY.dat");

    std::ofstream foutGreenM4DXDX("GreenFunctionMG2ndXX.dat");
    std::ofstream foutGreenM4DXDY("GreenFunctionMG2ndXY.dat");
    std::ofstream foutGreenM4DYDY("GreenFunctionMG2ndYY.dat");

    foutGreenM4 << std::scientific << std::setprecision(16);
    foutGreenM4DX << std::scientific << std::setprecision(16);
    foutGreenM4DY << std::scientific << std::setprecision(16);

    foutGreenM4DXDX << std::scientific << std::setprecision(16);
    foutGreenM4DXDY << std::scientific << std::setprecision(16);
    foutGreenM4DYDY << std::scientific << std::setprecision(16);



    numberSize = 200;
    xMin = 0.001, xMax = 15.0;
    yMin = 0.001, yMax = 22.0;

    xStep = (xMax - xMin) / (numberSize - 1);
    yStep = (yMax - yMin) / (numberSize - 1);

    InfiniteDepthCombination regularGFGlobal(1);




    foutGreenM4 << "xinput               " << " ";
    foutGreenM4DX << "xinput               " << " ";
    foutGreenM4DY << "xinput               " << " ";

    foutGreenM4DXDX << "xinput               " << " ";
    foutGreenM4DXDY << "xinput               " << " ";
    foutGreenM4DYDY << "xinput               " << " ";


    for (int j = 0; j < numberSize; ++j)
    {
        double yInput = yMin + j * yStep;
        foutGreenM4 << yInput << " ";
        foutGreenM4DX << yInput << " ";
        foutGreenM4DY << yInput << " ";

        foutGreenM4DXDX << yInput << " ";
        foutGreenM4DXDY << yInput << " ";
        foutGreenM4DYDY << yInput << " ";

    }
    foutGreenM4 << std::endl;
    foutGreenM4DX << std::endl;
    foutGreenM4DY << std::endl;

    foutGreenM4DXDX << std::endl;
    foutGreenM4DXDY << std::endl;
    foutGreenM4DYDY << std::endl;

    // first mehtod----------------------using the Gauss-laguerre method----------------//
    for (int i = 0; i < numberSize; ++i)
    {
        double xInput = xMin + i * xStep;

        foutGreenM4 << xInput << " ";
        foutGreenM4DX << xInput << " ";
        foutGreenM4DY << xInput << " ";

        foutGreenM4DXDX << xInput << " ";
        foutGreenM4DXDY << xInput << " ";
        foutGreenM4DYDY << xInput << " ";

        for (int j = 0; j < numberSize; ++j)
        {
            double yInput = yMin + j * yStep;

            regularGFGlobal.CalculateWaveTermHRVNondimensionalGlobal(xInput, -yInput, greenHRV1ST, greenHRV2nd);

            //-------------------Green function---------------------//

            foutGreenM4 << -greenHRV1ST[0].x << " ";       //-------------------Green function  ---------------------//
            foutGreenM4DX << -greenHRV1ST[1].x << " ";       //-------------------Green function DX---------------------//
            foutGreenM4DY << -greenHRV1ST[2].x << " ";       //-------------------Green function DY---------------------//
            foutGreenM4DXDX << -greenHRV2nd[0].x << " ";     //-------------------Green function DXDX---------------------//
            foutGreenM4DXDY << -greenHRV2nd[1].x << " ";     //-------------------Green function DXDY---------------------//
            foutGreenM4DYDY << -greenHRV2nd[2].x << " ";     //-------------------Green function DYDY---------------------//

        }
        foutGreenM4 << std::endl;
        foutGreenM4DX << std::endl;
        foutGreenM4DY << std::endl;

        foutGreenM4DXDX << std::endl;
        foutGreenM4DXDY << std::endl;
        foutGreenM4DYDY << std::endl;


    }
    foutGreenM4.close();


    foutGreenM4DX.close();
    foutGreenM4DY.close();

    foutGreenM4DXDX.close();
    foutGreenM4DXDY.close();
    foutGreenM4DYDY.close();


    cudaDeviceReset();

    return 0;
}
 */
/*
int main()
{
    constexpr int numberSize = 10000;

    constexpr std::size_t totalPoints =
        static_cast<std::size_t>(numberSize) *
        static_cast<std::size_t>(numberSize);

    const double xMin = 0.001;
    const double xMax = 15.0;

    const double yMin = 0.001;
    const double yMax = 22.0;

    const double xStep =
        (xMax - xMin) /
        static_cast<double>(numberSize - 1);

    const double yStep =
        (yMax - yMin) /
        static_cast<double>(numberSize - 1);

    // Store one component so the compiler cannot discard the work.
    std::vector<cuDoubleComplex> green1stResults(
        totalPoints);

    std::vector<cuDoubleComplex> green2ndResults(
        totalPoints);

    std::cout << "Number of grid points: "
        << totalPoints << '\n';

    std::cout << "Maximum OpenMP threads: "
        << omp_get_max_threads() << '\n';

    const double cpuStartTime =
        omp_get_wtime();
 

 #pragma omp parallel
    {
        // One independent Green-function object per CPU thread.
        InfiniteGreenFunctionGlobal regularGFGaussGlobal;

        // These arrays are also private to each thread.
        cuDoubleComplex greenHRV1st[3];
        cuDoubleComplex greenHRV2nd[3];

 #pragma omp for collapse(2) schedule(static)
        for (int j = 0; j < numberSize; ++j)
        {
            for (int i = 0; i < numberSize; ++i)
            {

               //std::cout
               //    << "Actual OpenMP threads = "
               //    << omp_get_num_threads()
               //    << '\n';
                const double xInput =
                    xMin +
                    static_cast<double>(i) * xStep;

                const double yInput =
                    yMin +
                    static_cast<double>(j) * yStep;

                const double distanceImage =
                    std::sqrt(
                        xInput * xInput +
                        yInput * yInput);

                // Initialize local output arrays.
                for (int component = 0;
                    component < 3;
                    ++component)
                {
                    greenHRV1st[component] =
                        make_cuDoubleComplex(0.0, 0.0);

                    greenHRV2nd[component] =
                        make_cuDoubleComplex(0.0, 0.0);
                }

                regularGFGaussGlobal
                    .UpdateInformationInfinityType3(
                        xInput,
                        yInput,
                        distanceImage);

                regularGFGaussGlobal
                    .CalculateInfinityGFNondimension(
                        xInput,
                        yInput,
                        greenHRV1st,
                        greenHRV2nd);

               // const std::size_t k =
               //     static_cast<std::size_t>(j) *
               //     static_cast<std::size_t>(numberSize) +
               //     static_cast<std::size_t>(i);

            //    // Save at least the required outputs.
            //    green1stResults[k] =
            //        greenHRV1st[0];
            //
            //    green2ndResults[k] =
            //        greenHRV2nd[0];
            }
        }
    }

    const double cpuStopTime =
        omp_get_wtime();

    const double cpuTimeSeconds =
        cpuStopTime - cpuStartTime;

    const double calculationsPerSecond =
        static_cast<double>(totalPoints) /
        cpuTimeSeconds;

    std::cout << std::fixed
        << std::setprecision(6);

    std::cout << "\nOpenMP CPU time: "
        << cpuTimeSeconds
        << " s\n";

    std::cout << "Calculation rate: "
        << calculationsPerSecond
        << " points/s\n";

    // Prevent unused-result optimization and verify calculation.
  //  const std::size_t lastIndex =
  //      totalPoints - 1;

   // std::cout << "Last result: "
   //     << cuCreal(green1stResults[lastIndex])
   //     << " + i*"
   //     << cuCimag(green1stResults[lastIndex])
   //     << '\n';

    return EXIT_SUCCESS;
}
 */