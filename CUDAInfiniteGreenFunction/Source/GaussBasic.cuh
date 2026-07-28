#ifndef GAUSS_BASIC_CUH
#define GAUSS_BASIC_CUH

#include <cuda_runtime.h>

// Lightweight quadrature view.
//
// This object owns no memory. It is safe and inexpensive to copy into a
// kernel or store as a member of another device-side evaluator.
struct GaussView
{
    const double* seeds;
    const double* weights;
    int count;

    __host__ __device__ __forceinline__
    GaussView()
        : seeds(nullptr), weights(nullptr), count(0)
    {
    }

    __host__ __device__ __forceinline__
    GaussView(const double* seedData,
              const double* weightData,
              const int numberSeeds)
        : seeds(seedData), weights(weightData), count(numberSeeds)
    {
    }

    __host__ __device__ __forceinline__
    bool IsValid() const
    {
        return seeds != nullptr && weights != nullptr && count > 0;
    }

    __host__ __device__ __forceinline__
    double Seed(const int index) const
    {
        return seeds[index];
    }

    __host__ __device__ __forceinline__
    double Weight(const int index) const
    {
        return weights[index];
    }
};

#endif
