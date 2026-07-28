#ifndef GaussGLE_CUH
#define GaussGLE_CUH

#include "GaussBasic.cuh"
#include "ProgramConstant.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <vector>


// ============================================================
// Host-side builder and owner of Gauss-Legendre nodes and weights
//
// The Gauss-Legendre numerical algorithm is preserved from the
// original GaussLegendre class. Root generation runs only once
// on the CPU.
// ============================================================
class GaussLegendreHostTable
{
public:

    explicit GaussLegendreHostTable(
        const int numberSeeds = 100)
    {
        Build(numberSeeds);
    }


    void Build(
        const int numberSeeds)
    {
        if (numberSeeds <= 0)
        {
            throw std::invalid_argument(
                "GaussLegendreHostTable: "
                "numberSeeds must be positive.");
        }

        seeds_.assign(
            numberSeeds,
            0.0);

        weights_.assign(
            numberSeeds,
            0.0);

        CalculateSeedsWeights(
            numberSeeds);
    }


    int Count() const noexcept
    {
        return static_cast<int>(
            seeds_.size());
    }


    const double* Seeds() const noexcept
    {
        return seeds_.data();
    }


    const double* Weights() const noexcept
    {
        return weights_.data();
    }


    GaussView HostView() const noexcept
    {
        return GaussView(
            Seeds(),
            Weights(),
            Count());
    }


private:

    // --------------------------------------------------------
    // Original Gauss-Legendre algorithm
    // --------------------------------------------------------
    void CalculateSeedsWeights(
        const int numberSeeds)
    {
        const int halfNumber =
            (numberSeeds + 1) / 2;

        const double pi =
            ProgramConstantModule::pIConstant;

        for (int i = 0;
            i < halfNumber;
            ++i)
        {
            // Original initial root estimate.
            double zInput =
                std::cos(
                    pi *
                    (4.0 * (i + 1) - 1.0) /
                    (4.0 * numberSeeds + 2.0));

            double polynomialN = 0.0;
            double polynomialNMinusOne = 0.0;
            double derivative = 0.0;

            // Original Newton iteration.
            for (int iteration = 0;
                iteration <
                ProgramConstantModule::maxIteration;
                ++iteration)
            {
                polynomialN = 1.0;
                polynomialNMinusOne = 0.0;

                for (int k = 1;
                    k <= numberSeeds;
                    ++k)
                {
                    const double polynomialNMinusTwo =
                        polynomialNMinusOne;

                    polynomialNMinusOne =
                        polynomialN;

                    polynomialN =
                        ((2.0 * k - 1.0) *
                            zInput *
                            polynomialNMinusOne -
                            (k - 1.0) *
                            polynomialNMinusTwo) /
                        static_cast<double>(k);
                }

                derivative =
                    numberSeeds *
                    (zInput * polynomialN -
                        polynomialNMinusOne) /
                    (zInput * zInput - 1.0);

                const double oldZInput =
                    zInput;

                zInput =
                    oldZInput -
                    polynomialN / derivative;

                if (std::fabs(
                    zInput - oldZInput) <=
                    ProgramConstantModule::
                    globalTolerance)
                {
                    break;
                }
            }

            const int symmetricIndex =
                numberSeeds - 1 - i;

            seeds_[i] =
                -zInput;

            seeds_[symmetricIndex] =
                zInput;

            weights_[i] =
                2.0 /
                ((1.0 - zInput * zInput) *
                    derivative *
                    derivative);

            weights_[symmetricIndex] =
                weights_[i];
        }
    }


private:

    std::vector<double> seeds_;
    std::vector<double> weights_;
};


// ============================================================
// GPU owner for one shared Gauss-Legendre table
//
// Create this object once on the CPU. It uploads the completed
// table once and returns a lightweight GaussView for kernels.
// ============================================================
class GaussLegendreDeviceTable
{
public:

    GaussLegendreDeviceTable() = default;


    explicit GaussLegendreDeviceTable(
        const GaussLegendreHostTable& hostTable)
    {
        Upload(hostTable);
    }


    GaussLegendreDeviceTable(
        const GaussLegendreDeviceTable&) = delete;


    GaussLegendreDeviceTable& operator=(
        const GaussLegendreDeviceTable&) = delete;


    GaussLegendreDeviceTable(
        GaussLegendreDeviceTable&& other) noexcept
    {
        MoveFrom(other);
    }


    GaussLegendreDeviceTable& operator=(
        GaussLegendreDeviceTable&& other) noexcept
    {
        if (this != &other)
        {
            Release();
            MoveFrom(other);
        }

        return *this;
    }


    ~GaussLegendreDeviceTable()
    {
        Release();
    }


    void Upload(
        const GaussLegendreHostTable& hostTable)
    {
        Release();

        count_ =
            hostTable.Count();

        const std::size_t bytes =
            static_cast<std::size_t>(
                count_) *
            sizeof(double);

        CheckCuda(
            cudaMalloc(
                reinterpret_cast<void**>(
                    &deviceSeeds_),
                bytes));

        try
        {
            CheckCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(
                        &deviceWeights_),
                    bytes));

            CheckCuda(
                cudaMemcpy(
                    deviceSeeds_,
                    hostTable.Seeds(),
                    bytes,
                    cudaMemcpyHostToDevice));

            CheckCuda(
                cudaMemcpy(
                    deviceWeights_,
                    hostTable.Weights(),
                    bytes,
                    cudaMemcpyHostToDevice));
        }
        catch (...)
        {
            Release();
            throw;
        }
    }


    GaussView View() const noexcept
    {
        return GaussView(
            deviceSeeds_,
            deviceWeights_,
            count_);
    }


    void Release() noexcept
    {
        if (deviceSeeds_ != nullptr)
        {
            cudaFree(deviceSeeds_);
            deviceSeeds_ = nullptr;
        }

        if (deviceWeights_ != nullptr)
        {
            cudaFree(deviceWeights_);
            deviceWeights_ = nullptr;
        }

        count_ = 0;
    }


private:

    static void CheckCuda(
        const cudaError_t error)
    {
        if (error != cudaSuccess)
        {
            throw std::runtime_error(
                cudaGetErrorString(error));
        }
    }


    void MoveFrom(
        GaussLegendreDeviceTable& other) noexcept
    {
        deviceSeeds_ =
            other.deviceSeeds_;

        deviceWeights_ =
            other.deviceWeights_;

        count_ =
            other.count_;

        other.deviceSeeds_ = nullptr;
        other.deviceWeights_ = nullptr;
        other.count_ = 0;
    }


private:

    double* deviceSeeds_ = nullptr;
    double* deviceWeights_ = nullptr;
    int count_ = 0;
};


#endif
 


 

