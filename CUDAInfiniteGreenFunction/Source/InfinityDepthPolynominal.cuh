#ifndef InfinityDepthPolynominal_CUH
#define InfinityDepthPolynominal_CUH

 

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>


// ============================================================
// Lightweight non-owning polynomial view
//
// This is the object passed into a CUDA kernel. It owns no
// memory and contains only two device pointers.
// ============================================================
struct InfiniteDepthPolynominalView
{
    const double* polynomialL;
    const double* polynomialDH;

    __host__ __device__ __forceinline__
        InfiniteDepthPolynominalView()
        : polynomialL(nullptr),
        polynomialDH(nullptr)
    {
    }

    __host__ __device__ __forceinline__
        InfiniteDepthPolynominalView(
            const double* polynomialLInput,
            const double* polynomialDHInput)
        : polynomialL(polynomialLInput),
        polynomialDH(polynomialDHInput)
    {
    }

    __host__ __device__ __forceinline__
        bool IsValid() const
    {
        return polynomialL != nullptr &&
            polynomialDH != nullptr;
    }
};


// ============================================================
// Host-side coefficient owner
//
// This follows the same idea as GaussLaguerreHostTable.
// The coefficient values are prepared once on the CPU.
// ============================================================
class InfiniteDepthPolynominalHostTable
{
public:
    static const int NumberOrders = 10;
    static const int NumberLComponents = 4;
    static const int NumberDHComponents = 3;

    InfiniteDepthPolynominalHostTable()
    {
        Initialize();
    }

    const double* PolynomialL() const noexcept
    {
        return polynomialL_;
    }

    const double* PolynomialDH() const noexcept
    {
        return polynomialDH_;
    }

    InfiniteDepthPolynominalView HostView() const noexcept
    {
        return InfiniteDepthPolynominalView(
            polynomialL_,
            polynomialDH_);
    }

private:
    void Initialize()
    {
        const double polynomialLInput
            [NumberOrders][NumberLComponents] =
        {
            {      1.2100,      0.9380,      1.2680,       0.6320 },
            {    -13.3280,      5.3730,     -9.7470,     -40.9700 },
            {    215.8960,    -67.9200,    209.6530,     667.1600 },
            {  -1763.9600,    796.5340,  -1397.8900,   -6072.0700 },
            {   8418.9400,  -4780.7700,   5155.6700,   31127.3900 },
            { -24314.2100,  17137.7400,  -9844.3500,  -96293.0500 },
            {  42002.5700, -36618.8100,   9136.4000,  181856.7500 },
            { -41592.9000,  44894.0600,  -3272.6200, -205690.4300 },
            {  21859.0000, -29030.2400,      0.0000,  128170.2000 },
            {  -4838.6000,   7671.2200,      0.0000,  -33744.6000 }
        };

        const double polynomialDHInput
            [NumberOrders][NumberDHComponents] =
        {
            {      2.9480,      1.1100,     14.1900 },
            {    -24.5300,      2.8940,   -148.2400 },
            {    249.6900,    -76.7650,    847.8000 },
            {   -754.8500,   1565.3500,  -2318.5800 },
            {  -1187.7100, -11336.1900,   3168.3500 },
            {  16370.7500,  44270.1500,  -1590.2700 },
            { -48811.4100, -97014.1100,      0.0000 },
            {  68220.8700, 118879.2600,      0.0000 },
            { -46688.0000, -76209.8200,      0.0000 },
            {  12622.2500,  19923.2800,      0.0000 }
        };

        for (int order = 0;
            order < NumberOrders;
            ++order)
        {
            for (int component = 0;
                component < NumberLComponents;
                ++component)
            {
                polynomialL_[
                    order * NumberLComponents +
                        component] =
                    polynomialLInput[order][component];
            }

            for (int component = 0;
                component < NumberDHComponents;
                ++component)
            {
                polynomialDH_[
                    order * NumberDHComponents +
                        component] =
                    polynomialDHInput[order][component];
            }
        }
    }

private:
    double polynomialL_[
        NumberOrders * NumberLComponents];

    double polynomialDH_[
        NumberOrders * NumberDHComponents];
};


// ============================================================
// Device-side coefficient owner
//
// This follows the same idea as GaussLaguerreDeviceTable.
// It uploads one shared copy and frees it automatically.
// ============================================================
class InfiniteDepthPolynominalDeviceTable
{
public:
    InfiniteDepthPolynominalDeviceTable() = default;

    explicit InfiniteDepthPolynominalDeviceTable(
        const InfiniteDepthPolynominalHostTable& hostTable)
    {
        Upload(hostTable);
    }

    InfiniteDepthPolynominalDeviceTable(
        const InfiniteDepthPolynominalDeviceTable&) = delete;

    InfiniteDepthPolynominalDeviceTable& operator=(
        const InfiniteDepthPolynominalDeviceTable&) = delete;

    InfiniteDepthPolynominalDeviceTable(
        InfiniteDepthPolynominalDeviceTable&& other) noexcept
    {
        MoveFrom(other);
    }

    InfiniteDepthPolynominalDeviceTable& operator=(
        InfiniteDepthPolynominalDeviceTable&& other) noexcept
    {
        if (this != &other)
        {
            Release();
            MoveFrom(other);
        }

        return *this;
    }

    ~InfiniteDepthPolynominalDeviceTable()
    {
        Release();
    }

    void Upload(
        const InfiniteDepthPolynominalHostTable& hostTable)
    {
        Release();

        const std::size_t bytesL =
            static_cast<std::size_t>(
                InfiniteDepthPolynominalHostTable::
                NumberOrders *
                InfiniteDepthPolynominalHostTable::
                NumberLComponents) *
            sizeof(double);

        const std::size_t bytesDH =
            static_cast<std::size_t>(
                InfiniteDepthPolynominalHostTable::
                NumberOrders *
                InfiniteDepthPolynominalHostTable::
                NumberDHComponents) *
            sizeof(double);

        CheckCuda(cudaMalloc(
            reinterpret_cast<void**>(
                &devicePolynomialL_),
            bytesL));

        try
        {
            CheckCuda(cudaMalloc(
                reinterpret_cast<void**>(
                    &devicePolynomialDH_),
                bytesDH));

            CheckCuda(cudaMemcpy(
                devicePolynomialL_,
                hostTable.PolynomialL(),
                bytesL,
                cudaMemcpyHostToDevice));

            CheckCuda(cudaMemcpy(
                devicePolynomialDH_,
                hostTable.PolynomialDH(),
                bytesDH,
                cudaMemcpyHostToDevice));
        }
        catch (...)
        {
            Release();
            throw;
        }
    }

    InfiniteDepthPolynominalView View() const noexcept
    {
        return InfiniteDepthPolynominalView(
            devicePolynomialL_,
            devicePolynomialDH_);
    }

    void Release() noexcept
    {
        if (devicePolynomialL_ != nullptr)
        {
            cudaFree(devicePolynomialL_);
            devicePolynomialL_ = nullptr;
        }

        if (devicePolynomialDH_ != nullptr)
        {
            cudaFree(devicePolynomialDH_);
            devicePolynomialDH_ = nullptr;
        }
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
        InfiniteDepthPolynominalDeviceTable& other) noexcept
    {
        devicePolynomialL_ =
            other.devicePolynomialL_;

        devicePolynomialDH_ =
            other.devicePolynomialDH_;

        other.devicePolynomialL_ = nullptr;
        other.devicePolynomialDH_ = nullptr;
    }

private:
    double* devicePolynomialL_ = nullptr;
    double* devicePolynomialDH_ = nullptr;
};


// ============================================================
// Lightweight polynomial evaluator
//
// This is stored by InfiniteGreenFunctionGlobal. It owns no
// memory and contains only the two pointers in the view.
// ============================================================
class InfiniteDepthPolynominal
{
public:
    static const int NumberOrders =
        InfiniteDepthPolynominalHostTable::NumberOrders;

    static const int NumberLComponents =
        InfiniteDepthPolynominalHostTable::NumberLComponents;

    static const int NumberDHComponents =
        InfiniteDepthPolynominalHostTable::NumberDHComponents;

    __host__ __device__ __forceinline__
        InfiniteDepthPolynominal()
        : view_()
    {
    }

    __host__ __device__ __forceinline__
        explicit InfiniteDepthPolynominal(
            const InfiniteDepthPolynominalView view)
        : view_(view)
    {
    }

    __host__ __device__ __forceinline__
        void SetView(
            const InfiniteDepthPolynominalView view)
    {
        view_ = view;
    }

    __host__ __device__ __forceinline__
        bool IsValid() const
    {
        return view_.IsValid();
    }

    __host__ __device__ __forceinline__
        void CalculateFunction(
            const double parameterRou,
            double* __restrict__ resultsL,
            double* __restrict__ resultsDH) const
    {
#pragma unroll
        for (int component = 0;
            component < NumberLComponents;
            ++component)
        {
            resultsL[component] = 0.0;
        }

#pragma unroll
        for (int component = 0;
            component < NumberDHComponents;
            ++component)
        {
            resultsDH[component] = 0.0;
        }

        double rouPower = 1.0;

#pragma unroll
        for (int order = 0;
            order < NumberOrders;
            ++order)
        {
#pragma unroll
            for (int component = 0;
                component < NumberLComponents;
                ++component)
            {
                resultsL[component] +=
                    view_.polynomialL[
                        order * NumberLComponents +
                            component] *
                    rouPower;
            }

#pragma unroll
            for (int component = 0;
                component < NumberDHComponents;
                ++component)
            {
                resultsDH[component] +=
                    view_.polynomialDH[
                        order * NumberDHComponents +
                            component] *
                    rouPower;
            }

            rouPower *= parameterRou;
        }
    }


/*
    __host__ __device__ __forceinline__
        void CalculateFunction(
            const double rho,
            double* __restrict__ resultsL,
            double* __restrict__ resultsDH) const
    {
        // Horner evaluation, identical polynomial meaning.

#pragma unroll
        for (int component = 0;
            component < NumberLComponents;
            ++component)
        {
            resultsL[component] =
                view_.polynomialL[
                    (NumberOrders - 1) *
                        NumberLComponents +
                        component];
        }

#pragma unroll
        for (int component = 0;
            component < NumberDHComponents;
            ++component)
        {
            resultsDH[component] =
                view_.polynomialDH[
                    (NumberOrders - 1) *
                        NumberDHComponents +
                        component];
        }

#pragma unroll
        for (int order = NumberOrders - 2;
            order >= 0;
            --order)
        {
#pragma unroll
            for (int component = 0;
                component < NumberLComponents;
                ++component)
            {
                resultsL[component] =
                    fma(
                        resultsL[component],
                        rho,
                        view_.polynomialL[
                            order *
                                NumberLComponents +
                                component]);
            }

#pragma unroll
            for (int component = 0;
                component < NumberDHComponents;
                ++component)
            {
                resultsDH[component] =
                    fma(
                        resultsDH[component],
                        rho,
                        view_.polynomialDH[
                            order *
                                NumberDHComponents +
                                component]);
            }
        }
    }
    */
private:
    InfiniteDepthPolynominalView view_;
};

#endif


 