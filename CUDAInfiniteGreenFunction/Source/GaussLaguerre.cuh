#ifndef GaussGLA_CUH
#define GaussGLA_CUH

#include "GaussBasic.cuh"
#include"ProgramConstant.cuh"
#include <math.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

// Host-side builder and owner of Gauss-Laguerre nodes and weights.
//
// Root generation is deliberately host-only. It must never run independently
// in every GPU thread.
class GaussLaguerreHostTable
{
public:
    explicit GaussLaguerreHostTable(const int numberSeeds = 100)
    {
        Build(numberSeeds);
    }

    void Build(const int numberSeeds)
    {
        if (numberSeeds <= 0)
        {
            throw std::invalid_argument(
                "GaussLaguerreHostTable: numberSeeds must be positive.");
        }

        seeds_.assign(numberSeeds, 0.0);
        weights_.assign(numberSeeds, 0.0);

        double z = 0.0;

        for (int i = 1; i <= numberSeeds; ++i)
        {
            if (i == 1)
            {
                z = 3.0 / (1.0 + 2.4 * numberSeeds);
            }
            else if (i == 2)
            {
                z = seeds_[0] + 15.0 / (1.0 + 2.5 * numberSeeds);
            }
            else
            {
                const double ai = static_cast<double>(i - 2);
                z = seeds_[i - 2]
                    + ((1.0 + 2.55 * ai) / (1.9 * ai))
                    * (seeds_[i - 2] - seeds_[i - 3]);
            }

            bool converged = false;

            for (int iteration = 0;
                iteration < ProgramConstantModule::maxIteration;
                ++iteration)
            {
                double ln = 0.0;
                double lnMinus1 = 0.0;
                EvaluateLaguerrePair(numberSeeds, z, ln, lnMinus1);

                const double derivative =
                    numberSeeds * (ln - lnMinus1) / z;

                const double oldZ = z;
                z -= ln / derivative;

                if (std::abs(z - oldZ)
                    < ProgramConstantModule::globalTolerance)
                {
                    converged = true;
                    break;
                }
            }

            if (!converged)
            {
                throw std::runtime_error(
                    "GaussLaguerreHostTable: Newton iteration did not converge.");
            }

            const double lnPlus1 = LaguerrePolynomial(numberSeeds + 1, z);
            const double denominator =
                (numberSeeds + 1.0) * (numberSeeds + 1.0)
                * lnPlus1 * lnPlus1;

            seeds_[i - 1] = z;
            weights_[i - 1] = z / denominator;
        }
    }

    int Count() const noexcept
    {
        return static_cast<int>(seeds_.size());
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
        return GaussView(Seeds(), Weights(), Count());
    }

private:
    static double LaguerrePolynomial(const int n, const double x)
    {
        if (n == 0) return 1.0;
        if (n == 1) return 1.0 - x;

        double previous = 1.0;
        double current = 1.0 - x;

        for (int k = 2; k <= n; ++k)
        {
            const double next =
                ((2.0 * k - 1.0 - x) * current
                    - (k - 1.0) * previous)
                / static_cast<double>(k);

            previous = current;
            current = next;
        }

        return current;
    }

    static void EvaluateLaguerrePair(const int n,
        const double x,
        double& ln,
        double& lnMinus1)
    {
        if (n == 0)
        {
            ln = 1.0;
            lnMinus1 = 0.0;
            return;
        }

        if (n == 1)
        {
            ln = 1.0 - x;
            lnMinus1 = 1.0;
            return;
        }

        double previous = 1.0;
        double current = 1.0 - x;

        for (int k = 2; k <= n; ++k)
        {
            const double next =
                ((2.0 * k - 1.0 - x) * current
                    - (k - 1.0) * previous)
                / static_cast<double>(k);

            previous = current;
            current = next;
        }

        ln = current;
        lnMinus1 = previous;
    }

    std::vector<double> seeds_;
    std::vector<double> weights_;
};


// RAII owner for one shared copy of the quadrature table on the GPU.
//
// Create one instance on the host, upload once, and pass View() to all kernels.
class GaussLaguerreDeviceTable
{
public:
    GaussLaguerreDeviceTable() = default;

    explicit GaussLaguerreDeviceTable(  const GaussLaguerreHostTable& hostTable)
    {
        Upload(hostTable);
    }

    GaussLaguerreDeviceTable(const GaussLaguerreDeviceTable&) = delete;
    GaussLaguerreDeviceTable& operator=( const GaussLaguerreDeviceTable&) = delete;

    GaussLaguerreDeviceTable(GaussLaguerreDeviceTable&& other) noexcept
    {
        MoveFrom(other);
    }

    GaussLaguerreDeviceTable& operator=(  GaussLaguerreDeviceTable&& other) noexcept
    {
        if (this != &other)
        {
            Release();
            MoveFrom(other);
        }
        return *this;
    }

    ~GaussLaguerreDeviceTable()
    {
        Release();
    }

    void Upload(const GaussLaguerreHostTable& hostTable)
    {
        Release();

        count_ = hostTable.Count();
        const std::size_t bytes =
            static_cast<std::size_t>(count_) * sizeof(double);

        CheckCuda(cudaMalloc(
            reinterpret_cast<void**>(&deviceSeeds_), bytes));
        CheckCuda(cudaMalloc(
            reinterpret_cast<void**>(&deviceWeights_), bytes));

        CheckCuda(cudaMemcpy(  deviceSeeds_, hostTable.Seeds(), bytes, cudaMemcpyHostToDevice));

        CheckCuda(cudaMemcpy( deviceWeights_, hostTable.Weights(), bytes,cudaMemcpyHostToDevice));
    }

    GaussView View() const noexcept
    {
        return GaussView(deviceSeeds_, deviceWeights_, count_);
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
    static void CheckCuda(const cudaError_t error)
    {
        if (error != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(error));
        }
    }

    void MoveFrom(GaussLaguerreDeviceTable& other) noexcept
    {
        deviceSeeds_ = other.deviceSeeds_;
        deviceWeights_ = other.deviceWeights_;
        count_ = other.count_;

        other.deviceSeeds_ = nullptr;
        other.deviceWeights_ = nullptr;
        other.count_ = 0;
    }

    double* deviceSeeds_ = nullptr;
    double* deviceWeights_ = nullptr;
    int count_ = 0;
};

/*

class GaussLaguerre: public GaussBasic<2000>
{
public:

	__host__ __device__
		GaussLaguerre()
        :GaussBasic<2000>(100),
        seedWeightFlag(false)
	{
	};


	__host__ __device__
		GaussLaguerre(int numSeeds )
        :GaussBasic<2000>(numSeeds ),
         seedWeightFlag(false)
	{
		this->UpdateSeedInformaiton(numSeeds); 	
    };

	__host__ __device__
		~GaussLaguerre() {};


	__host__ __device__
		void UpdateSeedInformaiton(int  numberSeeds )
	{
		this->UpdateGauss(numberSeeds) ;
		this->CalcualteSeedsWeights();
	}
	__host__ __device__
		void CalcualteSeedsWeights()
	{
   
        double z = 0.0;

        for (int i = 1; i <= this->numSeeds; ++i)
        {
            // Initial guesses from Numerical Recipes style algorithm
            if (i == 1)
            {
                z = 3.0 / (1.0 + 2.4 * this->numSeeds);
            }
            else if (i == 2)
            {
                z = this->gauss[0].seed + 15.0 / (1.0 + 2.5 * this->numSeeds);
            }
            else
            {
                double ai = static_cast<double>(i - 2);
                z = this->gauss[i - 2].seed
                    + ((1.0 + 2.55 * ai) / (1.9 * ai))
                    * (this->gauss[i - 2].seed - this->gauss[i - 3].seed);
            }

            // Newton iteration
            for (int iter = 0; iter < ProgramConstantModule::maxIteration; ++iter)
            {
                double Ln = LaguerrePolynomial(this->numSeeds, z);
                double Lnm1 = LaguerrePolynomial(this->numSeeds - 1, z);

                // L'_n(x) = n * (L_n(x) - L_{n-1}(x)) / x
                double dLn = this->numSeeds * (Ln - Lnm1) / z;

                double zOld = z;
                z = zOld - Ln / dLn;

                if (abs(z - zOld) < ProgramConstantModule::globalTolerance)
                    break;
            }

            double Lnp1 = LaguerrePolynomial(this->numSeeds + 1, z);

             this->gauss[i - 1].seed = z;
             this->gauss[i - 1].weight =
                z / ((this->numSeeds + 1.0) * (this->numSeeds + 1.0) * Lnp1 * Lnp1);
        }

	 }
 
 
private:
    __host__ __device__
    double LaguerrePolynomial(int n, double x)
    {
        if (n == 0) return 1.0;
        if (n == 1) return 1.0 - x;

        double L0 = 1.0;
        double L1 = 1.0 - x;
        double Lk = 0.0;

        for (int k = 2; k <= n; ++k)
        {
            Lk = ((2.0 * k - 1.0 - x) * L1 - (k - 1.0) * L0) / k;
            L0 = L1;
            L1 = Lk;
        }

        return L1;
    }
    
    int seedWeightFlag;

};


*/


#endif

