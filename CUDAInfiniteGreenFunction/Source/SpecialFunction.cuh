#ifndef SpecialFunction_CUH
#define SpecialFunction_CUH

#include"ProgramConstant.cuh"
#include <math.h>
#include <cuComplex.h>
#include <cuda_runtime.h>


namespace SpecialFunctionGPU
{
  
    static constexpr int newtonIterationNumber = 150;
    static constexpr double EpsError = 1.0e-20;
    static constexpr double epsErrorNewton = 1.0e-15;
    static constexpr double gammaConstant = 0.57721566490153286060651209008240;
    static constexpr double pIConstant = 3.141592653589793238462643383279502884;
    static constexpr double epsError =  1.0e-20;

    // =====================================================
    // Bessel J0
    // =====================================================
    __host__ __device__ __forceinline__
        double BesselJ0(double x) noexcept
    {
        double yy, y2, f0, theta0;

        if (x <= 3.0)
        {
            yy = (x / 3.0) * (x / 3.0);

            return 0.999999999
                + (-2.249999879
                    + (1.265623060
                        + (-0.316394552
                            + (0.044460948
                                + (-0.003954479
                                    + 0.000212950 * yy) * yy) * yy) * yy) * yy) * yy;
        }
        else
        {
            yy = 3.0 / x;
            y2 = yy * yy;

            f0 = 0.79788454
                + (-0.00553897
                    + (0.00099336
                        + (-0.00044346
                            + (0.00020445
                                - 0.00004959 * y2) * y2) * y2) * y2) * y2;

            theta0 = x - 0.25 * pIConstant
                + (-0.04166592
                    + (0.00239399
                        + (-0.00073984
                            + (0.00031099
                                - 0.00007605 * y2) * y2) * y2) * y2) * yy;

            return f0 * cos(theta0) / sqrt(x);
        }
    }

    // =====================================================
    // Bessel J1
    // =====================================================
    __host__ __device__ __forceinline__
        double BesselJ1(double x) noexcept
    {
        double yy, y2, f1, theta1;

        if (x <= 3.0)
        {
            
            yy = x / 3.0;
            y2 = yy * yy;

            double val = 0.500000000
                + (-0.562499992
                    + (0.210937377
                        + (-0.039550040
                            + (0.004447331
                                + (-0.000330547
                                    + 0.000015525 * y2) * y2) * y2) * y2) * y2) * y2;

            return val * x;
        }
        else
        {
            yy = 3.0 / x;
            y2 = yy * yy;

            f1 = 0.79788459
                + (0.01662008
                    + (-0.00187002
                        + (0.00068519
                            + (-0.00029440
                                + 0.00006952 * y2) * y2) * y2) * y2) * y2;

            theta1 = x - 0.75 * pIConstant
                + (0.12499895
                    + (-0.00605240
                        + (0.00135825
                            + (-0.00049616
                                + 0.00011531 * y2) * y2) * y2) * y2) * yy;

            return f1 * cos(theta1) / sqrt(x);
        }
    }

    // =====================================================
    // Bessel Y0
    // =====================================================
    __host__ __device__ __forceinline__
        double BesselY0(double x) noexcept
    {
        if (x <= 3.0)
        {
            double j0 = BesselJ0(x);
            double y = x / 3.0;
            double y2 = y * y;
            double y4 = y2 * y2;
            double y8 = y4 * y4;
            double y10 = y8 * y2;
            double y12 = y10 * y2;


            return (2.0 / pIConstant) * log(x / 2.0) * j0
                + 0.367466907
                + 0.605593797 * y2
                - 0.743505078 * y2 * y2
                + 0.253005481 * y2 * y2 * y2
                - 0.042619616 * y8
                + 0.004285691 * y10
                - 0.000250716 * y12;
        }
        else
        {
            double y = 3.0 / x;
            double y2 = y * y;
            double y4 = y2 * y2;
            double y6 = y4 * y2;
            double y8 = y4 * y4;
            double y10 = y8 * y2;
    


            double f0 = 0.79788454
                - 0.00553897 * y2
                + 0.00099336 * y4
                - 0.00044346 * y6
                + 0.00020445 * y8
                - 0.00004959 * y10;


            double y3 = y2 * y;
            double y5 = y2 * y3;

            double y7 = y5 * y2;
            double y9 = y7 * y2;
         

            double theta0 = x - 0.25 * pIConstant
                - 0.04166592 * y
                + 0.00239399 * y3
                - 0.00073984 * y5
                + 0.00031099 * y7
                - 0.00007605 * y9;

            return f0 * sin(theta0) / sqrt(x);
        }
    }

    // =====================================================
    // Bessel Y1
    // =====================================================
    __host__ __device__ __forceinline__
        double BesselY1(double x) noexcept
    {
        if (x <= 3.0)
        {
            double j1 = BesselJ1(x);
            double y = x / 3.0;
            double y2 = y * y;

            double y3 = y2*y;
            double y5= y2 * y3;
            double y7 = y5 * y2;
            double y9 = y7 * y2;
            double y11 = y9 * y2;


            return (2.0 / pIConstant) * (log(x / 2.0) * j1 - 1.0 / x)
                + 0.07373571 * y
                + 0.72276433 * y3
                - 0.43885620 * y5
                + 0.10418264 * y7
                - 0.01340825 * y9
                + 0.00094249 * y11;
        }
        else
        {
            double y = 3.0 / x;

            double y2 = y * y;
            double y3 = y2 * y;
            double y4 = y2 * y2;
            double y5 = y2 * y3;
            double y6 = y4 * y2;
            double y7 = y5 * y2;
            double y8 = y6 * y2;
            double y9 = y7 * y2;
            double y10= y8 * y2;
       



            double f1 = 0.79788459
                + 0.01662008 * y2
                - 0.00187002 * y4
                + 0.00068519 * y6
                - 0.00029440 * y8
                + 0.00006952 * y10;

            double theta1 = x - 3.0 * pIConstant / 4.0
                + 0.12499895 * y
                - 0.00605240 * y3
                + 0.00135825 * y5
                - 0.00049616 * y7
                + 0.00011531 * y9;

            return f1 * sin(theta1) / sqrt(x);
        }
    }

    // =====================================================
    // Struve H0
    // =====================================================
    __host__ __device__ __forceinline__
        double StruveH0(double x) noexcept
    {
        if (x <= 3.0)
        {
            double yy = (x / 3.0) * (x / 3.0);

            double val = 1.909859164
                + (-1.909855001
                    + (0.687514637
                        + (-0.126164557
                            + (0.013828813
                                - 0.000876918 * yy) * yy) * yy) * yy) * yy;

            return val * (x / 3.0);
        }
        else
        {
            double yy = (3.0 / x) * (3.0 / x);

            double a0 = 0.99999906;
            double a1 = 4.77228920;
            double a2 = 3.85542044;
            double a3 = 0.32303607;

            double b1 = 4.88331068;
            double b2 = 4.28957333;
            double b3 = 0.52120508;

            double c1 = 2.0 * (a0 + (a1 + (a2 + a3 * yy) * yy) * yy);
            double c2 = pIConstant * x * (1.0 + (b1 + (b2 + b3 * yy) * yy) * yy);

            return BesselY0(x) + c1 / c2;
        }
    }

    // =====================================================
    // Struve H1
    // =====================================================
    __host__ __device__ __forceinline__
        double StruveH1(double x) noexcept
    {
        if (x <= 3.0)
        {
            double yy = (x / 3.0) * (x / 3.0);

            return (1.909859286
                + (-1.145914713
                    + (0.294656958
                        + (-0.042070508
                            + (0.003785727
                                - 0.000207183 * yy) * yy) * yy) * yy) * yy) * yy;
        }
        else
        {
            double yy = (3.0 / x) * (3.0 / x);

            double a0 = 1.00000004;
            double a1 = 3.92205313;
            double a2 = 2.64893033;
            double a3 = 0.27450895;

            double b1 = 3.81095112;
            double b2 = 2.26216956;
            double b3 = 0.10885141;

            double c1 = 2.0 * (a0 + (a1 + (a2 + a3 * yy) * yy) * yy);
            double c2 = pIConstant * (1.0 + (b1 + (b2 + b3 * yy) * yy) * yy);

            return BesselY1(x) + c1 / c2;
        }
    }


    __host__ __device__ __forceinline__
        double ExponentIntegralE0Modify(double x) noexcept
    {
        if (x <= 0.0)
        {
            return 0.0;   // GPU cannot use PAUSE/write safely
        }

        double xInv = 1.0 / x;
        double sum, term, add;

        if (x <= 40.0)
        {
            sum = 0.0;
            term = x;

            for (int kk = 1; kk <= newtonIterationNumber; kk++)
            {
                double kkReal = (double)kk;
                double kkRealP1 = kkReal + 1.0;

                add = term / kkReal;
                sum += add;

                if (fabs(add) < epsError * fabs(sum + 1.0))
                    break;

                term = term * x / kkRealP1;
            }

            double output = gammaConstant + log(x) + sum;
            output = exp(-x) * output;

            return output;
        }
        else
        {
            term = 1.0;
            sum = 1.0;

            for (int kk = 0; kk <= 200; kk++)
            {
                term = term * (double)(kk + 1) * xInv;
                sum += term;

                if (fabs(term) <= epsError * fabs(sum))
                    break;

                if ((double)(kk + 2) > x)
                    break;
            }

            return xInv * sum;
        }
    }

    __host__ __device__ __forceinline__
        void DispersionSolution(int nrt,
            double angularFrequency,
            double waterDepth,
            double* waveNumber) noexcept
    {
        double nonDimensionRight =
            angularFrequency * angularFrequency /
            ProgramConstantModule::gravityConstant;

        double kBar;
        double tempValue;

        if (nonDimensionRight > 0.0 && nonDimensionRight <= 2.0)
        {
            kBar = sqrt(nonDimensionRight) *
                (0.9994
                    + 0.1701 * nonDimensionRight
                    + 0.0305 * nonDimensionRight * nonDimensionRight);
        }
        else
        {
            tempValue = nonDimensionRight * exp(-2.0 * nonDimensionRight);
            kBar = nonDimensionRight + 2.0 * tempValue - 6.0 * tempValue * tempValue;
        }

        double deltaKBar = 1.0;
        int count = 0;

        while (fabs(deltaKBar) > epsErrorNewton)
        {
            double tanhTemp = tanh(kBar * waterDepth);
            double tanhSquareTemp = tanhTemp * tanhTemp;

            double fDerivative =
                tanhTemp + kBar * waterDepth * (1.0 - tanhSquareTemp);

            double fFunction =
                kBar * tanhTemp - nonDimensionRight;

            deltaKBar = fFunction / fDerivative;
            kBar = kBar - deltaKBar;

            count++;

            if (count >= newtonIterationNumber)
                break;
        }

        waveNumber[0] = kBar;

        double waterDepthInverse = 1.0 / waterDepth;

        for (int rootIndex = 1; rootIndex <= nrt - 1; rootIndex++)
        {
            double iiReal = (double)rootIndex;

            double aCoeffBar =
                ((iiReal - 0.5) * pIConstant
                    + epsErrorNewton) * waterDepthInverse;

            double bCoeffBar =
                (iiReal * pIConstant
                    - epsErrorNewton) * waterDepthInverse;

            double fA =
                aCoeffBar * tan(aCoeffBar * waterDepth)
                + nonDimensionRight;

            double fB =
                bCoeffBar * tan(bCoeffBar * waterDepth)
                + nonDimensionRight;

            kBar = 0.5 * (aCoeffBar + bCoeffBar);

            double fFunction =
                kBar * tan(kBar * waterDepth)
                + nonDimensionRight;

            double kBarNext = kBar;

            for (int ii = 1; ii <= newtonIterationNumber; ii++)
            {
                if (fabs(bCoeffBar - aCoeffBar)
                    <= epsErrorNewton * fmax(1.0, fabs(kBar)))
                {
                    break;
                }

                double tanTemp = tan(kBar * waterDepth);
                double tanSquareTemp = tanTemp * tanTemp;

                double fDerivative =
                    tanTemp + kBar * waterDepth * (1.0 + tanSquareTemp);

                deltaKBar = fFunction / fDerivative;
                kBarNext = kBar - deltaKBar;

                if (kBarNext <= aCoeffBar || kBarNext >= bCoeffBar)
                {
                    kBarNext = 0.5 * (aCoeffBar + bCoeffBar);
                }

                fFunction =
                    kBarNext * tan(kBarNext * waterDepth)
                    + nonDimensionRight;

                if (fFunction * fA <= 0.0)
                {
                    bCoeffBar = kBarNext;
                    fB = fFunction;
                }
                else
                {
                    aCoeffBar = kBarNext;
                    fA = fFunction;
                }

                kBar = kBarNext;

                if (fabs(fFunction)
                    <= 10.0 * epsErrorNewton *
                    fmax(1.0, fabs(nonDimensionRight)))
                {
                    break;
                }
            }

            waveNumber[rootIndex] = kBarNext;
        }
    }
};

#endif