#ifndef InfinityDepthGaussLegendreAdaptive_CUH
#define InfinityDepthGaussLegendreAdaptive_CUH


#include"SpecialFunction.cuh" 
#include"ProgramConstant.cuh"
#include <math.h>
#include"GaussLegendre.cuh"
 

struct IntegralPair
{
	double i1;
	double i3;
};

struct AdaptiveIntervalPair
{
	double left;
	double right;

	double wholeI1;
	double wholeI3;

	double tolerance;
	int level;
};

class InfinityDepthRegularGaussLegendreAdaptive
{
public:
	__host__ __device__ __inline__
		InfinityDepthRegularGaussLegendreAdaptive()
		:gaussGle()
	{
	};

	__host__ __device__ __forceinline__
		explicit InfinityDepthRegularGaussLegendreAdaptive(const GaussView quadrature)
		: gaussGle(quadrature)
	{
	}


	__host__ __device__ __forceinline__
		void SetQuadrature(const GaussView quadrature)
	{
		gaussGle = quadrature;
	}

	__host__ __device__ __forceinline__
		void  CalculateInfinityGFHVNondimension(const double hRadius, const double vertical,
			cuDoubleComplex* __restrict__ greenHRV1st,
			cuDoubleComplex* __restrict__ greenHRV2nd = nullptr)
	{
		double greenHRV1stReal[3], greenHRV2ndReal[3];
		double greenHRV1stImag[3], greenHRV2ndImag[3];
		this->CalculateHRVNonDimensionRealModify(hRadius, vertical, greenHRV1stReal, greenHRV2ndReal);
		this->CalculateHRVNonDimensionImaginary(hRadius, vertical, greenHRV1stImag, greenHRV2ndImag);

		for (int i = 0; i < 3; ++i)
		{
			greenHRV1st[i].x = greenHRV1stReal[i];
			greenHRV1st[i].y = greenHRV1stImag[i];
		}

		if (greenHRV2nd)
		{
			for (int i = 0; i < 3; ++i)
			{
				greenHRV2nd[i].x = greenHRV2ndReal[i];
				greenHRV2nd[i].y = greenHRV2ndImag[i];
			}

		}



	}


private:


	__host__ __device__ __inline__
		void UpdateInformationInfinity(const double waveNumberInput, const double fieldPosition[3], const double sourcePosition[3])
	{
		double dx = fieldPosition[0] - sourcePosition[0];
		double dy = fieldPosition[1] - sourcePosition[1];
		double dz = fieldPosition[2] - sourcePosition[2];

		double verticalDistance = fieldPosition[2] + sourcePosition[2];
		double horizontalDistance = sqrt(dx * dx + dy * dy);

		double radiusDistance = sqrt(horizontalDistance * horizontalDistance + dz * dz);

		// nondimensiolize the data---------------------------//
		// nondimensiolize the data---------------------------//
		const double waveNumber = waveNumberInput;
		const double verticalDistanceV = verticalDistance * waveNumber;   //  ******************  - (z_bar + zita_bar )------------------//
		const double horizontalDistanceR = horizontalDistance * waveNumber;
		const double distanceRealPoint = radiusDistance * waveNumber;
		const double distanceImagePoint = sqrt(horizontalDistance * horizontalDistance + verticalDistance * verticalDistance) * waveNumber;
		double xDirection = 0.0;
		double yDirection = 0.0;

		if (horizontalDistance > ProgramConstantModule::globalTolerance)
		{
			xDirection = dx / horizontalDistance;
			yDirection = dy / horizontalDistance;
		}



	}

	__host__ __device__ __inline__
		void  CalculateHRVNonDimensionImaginary(const double hRadius, const double vertical, double* greenHRV1st, double* greenHRV2nd = nullptr)
	{

		const double k0Bar = 1.0;
		const double k0BarSquare = k0Bar * k0Bar;
		const double k0BarY = -k0Bar * vertical;

		double commonTerm = 2.0 * exp(k0BarY) * ProgramConstantModule::pIConstant;

		double k0R = k0Bar * hRadius;

		const double j0 = SpecialFunctionGPU::BesselJ0(k0R);
		const double j1 = SpecialFunctionGPU::BesselJ1(k0R);

		greenHRV1st[0] = commonTerm * j0;
		greenHRV1st[1] = -k0Bar * commonTerm * j1;
		greenHRV1st[2] = -k0Bar * commonTerm * j0;


		if (greenHRV2nd)
		{
			double k0RInverse = 1.0 / k0R;

			greenHRV2nd[0] = -k0BarSquare * commonTerm * (j0 - k0RInverse * j1);
			greenHRV2nd[1] = k0BarSquare * commonTerm * j1;
			greenHRV2nd[2] = k0BarSquare * commonTerm * j0;
		}


	}


	__host__ __device__ __inline__
		void  CalculateHRVNonDimensionRealModify(const double hRadius, const double vertical, double* greenHRV1st, double* greenHRV2nd = nullptr)
	{
		const double aValue = 0.0;
		const double bValue = vertical;

		const double xBar = hRadius;
		const double yBar = vertical;
		const  double   dBar = sqrt(xBar * xBar + yBar * yBar);
		const  double   dBarInverse = 1.0 / dBar;

		double dBarCubeInverse = dBarInverse * dBarInverse * dBarInverse;



		const double y0 = SpecialFunctionGPU::BesselY0(hRadius);
		const double y1 = SpecialFunctionGPU::BesselY1(hRadius);

		const double h0 = SpecialFunctionGPU::StruveH0(hRadius);
		const double  h1 = SpecialFunctionGPU::StruveH1(hRadius);

		double commTerm = exp(-yBar);
		const double pi = ProgramConstantModule::pIConstant;
		const double twoOverPi = 2.0 / pi;

 

		const double tol = 1.0e-8;

		double integralI1 = 0.0, integralI3 = 0.0;

		if (abs(yBar) > 1.0e-6)		 //----------------------For Y is smaller than tolerance, it is zero-----------------//
		{
			const IntegralPair adaptiveIntegral = 	AdaptiveGaussLegendreIntegrationPair( aValue, bValue, xBar, yBar, tol);
			integralI1 = adaptiveIntegral.i1;
			integralI3 = adaptiveIntegral.i3;
 
		}



		const double greenInd0 = -pi * commTerm * (h0 + y0) - integralI1; // F(X,Y)-----------------//
		const double greenInd1 = -pi * commTerm * (twoOverPi - h1 - y1) + xBar * integralI3;// DF(X,Y)/DX----------------//
		const double xBarInverse = 1.0 / xBar;



		greenHRV1st[0] = greenInd0;
		greenHRV1st[1] = greenInd1;
		greenHRV1st[2] = -2.0 / dBar - greenInd0;

		if (greenHRV2nd)
		{
			greenHRV2nd[0] = -2.0 * yBar * dBarCubeInverse - 2.0 * dBarInverse - greenInd0 - greenInd1 * xBarInverse;
			greenHRV2nd[1] = 2.0 * xBar * dBarCubeInverse - 4.0 * xBarInverse * (1.0 - yBar * dBarInverse) + greenInd1;
			greenHRV2nd[2] = 2.0 * yBar * dBarCubeInverse + 2.0 * dBarInverse + greenInd0;
		}

 

	}


	__host__ __device__ __forceinline__
		IntegralPair GaussLegendreIntegrationPair(const double aValue,const double bValue,const double xBar,const double yBar) const
	{
		const double scalar = 0.5 * (bValue - aValue);

		const double center = 0.5 * (bValue + aValue);

		const double xBarSquared = xBar * xBar;

		double integralI1 = 0.0;
		double integralI3 = 0.0;

		const int numberSeeds =
			gaussGle.count;

		for (int i = 0;i < numberSeeds;	++i)
		{
			const double kInput =center +scalar * gaussGle.seeds[i];

			const double exponential =exp(kInput - yBar);

			const double inverseDistance =1.0 /sqrt(xBarSquared +kInput * kInput);

			const double weightedTerm =gaussGle.weights[i] *exponential *inverseDistance;

			integralI1 +=weightedTerm;

			integralI3 +=weightedTerm *inverseDistance *inverseDistance;
		}

		const double integrationScale =	2.0 * scalar;

		return
		{
			integrationScale * integralI1,	integrationScale * integralI3
		};
	}
	__host__ __device__
		IntegralPair AdaptiveGaussLegendreIntegrationPair(
			const double aValue,
			const double bValue,
			const double xBar,
			const double yBar,
			const double tolerance) const
	{
		constexpr int maxStack = 32;
		constexpr int maxLevel = 15;

		AdaptiveIntervalPair stack[maxStack];

		int top = 0;

		IntegralPair finalIntegral
		{
			0.0,
			0.0
		};

		const IntegralPair initial = GaussLegendreIntegrationPair( aValue, bValue, xBar,yBar);

		stack[top++] ={ aValue, bValue, initial.i1,initial.i3,tolerance,0};

		while (top > 0)
		{
			const AdaptiveIntervalPair current = stack[--top];

			const double middle = 0.5 * (current.left + current.right);

			const IntegralPair leftIntegral = GaussLegendreIntegrationPair(current.left,middle,xBar,yBar);

			const IntegralPair rightIntegral = 	GaussLegendreIntegrationPair( middle,current.right,xBar,yBar);

			const double splitI1 =leftIntegral.i1 +rightIntegral.i1;

			const double splitI3 =leftIntegral.i3 +rightIntegral.i3;

			const double errorI1 =fabs(splitI1 -current.wholeI1);

			const double errorI3 =fabs(splitI3 -current.wholeI3);

			const double scaleI1 =fmax(1.0,fabs(splitI1));

			const double scaleI3 =fmax(1.0,fabs(splitI3));

			const bool i1Converged =errorI1 <=current.tolerance * scaleI1;

			const bool i3Converged =errorI3 <=current.tolerance * scaleI3;

			if ((i1Converged && i3Converged) ||
				current.level >= maxLevel)
			{
				finalIntegral.i1 +=
					splitI1;

				finalIntegral.i3 +=
					splitI3;

				continue;
			}

			if (top + 2 > maxStack)
			{
				finalIntegral.i1 +=splitI1;

				finalIntegral.i3 +=splitI3;

				continue;
			}

			const int nextLevel =	current.level + 1;

			const double childTolerance =0.5 * current.tolerance;

			stack[top++] =
			{
				middle,
				current.right,
				rightIntegral.i1,
				rightIntegral.i3,
				childTolerance,
				nextLevel
			};

			stack[top++] =
			{
				current.left,
				middle,
				leftIntegral.i1,
				leftIntegral.i3,
				childTolerance,
				nextLevel
			};
		}

		return finalIntegral;
	}

	/*
	__host__ __device__
		double AdaptiveGaussLegendreIntegrationI1Type(
			const double aValue,
			const double bValue,
			const double xBar,
			const double yBar,
			const double tolerance) const
	{
		constexpr int maxStack = 32;
		constexpr int maxLevel = 15;

		AdaptiveIntervalI1 stack[maxStack];

		int top = 0;

		double finalIntegral = 0.0;

		// Calculate the original full-interval integral once.
		const double initialIntegral =
			GaussLegendreIntgrationI1Type(
				aValue,
				bValue,
				xBar,
				yBar);

		stack[top++] =
		{
			aValue,
			bValue,
			initialIntegral,
			tolerance,
			0
		};

		while (top > 0)
		{
			const AdaptiveIntervalI1 current =
				stack[--top];

			const double left =
				current.left;

			const double right =
				current.right;

			const double middle =
				0.5 * (left + right);

			// The whole-interval result is reused from the stack.
			const double wholeIntegral =
				current.wholeIntegral;

			// Only calculate the two child intervals.
			const double leftIntegral =
				GaussLegendreIntgrationI1Type(
					left,
					middle,
					xBar,
					yBar);

			const double rightIntegral =
				GaussLegendreIntgrationI1Type(
					middle,
					right,
					xBar,
					yBar);

			const double splitIntegral =
				leftIntegral +
				rightIntegral;

			const double error =
				fabs(
					splitIntegral -
					wholeIntegral);

			if (error <= current.tolerance ||
				current.level >= maxLevel)
			{
				finalIntegral +=
					splitIntegral;

				continue;
			}

			const int nextLevel =
				current.level + 1;

			const double childTolerance =
				0.5 * current.tolerance;

			// Check whether two new intervals fit in the stack.
			if (top + 2 > maxStack)
			{
				// Stack capacity reached.
				// Accept the currently refined result.
				finalIntegral +=
					splitIntegral;

				continue;
			}

			// Push the right interval first because the stack is LIFO.
			stack[top++] =
			{
				middle,
				right,
				rightIntegral,
				childTolerance,
				nextLevel
			};

			// Push the left interval second so it is processed first.
			stack[top++] =
			{
				left,
				middle,
				leftIntegral,
				childTolerance,
				nextLevel
			};
		}

		return finalIntegral;
	}


	__host__ __device__
		double AdaptiveGaussLegendreIntegrationI3Type(
			const double aValue,
			const double bValue,
			const double xBar,
			const double yBar,
			const double tolerance) const
	{
		constexpr int maxStack = 128;
		constexpr int maxLevel = 20;

		AdaptiveIntervalI1 stack[maxStack];

		int top = 0;

		double finalIntegral = 0.0;

		// Calculate the original full-interval integral once.
		const double initialIntegral =
			GaussLegendreIntgrationI3Type(
				aValue,
				bValue,
				xBar,
				yBar);

		stack[top++] =
		{
			aValue,
			bValue,
			initialIntegral,
			tolerance,
			0
		};

		while (top > 0)
		{
			const AdaptiveIntervalI1 current =
				stack[--top];

			const double left =
				current.left;

			const double right =
				current.right;

			const double middle =
				0.5 * (left + right);

			// The whole-interval result is reused from the stack.
			const double wholeIntegral =
				current.wholeIntegral;

			// Only calculate the two child intervals.
			const double leftIntegral =
				GaussLegendreIntgrationI3Type(
					left,
					middle,
					xBar,
					yBar);

			const double rightIntegral =
				GaussLegendreIntgrationI3Type(
					middle,
					right,
					xBar,
					yBar);

			const double splitIntegral =
				leftIntegral +
				rightIntegral;

			const double error =
				fabs(
					splitIntegral -
					wholeIntegral);

			if (error <= current.tolerance ||
				current.level >= maxLevel)
			{
				finalIntegral +=
					splitIntegral;

				continue;
			}

			const int nextLevel =
				current.level + 1;

			const double childTolerance =
				0.5 * current.tolerance;

			// Check whether two new intervals fit in the stack.
			if (top + 2 > maxStack)
			{
				// Stack capacity reached.
				// Accept the currently refined result.
				finalIntegral +=
					splitIntegral;

				continue;
			}

			// Push the right interval first because the stack is LIFO.
			stack[top++] =
			{
				middle,
				right,
				rightIntegral,
				childTolerance,
				nextLevel
			};

			// Push the left interval second so it is processed first.
			stack[top++] =
			{
				left,
				middle,
				leftIntegral,
				childTolerance,
				nextLevel
			};
		}

		return finalIntegral;
	}

	__host__ __device__ __forceinline__
		double GaussLegendreIntgrationI1Type(
			const double aValue,
			const double bValue,
			const double xBar,
			const double yBar) const
	{
		const double scalar =
			0.5 * (bValue - aValue);

		const double center =
			0.5 * (bValue + aValue);

		const double xBarSquared =
			xBar * xBar;

		double integral = 0.0;

		const int numberSeeds =
			gaussGle.count;

		for (int i = 0;
			i < numberSeeds;
			++i)
		{
			const double kInput =
				center +
				scalar *
				gaussGle.seeds[i];

			const double exponential =
				exp(kInput - yBar);

			const double inverseDenominator =
				1.0 /
				sqrt(
					xBarSquared +
					kInput * kInput);

			integral +=
				gaussGle.weights[i] *
				exponential *
				inverseDenominator;
		}

		return
			2.0 *
			scalar *
			integral;
	}

	__host__ __device__ __forceinline__
		double GaussLegendreIntgrationI3Type(
			const double aValue,
			const double bValue,
			const double xBar,
			const double yBar) const
	{
		const double scalar =
			0.5 * (bValue - aValue);

		const double center =
			0.5 * (bValue + aValue);

		const double xBarSquared =
			xBar * xBar;

		double integral = 0.0;

		const int numberSeeds =
			gaussGle.count;

		for (int i = 0;
			i < numberSeeds;
			++i)
		{
			const double kInput =
				center +
				scalar *
				gaussGle.seeds[i];

			const double exponential =
				exp(kInput - yBar);

			const double inverseTerm = 1.0 / sqrt(xBarSquared + kInput * kInput);
			const double inverseDenominator = inverseTerm * inverseTerm * inverseTerm;

			integral += gaussGle.weights[i] * exponential * inverseDenominator;
		}

		return 2.0 * scalar * integral;
	}
*/

	/*
		__host__ __device__
		double  GaussLegendreIntgrationI1Type(const double a, const double b, const double xBar, const double yBar)
	{
		double integral = 0.0;

		double kInput = 0.0, functionValue = 0.0;

		double scalor = 0.5 * (b - a);

		for (int i = 0; i < this->gaussGle.count; ++i)
		{
			kInput = 0.5 * (b + a) + scalor * this->gaussGle.seeds[i];
			 double scalorEpx = exp(kInput - yBar);
			 functionValue = FunctionI1(kInput, xBar, yBar, scalorEpx);
			 integral = integral + scalor * functionValue * this->gaussGle.weights[i];
		}

		return integral;

	}

	__host__ __device__
		double  GaussLegendreIntgrationI3Type(const double a, const double b, const double xBar, const double yBar )
	{
		double integral = 0.0;

		double kInput = 0.0, functionValue = 0.0;

		double scalor = 0.5 * (b - a);

		for (int i = 0; i < this->gaussGle.count; ++i)
		{
			kInput = 0.5 * (b + a) + scalor * this->gaussGle.seeds[i];
			double scalorEpx = exp(kInput - yBar);
			functionValue = FunctionI3(kInput, xBar, yBar, scalorEpx);
			integral = integral + scalor * functionValue * this->gaussGle.weights[i];
		}

		return integral;

	}

	__host__ __device__
		double AdaptiveGaussLegendreIntegrationI1Type(
			const double a,
			const double b,
			const double xBar,
			const double yBar,
			const double tol
		)
	{
		const int maxStack = 100;
		const int maxLevel = 30;

		Interval stack[maxStack];
		int top = 0;

		double integral = 0.0;

		stack[top++] = { a, b, tol, 0 };

		while (top > 0)
		{
			Interval current = stack[--top];

			double left = current.a;
			double right = current.b;
			double mid = 0.5 * (left + right);

			double iWhole = GaussLegendreIntgrationI1Type(left, right, xBar, yBar );
			double iLeft = GaussLegendreIntgrationI1Type(left, mid, xBar, yBar );
			double iRight = GaussLegendreIntgrationI1Type(mid, right, xBar, yBar );

			double iTwo = iLeft + iRight;
			double error = fabs(iTwo - iWhole);

			if (error < current.tol || current.level >= maxLevel)
			{
				integral += iTwo;
			}
			else
			{
				if (top + 2 < maxStack)
				{
					stack[top++] = { left, mid, 0.5 * current.tol, current.level + 1 };
					stack[top++] = { mid, right, 0.5 * current.tol, current.level + 1 };
				}
				else
				{
					integral += iTwo;
				}
			}
		}

		return integral;
	}

	__host__ __device__
		double AdaptiveGaussLegendreIntegrationI3Type(
			const double a,
			const double b,
			const double xBar,
			const double yBar,
 
			const double tol
		)
	{
		const int maxStack = 100;
		const int maxLevel = 30;

		Interval stack[maxStack];
		int top = 0;

		double integral = 0.0;

		stack[top++] = { a, b, tol, 0 };

		while (top > 0)
		{
			Interval current = stack[--top];

			double left = current.a;
			double right = current.b;
			double mid = 0.5 * (left + right);

			double iWhole = GaussLegendreIntgrationI3Type(left, right, xBar, yBar);
			double iLeft  = GaussLegendreIntgrationI3Type(left, mid, xBar, yBar);
			double iRight = GaussLegendreIntgrationI3Type(mid, right, xBar, yBar);

			double iTwo = iLeft + iRight;
			double error = fabs(iTwo - iWhole);

			if (error < current.tol || current.level >= maxLevel)
			{
				integral += iTwo;
			}
			else
			{
				if (top + 2 < maxStack)
				{
					stack[top++] = { left, mid, 0.5 * current.tol, current.level + 1 };
					stack[top++] = { mid, right, 0.5 * current.tol, current.level + 1 };
				}
				else
				{
					integral += iTwo;
				}
			}
		}

		return integral;
	}
	*/
	/*
	__host__ __device__
		void CalculateFieldField(cuDoubleComplex* greenXyz1st, cuDoubleComplex* greenXyz2nd = nullptr)
	{

		double greenHRV1stReal[3], greenHRV1stImage[3];
		double greenHRV2ndReal[3], greenHRV2ndImage[3];

		double Scalor = this->nonDimensionData.waveNumber;
		double ScalorTwo = Scalor * Scalor;


		double XX = this->nonDimensionData.horizontalDistanceR;
		double YY = this->nonDimensionData.verticalDistanceV;
		double YYReal = -YY;  // add a negative sign----------------//


		//----------------------------calculate the real part---------------------------------//
		if (greenXyz2nd)
		{
			this->CalculateHRVNonDimensionReal(XX, YYReal, greenHRV1stReal, greenHRV2ndReal);
			this->CalculateHRVNonDimensionImaginary(XX, YYReal, greenHRV1stImage, greenHRV2ndImage);
		}
		else
		{
			this->CalculateHRVNonDimensionReal(XX, YYReal, greenHRV1stReal);
			this->CalculateHRVNonDimensionImaginary(XX, YYReal, greenHRV1stImage);
		}
		//----------------------------calculate the imaginary part---------------------------------//






		//-----------------------------first-order derivatives-------------------------------------//
		const double x = this->nonDimensionData.xDirection;
		const double y = this->nonDimensionData.yDirection;

		const double xCpatical = this->nonDimensionData.horizontalDistanceR;
		double xCpaticalInverse = 1.0 / xCpatical;


		greenXyz1st[0].x = Scalor * greenHRV1stReal[0];
		greenXyz1st[0].y = Scalor * greenHRV1stImage[0];

		greenXyz1st[1].x = ScalorTwo * x * greenHRV1stReal[1];//----x direction-------//
		greenXyz1st[1].y = ScalorTwo * x * greenHRV1stImage[1];

		greenXyz1st[2].x = ScalorTwo * y * greenHRV1stReal[1];//----y direction-------//
		greenXyz1st[2].y = ScalorTwo * y * greenHRV1stImage[1];


		greenXyz1st[3].x = -ScalorTwo * greenHRV1stReal[2];//----z direction-------//
		greenXyz1st[3].y = -ScalorTwo * greenHRV1stImage[2];




		if (greenXyz2nd)
		{
			double k3 = Scalor * ScalorTwo;

			double xx = x * x;
			double xy = x * y;
			double yy = y * y;



			//------------------xx--------------------------------//
			greenXyz2nd[0].x = k3 * (xx * greenHRV2ndReal[0] + xCpaticalInverse * yy * greenHRV1stReal[1]);
			greenXyz2nd[0].y = k3 * (xx * greenHRV2ndImage[0] + xCpaticalInverse * yy * greenHRV1stImage[1]);


			//------------------xy--------------------------------//
			greenXyz2nd[1].x = k3 * xy * (greenHRV2ndReal[0] - greenHRV1stReal[1] * xCpaticalInverse);
			greenXyz2nd[1].y = k3 * xy * (greenHRV2ndImage[0] - greenHRV1stImage[1] * xCpaticalInverse);


			//------------------xz--------------------------------//
			greenXyz2nd[2].x = -k3 * x * greenHRV2ndReal[1];
			greenXyz2nd[2].y = -k3 * x * greenHRV2ndImage[1];



			//------------------yy--------------------------------//
			greenXyz2nd[3].x = k3 * (yy * greenHRV2ndReal[0] + xCpaticalInverse * xx * greenHRV1stReal[1]);
			greenXyz2nd[3].y = k3 * (yy * greenHRV2ndImage[0] + xCpaticalInverse * xx * greenHRV1stImage[1]);


			//------------------yz--------------------------------//
			greenXyz2nd[4].x = -k3 * y * greenHRV2ndReal[1];
			greenXyz2nd[4].y = -k3 * y * greenHRV2ndImage[1];

			//------------------zz--------------------------------//
			greenXyz2nd[5].x = k3 * greenHRV2ndReal[2];
			greenXyz2nd[5].y = k3 * greenHRV2ndImage[2];



		}
	}


	__host__ __device__
		void CalculateFieldSource(cuDoubleComplex* greenXyz1st, cuDoubleComplex* greenXyz2nd = nullptr)
	{

		if (greenXyz2nd)
		{
			this->CalculateFieldField(greenXyz1st, greenXyz2nd);

			greenXyz2nd[0].x = -greenXyz2nd[0].x;
			greenXyz2nd[0].y = -greenXyz2nd[0].y;
			greenXyz2nd[1].x = -greenXyz2nd[1].x;
			greenXyz2nd[1].y = -greenXyz2nd[1].y;


			greenXyz2nd[3].x = -greenXyz2nd[3].x;
			greenXyz2nd[3].y = -greenXyz2nd[3].y;
		}
		else
		{
			this->CalculateFieldField(greenXyz1st);

		}


	}

	__host__ __device__
		void CalculateSourceSource(cuDoubleComplex* greenXyz1st, cuDoubleComplex* greenXyz2nd = nullptr)
	{

		if (greenXyz2nd)
		{
			this->CalculateFieldField(greenXyz1st, greenXyz2nd);


		}
		else
		{
			this->CalculateFieldField(greenXyz1st);

		}



		greenXyz1st[1].x = -greenXyz1st[1].x;   //----x direction-------//
		greenXyz1st[1].y = -greenXyz1st[1].y;

		greenXyz1st[2].x = -greenXyz1st[2].x;  //----y  direction-------//
		greenXyz1st[2].y = -greenXyz1st[2].y;


	}


	__host__ __device__
		void CalculateSourceField(cuDoubleComplex* greenXyz1st, cuDoubleComplex* greenXyz2nd = nullptr)
	{

		if (greenXyz2nd)
		{
			this->CalculateFieldField(greenXyz1st, greenXyz2nd);


		}
		else
		{
			this->CalculateFieldField(greenXyz1st);

		}



		greenXyz1st[1].x = -greenXyz1st[1].x;   //----x direction-------//
		greenXyz1st[1].y = -greenXyz1st[1].y;

		greenXyz1st[2].x = -greenXyz1st[2].x;  //----y  direction-------//
		greenXyz1st[2].y = -greenXyz1st[2].y;


		if (greenXyz2nd)
		{
			greenXyz2nd[0].x = -greenXyz2nd[0].x;
			greenXyz2nd[0].y = -greenXyz2nd[0].y;
			greenXyz2nd[1].x = -greenXyz2nd[1].x;
			greenXyz2nd[1].y = -greenXyz2nd[1].y;


			greenXyz2nd[3].x = -greenXyz2nd[3].x;
			greenXyz2nd[3].y = -greenXyz2nd[3].y;
		}


	}

 */

	__host__ __device__ __inline__
		double FunctionI1(const double kInput, const double xBar, const double yBar, const double scalorExp)
	{
		//double temp1 = exp(kInput - yBar);
		double temp2 = sqrt(xBar * xBar + kInput * kInput);
		temp2 = 2.0 / temp2;
		return scalorExp * temp2;

	}



	__host__ __device__ __inline__
		double FunctionI3(const double kInput, const double xBar, const double yBar, const double scalorExp)
	{
		//const double temp1 = exp(kInput - yBar);
		double temp2 = xBar * xBar + kInput * kInput;
		const double inverseDistance = 1.0 / sqrt(temp2);

		const double inverseDistance3 = inverseDistance * inverseDistance * inverseDistance;

		return 2.0 * scalorExp * inverseDistance3;

	}


	__host__ __device__ __inline__
		double FunctionI5(const double kInput, const double xBar, const double yBar, const double scalorExp)
	{
		//double temp1 = exp(kInput - yBar);
		const double distanceSquared =
			xBar * xBar +
			kInput * kInput;

		const double inverseDistance =
			1.0 / sqrt(distanceSquared);

		const double inverseDistance2 =
			inverseDistance * inverseDistance;

		const double inverseDistance5 =
			inverseDistance2 *
			inverseDistance2 *
			inverseDistance;

		return 2.0 * scalorExp * inverseDistance5;

	}


private:
	GaussView gaussGle;




};




#endif




