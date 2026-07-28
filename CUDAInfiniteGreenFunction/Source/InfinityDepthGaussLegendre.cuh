#ifndef InfinityDepthGaussLegendre_CUH
#define InfinityDepthGaussLegendre_CUH


#include"SpecialFunction.cuh" 
#include"ProgramConstant.cuh"
#include <math.h>
#include"GaussLegendre.cuh"
 

class InfinityDepthRegularGaussLegendre  
{
public:
	__host__ __device__ __inline__
		InfinityDepthRegularGaussLegendre()
		:gaussGle()
	{
	};

	__host__ __device__ __forceinline__
		explicit InfinityDepthRegularGaussLegendre(const GaussView quadrature)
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
		 const double verticalDistanceV = verticalDistance* waveNumber;   //  ******************  - (z_bar + zita_bar )------------------//
		 const double horizontalDistanceR = horizontalDistance* waveNumber;
		 const double distanceRealPoint = radiusDistance* waveNumber;
		 const double distanceImagePoint = sqrt(horizontalDistance * horizontalDistance + verticalDistance * verticalDistance)* waveNumber;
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
		const double  xBar = hRadius;    //--------------r or x---------------//


		const  double	yBar = vertical;   //--------------v or y---------------//
		const  double   dBar = sqrt(xBar * xBar + yBar * yBar);
		const  double   dBarInverse = 1.0 / dBar;

		double dBarCubeInverse = dBarInverse * dBarInverse * dBarInverse;

	 
		const	double aValue = 0.0;
		const	double bValue = vertical;

		double integralI1 = 0.0, integralI3 = 0.0;

		if (abs(yBar) > 1.0e-6)		 //----------------------For Y is smaller than tolerance, it is zero-----------------//
		{

			const double scalor = 0.5 * (bValue - aValue);
			const int count = this->gaussGle.count;
 
			double functionValue = 0.0;

			for (int i = 0; i < count; ++i)
			{
				double kInput = 0.5 * (bValue + aValue) + scalor * this->gaussGle.seeds[i];
				double scalorExp =  exp(kInput - yBar);

			    functionValue = FunctionI1(kInput, xBar, yBar, scalorExp);
				integralI1 = integralI1 + scalor * functionValue * this->gaussGle.weights[i];

			   functionValue = FunctionI3(kInput, xBar, yBar, scalorExp);
				integralI3 = integralI3 + scalor * functionValue * this->gaussGle.weights[i];
			}
 
 
		}
 

		const double y0 = SpecialFunctionGPU::BesselY0(xBar);
		const double y1 = SpecialFunctionGPU::BesselY1(xBar);

		const double h0 = SpecialFunctionGPU::StruveH0(xBar);
		const double h1 = SpecialFunctionGPU::StruveH1(xBar);



		const	double commTerm = exp(-yBar);
		const double pi = ProgramConstantModule::pIConstant;
		const double twoOverPi = 2.0 / pi;

		 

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
		double FunctionI1(const double kInput, const double xBar, const double yBar, const double scalorExp )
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
 
		return 2.0* scalorExp * inverseDistance3;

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




