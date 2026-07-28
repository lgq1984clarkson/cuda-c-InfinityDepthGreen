#ifndef InfinityDepthGaussLaguerre_CUH
#define InfinityDepthGaussLaguerre_CUH

 
#include"SpecialFunction.cuh" 
#include"ProgramConstant.cuh"
#include"GaussLaguerre.cuh"
#include <math.h>

class InfinityDepthRegular  
{
public:
	__host__ __device__ __inline__
	InfinityDepthRegular()
		:gaussGla()
	{};


	__host__ __device__ __forceinline__
		explicit InfinityDepthRegular(const GaussView quadrature)
		: gaussGla(quadrature)
	{
	}

	__host__ __device__ __forceinline__
		void SetQuadrature(const GaussView quadrature)
	{
		gaussGla = quadrature;
	}



	__host__ __device__ __forceinline__
	void  CalculateInfinityGFHVNondimension(const double hRadius, const double vertical,
		cuDoubleComplex* __restrict__ greenHRV1st,
		cuDoubleComplex* __restrict__ greenHRV2nd = nullptr)
	{
		double greenHRV1stReal[3], greenHRV2ndReal[3];
		double greenHRV1stImag[3], greenHRV2ndImag[3];
		this->CalculateHRVNonDimensionReal(hRadius, vertical, greenHRV1stReal, greenHRV2ndReal);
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
	__host__ __device__ __forceinline__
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
		const double horizontalDistanceR = horizontalDistance * waveNumber;
		const double distanceRealPoint = radiusDistance * waveNumber;
		const double distanceImagePoint = sqrt(horizontalDistance * horizontalDistance + verticalDistance * verticalDistance)*waveNumber;


	     double xDirection = 0.0, yDirection = 0.0;


		if (horizontalDistance > ProgramConstantModule::globalTolerance)
		{
			 xDirection = dx / horizontalDistance;
		     yDirection = dy / horizontalDistance;
		}
	 


	}




	__host__ __device__  __forceinline__
	void  CalculateHRVNonDimensionImaginary(const double hRadius, 
		                                    const double vertical, double* __restrict__ greenHRV1st,
		                                    double* __restrict__ greenHRV2nd = nullptr)
	{

		const double k0Bar = 1.0;
		const double k0BarSquare = k0Bar * k0Bar;
		double k0BarY = -  k0Bar * vertical;
		const double exponent = exp(k0BarY);

		double commonTerm = 2.0* exponent *ProgramConstantModule::pIConstant;

		double k0R = k0Bar * hRadius;
		
		double j0 = SpecialFunctionGPU::BesselJ0(k0R);
		double j1 = SpecialFunctionGPU::BesselJ1(k0R);

		greenHRV1st[0] = commonTerm * j0;
		greenHRV1st[1] = -k0Bar*commonTerm * j1;
		greenHRV1st[2] =- k0Bar * commonTerm * j0;


		if (greenHRV2nd)
		{
			const double k0RInverse = 1.0 / k0R;

			greenHRV2nd[0] = -k0BarSquare * commonTerm * (j0 - k0RInverse * j1);
			greenHRV2nd[1] =  k0BarSquare * commonTerm *  j1;
			greenHRV2nd[2] =  k0BarSquare * commonTerm * j0;
		}


	}



  
	
	__host__ __device__ __forceinline__
		void TransferIndepToAll(const double xBar, const double xBarInverse, const double yBar, const double dBar,
			                    const double dBarInverse, const double dBarCubeInverse,
			                    const double* greenInd, double* green)
	{
		green[0] =   greenInd[0];
		green[1] =   greenInd[1];
		green[2] = -2.0 / dBar - green[0];

		//-----------------second order derivatives--------------------------//
		green[3] = -2.0 * yBar * dBarCubeInverse - 2.0 * dBarInverse - green[0] - green[1] * xBarInverse;
		green[4] = 2.0 * xBar * dBarCubeInverse - 4.0 * xBarInverse * (1.0 - yBar * dBarInverse) + green[1];

		green[5] = 2.0 * yBar * dBarCubeInverse + 2.0 * dBarInverse + green[0];

	}





	__host__ __device__ __forceinline__
  void  CalculateHRVNonDimensionReal(const double hRadius, const double vertical, 
	  double* __restrict__ greenHRV1st,
	  double* __restrict__ greenHRV2nd = nullptr)
	{
		const double  xBar = hRadius;    //--------------r or x---------------//
		const double xBarInverse = 1.0 / xBar;

		const double	yBar = vertical;   //--------------v or y---------------//
		const double  dBar = sqrt(xBar * xBar + yBar * yBar);
		const double dBarInverse = 1.0 / dBar;

		const double dBarCubeInverse = dBarInverse* dBarInverse* dBarInverse;


		const double k0Bar = 1.0;

		const double paraAlphaExp = yBar;
		double paraAlpha = yBar;
		if (xBar > paraAlpha) paraAlpha = xBar;

		const double paraAlphaInverse = 1.0 / paraAlpha;
		const double scaleFactor = 2.0 * paraAlphaInverse;

		double jVector[4];

 	
		double greenInd[2] = { 0.0 };
		double green[6] = { 0.0 };

		const double k0R = k0Bar * xBar;
		const double pi = ProgramConstantModule::pIConstant;


			if (abs(yBar) < 1.0e-6)
			{ 
				double Y0 = SpecialFunctionGPU::BesselY0(xBar);
				double Y1 = SpecialFunctionGPU::BesselY1(xBar);
				green[0] = -pi * Y0;
				green[1] =  pi * Y1;               //-----------------X-----------------//
				green[2] = -2.0/ xBar + pi * Y0;   //-----------------Y-----------------//

				//------------------second-order derivatives-----------------------------------//

				green[3] = pi * (Y0 - Y1 / xBar);      //--------------XX--------------//
				green[4] = 2.0/(xBar* xBar) - pi* Y1;   //--------------XY--------------//
				green[5] = green[0];

			}
			else
			{

				const int count = this->gaussGla.count;
				 
				for (int i = 0; i < count; ++i)
				{
					const double    tInput = this->gaussGla.seeds[i];
					const double    weight = this->gaussGla.weights[i];

					const double    kInput = paraAlphaInverse * tInput;
					const double	kR = kInput * xBar;

					jVector[0] = SpecialFunctionGPU::BesselJ0(kR);
					jVector[1] = SpecialFunctionGPU::BesselJ1(kR);


					jVector[2] = SpecialFunctionGPU::BesselJ0(k0R);
					jVector[3] = SpecialFunctionGPU::BesselJ1(k0R);

					const double functionValue1 = this->FunctionCombinationIndependentI1(kInput, k0Bar, xBar, yBar, paraAlpha, tInput, jVector);  // green----------//
					greenInd[0] = greenInd[0] + scaleFactor * functionValue1 * weight;

					const double functionValue2 = this->FunctionCombinationIndependentI2(kInput, k0Bar, xBar, yBar, paraAlpha, tInput, jVector);  // green----------//
					greenInd[0] = greenInd[0] + scaleFactor * functionValue2 * weight;

				}

				const double k0Input = paraAlphaExp * k0Bar;
				const double e0ExpoIntegal = SpecialFunctionGPU::ExponentIntegralE0Modify(k0Input);

  
 
					const double functionPart2Value1 = FunctionCombinationGlaPart2IndependentI1(k0Bar, xBar, jVector, paraAlpha);  // green----------//
					greenInd[0] = greenInd[0] - 2.0 * functionPart2Value1 * e0ExpoIntegal;
			 
					const double functionPart2Value2 = FunctionCombinationGlaPart2IndependentI2(k0Bar, xBar, jVector, paraAlpha);  // green----------//
					greenInd[1] = greenInd[1] - 2.0 * functionPart2Value2 * e0ExpoIntegal;

 

				greenInd[1] = 2.0 * (1.0 - yBar * dBarInverse) * xBarInverse + greenInd[1];
 
				this->TransferIndepToAll(xBar, xBarInverse, yBar, dBar, dBarInverse, dBarCubeInverse, greenInd, green);


			}

		 
 
		greenHRV1st[0] = green[0];
		greenHRV1st[1] = green[1];
		greenHRV1st[2] = green[2];

		if (greenHRV2nd)
		{
			greenHRV2nd[0] = green[3];
			greenHRV2nd[1] = green[4];
			greenHRV2nd[2] = green[5];
		}



	}



	__host__ __device__ __forceinline__
		double FunctionCombinationIndependentI1(const double kInput, const double k0Bar,
			const double rInput, const double vInput, const double alpha, const double tInput,
			const double* jValue)
	{
		double functionValue = 0.0;
		double tempValue = kInput - k0Bar;
		tempValue = 1.0 / tempValue;

		// double alphaInverse = kInput / tInput;

		double commTerm = -(vInput / alpha - 1.0) * tInput;

		commTerm = exp(commTerm);

		double function1 = FunctionGreen(kInput, rInput, jValue[0], jValue[1]);
		double function2 = FunctionGreen(k0Bar, rInput, jValue[2], jValue[3]);

		const double functionG1 = FunctionG(kInput);
		const double functionG2 = FunctionG1stDerivative(kInput);

		function1 = function1 / functionG1;
		function2 = tempValue * function2 / functionG2;

		functionValue = commTerm * (function1 - function2);

		return functionValue;
	}




	__host__ __device__  __forceinline__
		double FunctionCombinationIndependentI2(const double kInput, const double k0Bar,
			const double rInput, const double vInput, const double alpha, const double tInput,
			const double* jValue)
	{
		double functionValue = 0.0;


		double tempValue = kInput - k0Bar;

		tempValue = 1.0 / tempValue;

		// double alphaInverse = kInput / tInput;

		double commTerm = -(vInput / alpha - 1.0) * tInput;

		commTerm = exp(commTerm);


		double   function1 = FunctionGreenDI2(kInput, rInput, jValue[0], jValue[1]);
		double   function2 = FunctionGreenDI2(k0Bar, rInput, jValue[2], jValue[3]);

		const double functionG1 = FunctionG(kInput);
		const double functionG2 = FunctionG1stDerivative(kInput);

		function1 = function1 / functionG1;
		function2 = tempValue * function2 / functionG2;

		functionValue = commTerm * (function1 - function2);

		return functionValue;
	}


 

	__host__ __device__ __forceinline__
		double FunctionCombinationGlaPart2IndependentI1(const double k0Bar,
			const double rInput,
			const double* jValue, const double alphaPara)
	{
		const double funtion1 = FunctionGreen(k0Bar, rInput, jValue[2], jValue[3]);
		const double functionG1 = FunctionG1stDerivative(k0Bar);

		return funtion1 / functionG1;

	}


	__host__ __device__ __forceinline__
		double FunctionCombinationGlaPart2IndependentI2(const double k0Bar,
			const double rInput,
			const double* jValue, const double alphaPara )
	{


		const double funtion1 = FunctionGreenDI2(k0Bar, rInput, jValue[2], jValue[3]);
		const double functionG1 = FunctionG1stDerivative(k0Bar);

		return funtion1 / functionG1;

	}

 



 
 

	__host__ __device__ __forceinline__
		double FunctionG(const double kInput)
	{
		return  (kInput - 1.0);
	}

	__host__ __device__ __forceinline__
		double FunctionG1stDerivative(const double kInput)
	{
		return  1.0;
	}


	__host__ __device__ __forceinline__
		double FunctionGreen(const double kInput, const double rInput, const double j0, const double j1)
	{
		return j0;
	}
	__host__ __device__ __forceinline__
		double FunctionGreenDI2(const double kInput, const double rInput, const double j0, const double j1)
	{
		return  j1;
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
		double YY =     this->nonDimensionData.verticalDistanceV;
		double YYReal = -YY;  // add a negative sign----------------//

 
//----------------------------calculate the real part---------------------------------//
		if (greenXyz2nd  )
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
			greenXyz2nd[0].x = k3 * ( xx * greenHRV2ndReal[0] + xCpaticalInverse*yy* greenHRV1stReal[1] );
			greenXyz2nd[0].y = k3 * (xx * greenHRV2ndImage[0] + xCpaticalInverse * yy * greenHRV1stImage[1]);


			//------------------xy--------------------------------//
			greenXyz2nd[1].x = k3 * xy * (greenHRV2ndReal[0] - greenHRV1stReal[1] * xCpaticalInverse);
			greenXyz2nd[1].y = k3 * xy * (greenHRV2ndImage[0] - greenHRV1stImage[1] * xCpaticalInverse);


			//------------------xz--------------------------------//
			greenXyz2nd[2].x = -k3 * x * greenHRV2ndReal[1];
			greenXyz2nd[2].y = -k3 * x * greenHRV2ndImage[1];



			//------------------yy--------------------------------//
			greenXyz2nd[3].x = k3  * (yy * greenHRV2ndReal[0] + xCpaticalInverse * xx * greenHRV1stReal[1]);
			greenXyz2nd[3].y = k3  * (yy * greenHRV2ndImage[0] + xCpaticalInverse * xx * greenHRV1stImage[1]);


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
				this->CalculateFieldField(greenXyz1st );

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

 
  

private:
 	GaussView gaussGla;
 
 
};




#endif




