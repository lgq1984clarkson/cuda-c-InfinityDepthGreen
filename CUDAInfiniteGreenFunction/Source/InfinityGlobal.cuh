#ifndef InfinityGlobal_CUH
#define InfinityGlobal_CUH

#include "InfinityDepthPolynominal.cuh"
#include"SpecialFunction.cuh" 
#include"ProgramConstant.cuh"
#include <math.h>
 

//struct lHdata
//{
//    cuDoubleComplex paraL, paraLH, paraLV;
//    cuDoubleComplex paraW, paraWH, paraWV;
//};

//struct  NonDimensionData
//{
//
//    double rBar;
//    double zBar;
//    double zitaBar;
//    double nuBar;
//    double waveNumber;
//
//    double horizontalDistanceR;
//    double verticalDistanceV;
//    double distanceRealPoint;
//    double distanceImagePoint;
//    double xDirection;
//    double yDirection;
//
//};

//struct  GreenFunctionData
//{
//
//    cuDoubleComplex   green;
//    cuDoubleComplex   greenField1st[3];
//    cuDoubleComplex   greenSource1st[3];
//    cuDoubleComplex   greenFF2nd[6];
//    cuDoubleComplex   greenFS2nd[6];
//
//    cuDoubleComplex   greenHrv1st[3];
//    cuDoubleComplex   greenHrv2nd[3];
//
//};

class  InfiniteGreenFunctionGlobal  
{
private:

 
    static constexpr double paraGamaConstant = 0.57721566490;

    InfiniteDepthPolynominal poly;

public:
	/// <summary>
	/// defualt constructor
	/// </summary>
        __host__ __device__ __forceinline__
        InfiniteGreenFunctionGlobal()
        : poly()
    {
    }
        __host__ __device__ __forceinline__
            explicit InfiniteGreenFunctionGlobal(  const InfiniteDepthPolynominalView polynomialView)
            : poly(polynomialView)
        {
        }

        __host__ __device__ __forceinline__
            void SetPolynomialView(
            const InfiniteDepthPolynominalView polynomialView)
        {
            poly.SetView(polynomialView);
        }


    /*
    __host__ __device__
	void UpdateInformationInfinityType2(const double waveNumber, const double horizontalR, const double verticalDistance, const double radiusDistance)
	{

        double paraL[4], paraLH[4];

        const double expV = exp(this->nonDimensionData.verticalDistanceV);


		this->nonDimensionData.waveNumber = waveNumber;                             
		this->nonDimensionData.verticalDistanceV = verticalDistance;                    //-------------------Y( or v)-------------------------//
		this->nonDimensionData.horizontalDistanceR = horizontalR;                       //-------------------X( or h)-------------------------//
		this->nonDimensionData.distanceRealPoint = radiusDistance;
		this->nonDimensionData.distanceImagePoint = sqrt(horizontalR * horizontalR + verticalDistance * verticalDistance);


		// nondimensiolize the data---------------------------//
        // nondimensiolize the data---------------------------//
		this->nonDimensionData.verticalDistanceV   *= this->nonDimensionData.waveNumber;     //-------------------Y( or v)-------------------------//
		this->nonDimensionData.horizontalDistanceR *= this->nonDimensionData.waveNumber;     //-------------------X( or h)-------------------------//
		this->nonDimensionData.distanceRealPoint   *= this->nonDimensionData.waveNumber;
		this->nonDimensionData.distanceImagePoint  *= this->nonDimensionData.waveNumber;






        const double  paraRou = this->nonDimensionData.distanceImagePoint / (1.0 + this->nonDimensionData.distanceImagePoint);

        if (abs(this->nonDimensionData.distanceImagePoint) <= ProgramConstantModule::globalTolerance)
        {
            this->nonDimensionData.distanceImagePoint = ProgramConstantModule::globalTolerance;
        }


        double oneOverTemp = 1.0 / this->nonDimensionData.distanceImagePoint;

        const double paraBeta = this->nonDimensionData.horizontalDistanceR * oneOverTemp;
        const double paraAlpha = -this->nonDimensionData.verticalDistanceV * oneOverTemp;

        double dMinusV = this->nonDimensionData.distanceImagePoint - this->nonDimensionData.verticalDistanceV;

        double dMinusVTemp = 1.0 / dMinusV;

        double alphaTemp = 1.0 - paraAlpha;
        double valueTemp1 = 0.5 * dMinusV;



        this->poly.CalculateFunction(paraRou, paraL, paraLH);

           
        double rouTemp1 = 1.0 - paraRou;
        double rouTemp2 = (1.0 - 2.0 * paraRou) * paraRou;
 
        // ------------------------------L functions---------------------------//
        // ------------------------------L functions---------------------------//


        double denominatorTemp = 1.0 + 6.0 * paraAlpha * paraRou * rouTemp1;

        if (abs(denominatorTemp) <= ProgramConstantModule::globalTolerance)
        {
            denominatorTemp = ProgramConstantModule::globalTolerance;
        }
        denominatorTemp = 1.0/denominatorTemp;

        double betaTemp = 1.0 - paraBeta;

        double rTemp = betaTemp * paraL[0] - paraBeta * paraL[1] - 
            paraAlpha * paraL[2] * denominatorTemp +
            paraBeta * betaTemp * paraL[3];

        double distanceCubeTtemp = 1.0 + this->nonDimensionData.distanceImagePoint* this->nonDimensionData.distanceImagePoint* this->nonDimensionData.distanceImagePoint;
              distanceCubeTtemp = 1.0 / distanceCubeTtemp;

              double rouTempCube = rouTemp1* rouTemp1* rouTemp1;
              double pTtemp = expV * (log(valueTemp1) + paraGamaConstant - 2.0 * this->nonDimensionData.distanceImagePoint * this->nonDimensionData.distanceImagePoint) +

                  this->nonDimensionData.distanceImagePoint * this->nonDimensionData.distanceImagePoint - this->nonDimensionData.verticalDistanceV;



              double paraLTemp = 2.0 * pTtemp * distanceCubeTtemp + 2.0 * paraRou * rouTempCube * rTemp;
              double paraLVTtemp = paraLTemp - 2.0 * oneOverTemp;
              this->lHData.paraL =  make_cuDoubleComplex( paraLTemp,0.0);
              this->lHData.paraLV = make_cuDoubleComplex( paraLVTtemp, 0.0);

             
        

  
              double pStarTemp = (paraBeta + this->nonDimensionData.horizontalDistanceR) * dMinusVTemp - 2.0 * paraBeta +
                  2.0 * this->nonDimensionData.distanceImagePoint * expV - this->nonDimensionData.horizontalDistanceR;

              double qStartTemp = exp(- this->nonDimensionData.distanceImagePoint) * betaTemp * (1.0 + this->nonDimensionData.distanceImagePoint * distanceCubeTtemp);

              double rStarTemp = paraBeta * paraLH[0] - alphaTemp * paraLH[1] + paraBeta * betaTemp * rouTemp2 * paraLH[2];

               
              double paraLHTemp = 2.0 * pStarTemp * distanceCubeTtemp - 4.0 * qStartTemp + 2.0 * paraRou * rouTempCube*rStarTemp;

              this->lHData.paraLH = make_cuDoubleComplex(paraLHTemp, 0.0);
 
      // ------------------------------W functions---------------------------//
      // ------------------------------W functions---------------------------//
      // 
      // 
      // 

              double magnitudeTemp = ProgramConstantModule::m2PIConstant * expV;
           
         
              double j0Value = 0.0;
              double j1Value = 0.0;
              
                double   h0Value = SpecialFunctionGPU::StruveH0(this->nonDimensionData.horizontalDistanceR );
                double   h1Value = SpecialFunctionGPU::StruveH1(this->nonDimensionData.horizontalDistanceR  );
             
                    h1Value = 2.0 * ProgramConstantModule::oneOverPi - h1Value;

                 j0Value = SpecialFunctionGPU::BesselJ0(this->nonDimensionData.horizontalDistanceR);
                 j1Value = SpecialFunctionGPU::BesselJ1(this->nonDimensionData.horizontalDistanceR);

                this->lHData.paraW = make_cuDoubleComplex(magnitudeTemp * h0Value, - magnitudeTemp * j0Value);

                this->lHData.paraWH = make_cuDoubleComplex(magnitudeTemp * h1Value, magnitudeTemp * j1Value);
                this->lHData.paraWV = this->lHData.paraW;


     


	}


   
    __host__ __device__
        /// <summary>
        /// 
        /// </summary>
        /// <param name="xBar"></param>
        /// <param name="yBar"></param>
        /// <param name="dRadius">sqrt[(x-ksi)^2+(y-eta)^2 + (z-zita)^2]</param>
        /// <param name="dImage">sqrt[(x-ksi)^2+(y-eta)^2 + (z+zita)^2]</param>
        void UpdateInformationInfinityType3(const double xBar, const double yBar,   const double dImage)
    {

        double paraL[4], paraLH[4];
  
        double dImageCopy = dImage;

        const double expY = exp(yBar);


        const double paraRou = dImage / (1.0 + dImage);

        if (abs(dImage) <= ProgramConstantModule::globalTolerance)
        {
            dImageCopy = ProgramConstantModule::globalTolerance;
        }


        double oneOverTemp = 1.0 / dImageCopy;

        const double paraBeta = xBar * oneOverTemp;
        const double paraAlpha = -yBar * oneOverTemp;

        double dMinusV = dImageCopy - yBar;

        double dMinusVTemp = 1.0 / dMinusV;

        double alphaTemp = 1.0 - paraAlpha;
        double valueTemp1 = 0.5 * dMinusV;



        this->poly.CalculateFunction(paraRou, paraL, paraLH);


        double rouTemp1 = 1.0 - paraRou;
        double rouTemp2 = (1.0 - 2.0 * paraRou) * paraRou;

        // ------------------------------L functions---------------------------//
        // ------------------------------L functions---------------------------//


        double denominatorTemp = 1.0 + 6.0 * paraAlpha * paraRou * rouTemp1;

        if (abs(denominatorTemp) <= ProgramConstantModule::globalTolerance)
        {
            denominatorTemp = ProgramConstantModule::globalTolerance;
        }
        denominatorTemp = 1.0 / denominatorTemp;

        double betaTemp = 1.0 - paraBeta;

        double rTemp = betaTemp * paraL[0] - paraBeta * paraL[1] -
            paraAlpha * paraL[2] * denominatorTemp +
            paraBeta * betaTemp * paraL[3];

        double distanceCubeTtemp = 1.0 + dImageCopy * dImageCopy* dImageCopy;
        distanceCubeTtemp = 1.0 / distanceCubeTtemp;

        double rouTempCube = rouTemp1* rouTemp1* rouTemp1;
        double pTtemp = expY * (log(valueTemp1) +  paraGamaConstant - 2.0 * dImageCopy * dImageCopy) +

            dImageCopy * dImageCopy - yBar;



        double paraLTemp = 2.0 * pTtemp * distanceCubeTtemp + 2.0 * paraRou * rouTempCube * rTemp;
        double paraLVTtemp = paraLTemp - 2.0 * oneOverTemp;
       cuDoubleClHDataParaL = make_cuDoubleComplex(paraLTemp, 0.0);
        this->lHData.paraLV = make_cuDoubleComplex(paraLVTtemp, 0.0);





        double pStarTemp = (paraBeta + xBar) * dMinusVTemp - 2.0 * paraBeta +
            2.0 * dImageCopy * expY - xBar;

        double qStartTemp = exp(-dImageCopy) * betaTemp * (1.0 + dImageCopy * distanceCubeTtemp);

        double rStarTemp = paraBeta * paraLH[0] - alphaTemp * paraLH[1] + paraBeta * betaTemp * rouTemp2 * paraLH[2];


        double paraLHTemp = 2.0 * pStarTemp * distanceCubeTtemp - 4.0 * qStartTemp + 2.0 * paraRou * rouTempCube * rStarTemp;

        this->lHData.paraLH = make_cuDoubleComplex(paraLHTemp, 0.0);

        // ------------------------------W functions---------------------------//
        // ------------------------------W functions---------------------------//
        // 
        // 
        // 

        double magnitudeTemp = ProgramConstantModule::m2PIConstant * expY;


        double j0Value = 0.0;
        double j1Value = 0.0;

        double   h0Value = SpecialFunctionGPU::StruveH0(xBar);
        double   h1Value = SpecialFunctionGPU::StruveH1(xBar);

        h1Value = 2.0 * ProgramConstantModule::oneOverPi - h1Value;

        j0Value = SpecialFunctionGPU::BesselJ0(xBar);
        j1Value = SpecialFunctionGPU::BesselJ1(xBar);

        this->lHData.paraW = make_cuDoubleComplex(magnitudeTemp * h0Value, -magnitudeTemp * j0Value);

        this->lHData.paraWH = make_cuDoubleComplex(magnitudeTemp * h1Value, magnitudeTemp * j1Value);
        this->lHData.paraWV = this->lHData.paraW;

 

    }
	 
    __host__ __device__
    void UpdateInformationInfinity(const double waveNumber, const double fieldPosition[3], const double sourcePosition[3])
    {
        double dx = fieldPosition[0] - sourcePosition[0];
        double dy = fieldPosition[1] - sourcePosition[1];
        double dz = fieldPosition[2] - sourcePosition[2];

        double verticalDistance = fieldPosition[2] + sourcePosition[2];
        double horizontalDistance = sqrt(dx * dx + dy * dy);

        double radiusDistance = sqrt(horizontalDistance * horizontalDistance + dz * dz);




      //  this->UpdateInformationInfinityType2(waveNumber, horizontalDistance, verticalDistance, radiusDistance);

        this->nonDimensionData.waveNumber = waveNumber;
        this->nonDimensionData.verticalDistanceV = verticalDistance;                    //-------------------Y( or v)-------------------------//
        this->nonDimensionData.horizontalDistanceR = horizontalDistance;                       //-------------------X( or h)-------------------------//
        this->nonDimensionData.distanceRealPoint = radiusDistance;
        this->nonDimensionData.distanceImagePoint = sqrt(horizontalDistance * horizontalDistance + verticalDistance * verticalDistance);


        // nondimensiolize the data---------------------------//
        // nondimensiolize the data---------------------------//
        this->nonDimensionData.verticalDistanceV *= this->nonDimensionData.waveNumber;     //-------------------Y( or v)-------------------------//
        this->nonDimensionData.horizontalDistanceR *= this->nonDimensionData.waveNumber;     //-------------------X( or h)-------------------------//
        this->nonDimensionData.distanceRealPoint *= this->nonDimensionData.waveNumber;
        this->nonDimensionData.distanceImagePoint *= this->nonDimensionData.waveNumber;

  

        this->UpdateInformationInfinityType3(this->nonDimensionData.horizontalDistanceR, this->nonDimensionData.verticalDistanceV,   this->nonDimensionData.distanceImagePoint);




        if (horizontalDistance > ProgramConstantModule::globalTolerance)
        {
            this->nonDimensionData.xDirection = dx / horizontalDistance;
            this->nonDimensionData.yDirection = dy / horizontalDistance;
        }
        else
        {
            this->nonDimensionData.xDirection = 0.0;
            this->nonDimensionData.yDirection = 0.0;

        }


    }
      
*/
__host__ __device__ __forceinline__
    void CalculateInfinityGFHVNondimension(const double xBar, const double yBar, 
        cuDoubleComplex* __restrict__ green1st,
        cuDoubleComplex* __restrict__ green2nd = nullptr)
    {

        double paraL[4], paraLH[4];

        double  dImage = sqrt(xBar * xBar + yBar * yBar);
        double dImageCopy = dImage;


        const double expY = exp(yBar);


        const double paraRou = dImage / (1.0 + dImage);

        if (fabs(dImage) <= ProgramConstantModule::globalTolerance)
        {
            dImageCopy = ProgramConstantModule::globalTolerance;
        }


        double oneOverTemp = 1.0 / dImageCopy;

        const double paraBeta = xBar * oneOverTemp;
        const double paraAlpha = -yBar * oneOverTemp;

        double dMinusV = dImageCopy - yBar;

        double dMinusVTemp = 1.0 / dMinusV;

        double alphaTemp = 1.0 - paraAlpha;
        double valueTemp1 = 0.5 * dMinusV;


     
        this->poly.CalculateFunction(paraRou, paraL, paraLH);


        double rouTemp1 = 1.0 - paraRou;
        double rouTemp2 = (1.0 - 2.0 * paraRou) * paraRou;

        // ------------------------------L functions---------------------------//
        // ------------------------------L functions---------------------------//


        double denominatorTemp = 1.0 + 6.0 * paraAlpha * paraRou * rouTemp1;

        if (fabs(denominatorTemp) <= ProgramConstantModule::globalTolerance)
        {
            denominatorTemp = ProgramConstantModule::globalTolerance;
        }
        denominatorTemp = 1.0 / denominatorTemp;

        double betaTemp = 1.0 - paraBeta;

        double rTemp = betaTemp * paraL[0] - paraBeta * paraL[1] -
            paraAlpha * paraL[2] * denominatorTemp +
            paraBeta * betaTemp * paraL[3];

        double distanceCubeTtemp = 1.0 + dImageCopy * dImageCopy * dImageCopy;
        distanceCubeTtemp = 1.0 / distanceCubeTtemp;

        double rouTempCube = rouTemp1 * rouTemp1 * rouTemp1;
        double pTtemp = expY * (log(valueTemp1) + paraGamaConstant - 2.0 * dImageCopy * dImageCopy) +

            dImageCopy * dImageCopy - yBar;



        double paraLTemp = 2.0 * pTtemp * distanceCubeTtemp + 2.0 * paraRou * rouTempCube * rTemp;
        double paraLVTtemp = paraLTemp - 2.0 * oneOverTemp;

        const cuDoubleComplex lHDataParaL = make_cuDoubleComplex(paraLTemp, 0.0);
        const cuDoubleComplex lHDataParaLV = make_cuDoubleComplex(paraLVTtemp, 0.0);





        double pStarTemp = (paraBeta + xBar) * dMinusVTemp - 2.0 * paraBeta +
            2.0 * dImageCopy * expY - xBar;

        double qStartTemp = exp(-dImageCopy) * betaTemp * (1.0 + dImageCopy * distanceCubeTtemp);

        double rStarTemp = paraBeta * paraLH[0] - alphaTemp * paraLH[1] + paraBeta * betaTemp * rouTemp2 * paraLH[2];


        double paraLHTemp = 2.0 * pStarTemp * distanceCubeTtemp - 4.0 * qStartTemp + 2.0 * paraRou * rouTempCube * rStarTemp;

        const cuDoubleComplex lHDataParaLH = make_cuDoubleComplex(paraLHTemp, 0.0);

        // ------------------------------W functions---------------------------//
        // ------------------------------W functions---------------------------//
        // 
        // 
        // 

        double magnitudeTemp = ProgramConstantModule::m2PIConstant * expY;


        double j0Value = 0.0;
        double j1Value = 0.0;

        double   h0Value = SpecialFunctionGPU::StruveH0(xBar);
        double   h1Value = SpecialFunctionGPU::StruveH1(xBar);

        h1Value = 2.0 * ProgramConstantModule::oneOverPi - h1Value;

        j0Value = SpecialFunctionGPU::BesselJ0(xBar);
        j1Value = SpecialFunctionGPU::BesselJ1(xBar);

        cuDoubleComplex lHDataParaW = make_cuDoubleComplex(magnitudeTemp * h0Value, -magnitudeTemp * j0Value);

        cuDoubleComplex lHDataParaWH = make_cuDoubleComplex(magnitudeTemp * h1Value, magnitudeTemp * j1Value);
        cuDoubleComplex lHDataParaWV = lHDataParaW;




        cuDoubleComplex gFWave = cuCadd(lHDataParaL, lHDataParaW);
        cuDoubleComplex gFWaveH = cuCadd(lHDataParaLH , lHDataParaWH);
        cuDoubleComplex gFWaveV = cuCadd( lHDataParaLV , lHDataParaWV);

        double distance = sqrt(xBar * xBar + yBar * yBar);

        double oneOverDTemp = 1.0 / distance;
       // double oneOverHTemp = 1.0 / this->nonDimensionData.horizontalDistanceR;
        double oneOverDCube = oneOverDTemp* oneOverDTemp* oneOverDTemp;

 
  

 
        if (xBar <= ProgramConstantModule::distanceTolerance)
        {
            green1st[0] = gFWave;
            green1st[1] = make_cuDoubleComplex(0.0, 0.0);
            green1st[2] = gFWaveV;
        }
        else
        {
            green1st[0] = gFWave;
            green1st[1] = gFWaveH;
            green1st[2] = gFWaveV;
        }

        if (green2nd != nullptr)
        {
            if (xBar <= ProgramConstantModule::distanceTolerance)
            {
                green2nd[0] = make_cuDoubleComplex(0.0, 0.0);
                green2nd[1] = make_cuDoubleComplex(0.0, 0.0);
                green2nd[2] = make_cuDoubleComplex(0.0, 0.0);
            }
            else
            {
                double horizontalTemp = 1.0 / xBar;

                double vvTemp = -2.0 * yBar * oneOverDCube + 2.0 * oneOverDTemp;

                cuDoubleComplex gFWaveHH = make_cuDoubleComplex(vvTemp, 0.0);
                cuDoubleComplex complexTemp1 = make_cuDoubleComplex(horizontalTemp * cuCreal(gFWaveH), horizontalTemp * cuCimag(gFWaveH));

                green2nd[0] = cuCsub(cuCsub(gFWaveHH, gFWave), complexTemp1);

                complexTemp1 = make_cuDoubleComplex(2.0 * xBar * oneOverDCube, 0.0);

               
                green2nd[1] = cuCadd(complexTemp1, gFWaveH) ;
             
               cuDoubleComplex gFWaveVV = make_cuDoubleComplex(2.0 * yBar * oneOverDCube - 2.0 * oneOverDTemp, 0.0);

                green2nd[2] = cuCadd(gFWaveVV, gFWave);
        
            }
        }

    }

    /*
    __host__ __device__
    void  CalculateFieldField(cuDoubleComplex* greenXyz1st, cuDoubleComplex* greenXyz2nd = nullptr)
    {

        cuDoubleComplex greenHRV1st[3];
        cuDoubleComplex greenHRV2nd[3];


        double Scalor = this->nonDimensionData.waveNumber;
        double ScalorTwo = Scalor * Scalor;

        if (greenXyz2nd != nullptr)
        {
            this->CalculateInfinityGFNondimension(this->nonDimensionData.horizontalDistanceR, this->nonDimensionData.verticalDistanceV, greenHRV1st, greenHRV2nd);
        }
        else
        {
            this->CalculateInfinityGFNondimension(this->nonDimensionData.horizontalDistanceR, this->nonDimensionData.verticalDistanceV, greenHRV1st);
        }

        greenXyz1st[0] =   make_cuDoubleComplex(-Scalor* greenHRV1st[0].x, -Scalor*greenHRV1st[0].y );
        greenXyz1st[1] =   make_cuDoubleComplex(-ScalorTwo*this->nonDimensionData.xDirection * greenHRV1st[1].x, -ScalorTwo * this->nonDimensionData.xDirection* greenHRV1st[1].y);
        greenXyz1st[2] =   make_cuDoubleComplex(-ScalorTwo*this->nonDimensionData.yDirection * greenHRV1st[1].x, -ScalorTwo * this->nonDimensionData.yDirection * greenHRV1st[1].y);
        greenXyz1st[3] =   make_cuDoubleComplex(-ScalorTwo*greenHRV1st[2].x, -ScalorTwo * greenHRV1st[2].y);


        if (greenXyz2nd != nullptr)
        {

            double oneOverHTemp = 1.0 / this->nonDimensionData.horizontalDistanceR;
            double oneOverDtemp = 1.0 / this->nonDimensionData.distanceImagePoint;

            double oneOverDtempCube = oneOverDtemp* oneOverDtemp* oneOverDtemp;

            double k3 = Scalor * ScalorTwo;

            if (this->nonDimensionData.horizontalDistanceR <= ProgramConstantModule::distanceTolerance)
            {
                for (int i = 0; i < 5; i++)
                {
                    greenXyz2nd[i] = make_cuDoubleComplex(0.0,0.0);
                }
                double gFWaveTemp1 = 2.0 * this->nonDimensionData.verticalDistanceV * oneOverDtempCube - 2.0 * oneOverDtemp;
                cuDoubleComplex gFWaveH = cuCadd(this->lHData.paraLH, this->lHData.paraWH);

                greenXyz2nd[5].x = gFWaveTemp1 + gFWaveH.x;
                greenXyz2nd[5].y =   gFWaveH.y;

            }
            else
            {
            
                const double x = this->nonDimensionData.xDirection;
                const double y = this->nonDimensionData.yDirection; 
                const double xx = x * x;
                const double xy = x* y;
                const double yy = y *y;

                cuDoubleComplex gFWaveTemp1, gFWaveTemp2;
                    
                    
                gFWaveTemp1.x = xx * greenHRV2nd[0].x;
                gFWaveTemp1.y = xx * greenHRV2nd[0].y;

                gFWaveTemp2.x = yy * oneOverHTemp * greenHRV1st[1].x;
                gFWaveTemp2.y = yy * oneOverHTemp * greenHRV1st[1].y;
          

           
                greenXyz2nd[0].x = -k3 * (gFWaveTemp1.x + gFWaveTemp2.x);  //---------------xx---------------//
                greenXyz2nd[0].y = -k3 * (gFWaveTemp1.y + gFWaveTemp2.y);  //---------------xx---------------//




                gFWaveTemp1.x = -oneOverHTemp * greenHRV1st[1].x;
                gFWaveTemp1.y = -oneOverHTemp * greenHRV1st[1].y;
              
                greenXyz2nd[1].x = -k3 * xy * (greenHRV2nd[0].x + gFWaveTemp1.x); //---------------xy---------------//
                greenXyz2nd[1].y = -k3 * xy * (greenHRV2nd[0].y + gFWaveTemp1.y);//---------------xy---------------//


 
                greenXyz2nd[2].x =  -k3 * x * greenHRV2nd[1].x;   //---------------xz---------------//
                greenXyz2nd[2].y = - k3 * x * greenHRV2nd[1].y;   //---------------xz---------------//
           

                greenXyz2nd[3].x = -k3 * (yy * greenHRV2nd[0].x + xx * oneOverHTemp * greenHRV1st[1].x);//---------------yy---------------//
                greenXyz2nd[3].y = -k3 * (yy * greenHRV2nd[0].y + xx * oneOverHTemp * greenHRV1st[1].y);//---------------yy---------------//
             
                greenXyz2nd[4].x = -k3 * y * greenHRV2nd[1].x;  //---------------yz---------------//
                greenXyz2nd[4].y = -k3 * y * greenHRV2nd[1].y;  //---------------yz---------------//

                greenXyz2nd[5].x = -k3 * greenHRV2nd[2].x;//---------------zz---------------//
             
                greenXyz2nd[5].y = -k3 * greenHRV2nd[2].y;//---------------zz---------------//
        }

               


        }
 



    }

    __host__ __device__
    void CalculateFieldSource(cuDoubleComplex* greenXyz1st, cuDoubleComplex* greenXyz2nd = nullptr)
    {
        this->CalculateFieldField(greenXyz1st, greenXyz2nd);

        if (greenXyz2nd != nullptr)
        {
            
            greenXyz2nd[0].x = -greenXyz2nd[0].x;
            greenXyz2nd[0].y = -greenXyz2nd[0].y;
                
            greenXyz2nd[1].x = -greenXyz2nd[1].x;
            greenXyz2nd[1].y = -greenXyz2nd[1].y;

            greenXyz2nd[3].x = -greenXyz2nd[3].x;
            greenXyz2nd[3].y = -greenXyz2nd[3].y;
          
        }


    }

    __host__ __device__
    void CalculateSourceSource(cuDoubleComplex* greenXyz1st, cuDoubleComplex* greenXyz2nd)
    {
        this->CalculateFieldField(greenXyz1st, greenXyz2nd);


        greenXyz1st[1].x = - greenXyz1st[1].x;
        greenXyz1st[1].y = - greenXyz1st[1].y;
        greenXyz1st[2].x = - greenXyz1st[2].x;
        greenXyz1st[2].y = - greenXyz1st[2].y;
 
    }

    */
};
#endif

