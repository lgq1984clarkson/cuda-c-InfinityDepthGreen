#ifndef ProgramConstant_CUH
#define ProgramConstant_CUH
 

#include <cuda_runtime.h>

struct  ProgramConstantModule
{

	static constexpr double pIConstant = 3.1415926535897932384626433832795;
	static constexpr double gravityConstant = 9.806550;
	static constexpr double gistantTolerance = 1.0E-6;
	static constexpr double globalTolerance = 1.0e-13;
	static constexpr double oneOverPi = 1.0 / pIConstant;
	static constexpr double m2PIConstant = 2.0 * pIConstant;
	static constexpr double distanceTolerance = 1.0e-6;
	static constexpr int   maxIteration = 100;
 


};



#endif
