//-------------------------------------------------------------------------------------------------------
// The MIT License (MIT)
//
// Copyright (c) 2021 Yoshiya Usui
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//-------------------------------------------------------------------------------------------------------
#ifndef DBLDEF_OBSERVED_DATA
#define DBLDEF_OBSERVED_DATA

#include <vector>
#include <complex>

#include "ObservedDataStationPoint.h"
#include "ObservedDataStationMT.h"
#include "ObservedDataStationApparentResistivityAndPhase.h"
#include "ObservedDataStationHTF.h"
#include "ObservedDataStationVTF.h"
#include "ObservedDataStationPT.h"
#include "ObservedDataStationNMT.h"
#include "ObservedDataStationNMT2.h"
#include "ObservedDataStationNMT2ApparentResistivityAndPhase.h"
#include "AdditionalOutputPoint.h"
#include "Forward3D.h"
#include "CommonParameters.h"
#include "MeshDataTetraElement.h"
#include "FemticHDF5CalcTypes.h"

// Class of observed data
class ObservedData{

public:
	// Return the the instance of the class
	static ObservedData* getInstance();

	// Type IDs of observed data
	enum typeID{
		MT=0,
		HTF,
		VTF,
		PT,
		NMT,
		NMT2,
		APP_RES_AND_PHS,
		NMT2_APP_RES_AND_PHS,
	};

	// Input mesh data from "observe.dat"
	void inputObservedData();

	// Input data of distortion matrix from "distortion_iterX.dat"
	void inputDistortionMatrixData();

	// Get total number of different frquencies
	int getTotalNumberOfDifferenetFrequencies() const;

	// Get total number of stations of all types. Always available, unlike the
	// per-type getNumStations*() accessors further down (_HDF5_OUT only);
	// used by the zero-run summary (INV_METHOD = -1). Added 2026-11-10 by
	// Volker Rath (DIAS) with the help of Claude Sonnet 5.5 (Anthropic).
	int getTotalNumberOfStations() const
	{
		return m_numStationsMT + m_numStationsApparentResistivityAndPhase
			+ m_numStationsHTF + m_numStationsVTF + m_numStationsPT
			+ m_numStationsNMT + m_numStationsNMT2
			+ m_numStationsNMT2ApparentResistivityAndPhase;
	}

	// Get frequency value
	double getFrequencyValue( const int num ) const;

	// Find element including each station
	void findElementIncludingEachStation();

	// Calulate EM field of all stations
	void calculateEMFieldOfAllStations( const Forward3D* const ptrForward3D, const double freq, const int iPol, const int ifreq );

	// Calulate response function of all stations
	void calculateResponseFunctionOfAllStations( const int freqIDAmongThisPE );

	// Initialize response functions and errors of all stations
	void initializeResponseFunctionsAndErrorsOfAllStations();

	// Allocate memory for the calculated values and errors of all stations after setting up frequencies calculated by this PE, at which observed value exists
	void allocateMemoryForCalculatedValuesOfAllStations();

	// Output calculated values of all stations
	void outputCalculatedValuesOfAllStations() const;

	// Cache and restore calculated response state for the selected ABIC trial.
	bool supportsSelectedTrialForwardResponseCache() const;
	bool hasSelectedTrialForwardResponseCache() const;
	void cacheSelectedTrialForwardResponse();
	void restoreSelectedTrialForwardResponseCache();
	void clearSelectedTrialForwardResponseCache();

	// Calulate right-hand side vectors consisting of interpolator vectors
	void calculateInterpolatorVectors( Forward3D* const ptrForward3D, const double freq );

	// Calulate sensitivity matrix
	void calculateSensitivityMatrix( const std::complex<double>* const derivativesOfEMFieldExPol, const std::complex<double>* const derivativesOfEMFieldEyPol,
		const double freq, const int nModel, double* const sensitivityMatrix ) const;

	// Calculate data vector of this PE
	void calculateResidualVectorOfDataThisPE( double* const vector ) const;

	// Calculate residual vector of one frequency, written from vector[offset] on
	void calculateResidualVectorOfOneFrequency( const int ifreq, const int offset, double* const vector ) const;

	// Get number of interpolator vectors
	int getNumInterpolatorVectors() const;

	// Get total number of observed data
	int getNumObservedDataThisPETotal() const;

	// Get number of observed data
	int getNumObservedDataThisPE( const int ifreq ) const;

	// Get number of observed data accumulated
	int getNumObservedDataThisPEAccumulated( const int num ) const;

	// Increment number of interpolator vectors
	int incrementNumInterpolatorVectors();

	// Multiply inputed matrix by scaled data values and output new vector
	void multiplyMatrixByScaledData( const int nRow, const double* const matIn, const double* const vecIn, double* vecOut ) const;

	// Calculate frequencies treated by thie PE
	void calcFrequenciesCalculatedByThisPE();

	// Get Total number of frequencies calculated by this PE
	int getNumOfFrequenciesCalculatedByThisPE() const;
		
	// Get IDs of Frequencies calculated by this PE
	int getIDsOfFrequenciesCalculatedByThisPE( const int num ) const;
		
	// Get values of Frequencies calculated by this PE
	double getValuesOfFrequenciesCalculatedByThisPE( const int num ) const;

	// Calculate error sum of squares
	double calculateErrorSumOfSquaresThisPE() const;

	// Calculate sum of squares of distortion matrix complexity
	double calculateSumSquareOfDistortionMatrixComplexity() const;

	// Calculate sum of squares of distortion matrix gains
	double calculateSumSquareOfDistortionMatrixGains() const;

	// Calculate sum of squares of distortion matrix rotations
	double calculateSumSquareOfDistortionMatrixRotations() const;

	// Get total number of the distortion parameters whose value is not fixed
	int getNumDistortionParamsNotFixed() const;

#ifdef _HDF5_JAC
	// --- HDF5 output accessors (ported from femtic_v4_src, 2026-08-21) ---
	// Collect data-error (SD) vector in same slot order as residual vector
	void collectErrorVectorOfDataThisPE( double* const vector ) const;

#endif // _HDF5_JAC

#ifdef _HDF5_OUT
	int getNumStationsMT() const { return m_numStationsMT; }
	int getNumStationsApparentResistivityAndPhase() const { return m_numStationsApparentResistivityAndPhase; }
	int getNumStationsHTF() const { return m_numStationsHTF; }
	int getNumStationsVTF() const { return m_numStationsVTF; }
	int getNumStationsPT()  const { return m_numStationsPT;  }
	int getNumStationsNMT() const { return m_numStationsNMT; }
	int getNumStationsNMT2() const { return m_numStationsNMT2; }
	int getNumStationsNMT2ApparentResistivityAndPhase() const { return m_numStationsNMT2ApparentResistivityAndPhase; }

	const ObservedDataStationMT& getStationMT(const int i) const { return m_observedStationMT[i]; }
	const ObservedDataStationApparentResistivityAndPhase& getStationApparentResistivityAndPhase(const int i) const { return m_observedStationApparentResistivityAndPhase[i]; }
	const ObservedDataStationHTF& getStationHTF(const int i) const { return m_observedStationHTF[i]; }
	const ObservedDataStationVTF& getStationVTF(const int i) const { return m_observedStationVTF[i]; }
	const ObservedDataStationPT&  getStationPT (const int i) const { return m_observedStationPT[i];  }
	const ObservedDataStationNMT& getStationNMT(const int i) const { return m_observedStationNMT[i]; }
	const ObservedDataStationNMT2& getStationNMT2(const int i) const { return m_observedStationNMT2[i]; }
	const ObservedDataStationNMT2ApparentResistivityAndPhase& getStationNMT2ApparentResistivityAndPhase(const int i) const { return m_observedStationNMT2ApparentResistivityAndPhase[i]; }

	// --- results_iterN.h5 support (added 2026-09-13) ---
	// Collect this PE's calculated response values across every station
	// type, for the frequencies this PE actually computed. Called on EVERY
	// PE (not just PE 0) -- see the MPI_Gatherv in AnalysisControl.cpp that
	// merges these onto PE 0 before results_iterN.h5's /data group is
	// written, and FemticHDF5CalcTypes.h for why this has no HDF5/MPI
	// dependency of its own.
	void collectCalculatedValuesForHDF5( std::vector<FemticHDF5CalcRow>& rows ) const;

	// Collect the same distortion-parameter values written by
	// outputDistortionParams() (distortion_iterN.dat) into POD rows, so
	// OutputHDF5.cpp can also embed them in results_iterN.h5's /distortion
	// group. PE-0-only, like outputDistortionParams() itself -- no MPI
	// involved, unlike collectCalculatedValuesForHDF5() above.
	void collectDistortionParamsForHDF5( std::vector<FemticHDF5DistortionRow>& rows ) const;

#endif // _HDF5_OUT

	// Get types of distortion parameters whose value is not fixed
	int getTypesOfDistortionParamsNotFixed( const int iParamsNotFixed ) const;

	// Copy the distortion parameters not fixed to vector
	void copyDistortionParamsNotFixedToVector( double* vector ) const;

	// Copy previous distortion parameters not fixed to vector
	void copyDistortionParamsNotFixedPreToVector( double* vector ) const;

	// Copy current distortion parameters to previous values
	void copyDistortionParamsCurToPre() const;

	// Copy current distortion parameters to pwk1 during the ABIC minimization
	void copyDistortionParamsCurToPWK1() const;
	void copyDistortionParamsCurToPWK2() const;
	void copyDistortionParamsPWK2ToPWK1() const;
	void copyDistortionParamsPWK2ToPWK3() const;
	void copyDistortionParamsPWK3ToPWK2() const;
	void copyDistortionParamsPWK1ToPWK3() const;
	void copyDistortionParamsPWK1ToCur() const;

	// Calculate full updated values of distortion parameters
	void calcDistortionParamsUpdatedFullFromIncrements( const double* const distortionParamIncre );

	// Update distortion parameters
	void updateDistortionParams();

	// Output distortion parametersto file
	void outputDistortionParams( const int iterNum ) const;

	// Output information of locations of observed stations to vtk file
	void outputLocationsOfObservedStationsToVtk() const;

	// Output induction arrow to vtk file
	void outputInductionArrowToVtk( const int iterNum ) const;

	// Find and return frequency IDs from frequency value
	int getFreqIDs( const double freq ) const;

private:
	// Constructer
	ObservedData();

	// Destructer
	~ObservedData();

	// Copy constructer
	ObservedData(const ObservedData& rhs);

	// Copy assignment operator
	ObservedData& operator=(const ObservedData& rhs);

	// Number of all stations
	int m_numAllStations;

	// Number of usual MT stations
	int m_numStationsMT;

	// Number of usual apparent resistivity and phase stations
	int m_numStationsApparentResistivityAndPhase;

	// Number of HTF stations
	int m_numStationsHTF;

	// Number of VTF stations
	int m_numStationsVTF;

	// Number of PT stations
	int m_numStationsPT;

	// Number of NMT (line) stations
	int m_numStationsNMT;

	// Number of NMT (triangle area) stations
	int m_numStationsNMT2;

	// Number of NMT (triangle area) stations using apparent resistivity and phase stations
	int m_numStationsNMT2ApparentResistivityAndPhase;

	// Number of additional output points
		int m_numAdditionalOutputPoint;

	// Number of interpolator vectors
	int m_numInterpolatorVectors;

	// Map : key = station ID, value = Types of stations
	std::map<int,int> m_stationID2type;

	// Map : key = station ID, value = IDs among each station type of all stations
	std::map<int,int> m_stationID2IDAmongEachStationType;

	// All frequencies for which observed data exists
	std::vector<double> m_frequencyAll;

	// Total number of frequencies calculated by this PE
	int m_numOfFrequenciesCalculatedByThisPE;
		
	// IDs of frequencies calculated by this PE
	int* m_IDsOfFrequenciesCalculatedByThisPE;

	// Values of Frequencies calculated by this PE
	double* m_valuesOfFrequenciesCalculatedByThisPE;

	// Observed data of MT station
	ObservedDataStationMT* m_observedStationMT;

	// Observed data of apparent resistivity and phase stations
	ObservedDataStationApparentResistivityAndPhase* m_observedStationApparentResistivityAndPhase;

	// Observed data of HTF station
	ObservedDataStationHTF* m_observedStationHTF;

	// Observed data of VTF station
	ObservedDataStationVTF* m_observedStationVTF;

	// Observed data of PT station
	ObservedDataStationPT* m_observedStationPT;

	// Observed data of NMT station ( line )
	ObservedDataStationNMT* m_observedStationNMT;

	// Observed data of NMT station ( triangle area )
	ObservedDataStationNMT2* m_observedStationNMT2;

	// Observed data of NMT station ( triangle area ) using apparent resistivity and phase
	ObservedDataStationNMT2ApparentResistivityAndPhase* m_observedStationNMT2ApparentResistivityAndPhase;

	// Additional output points
		AdditionalOutputPoint* m_additionalOutputPoint;

	// Number of data
	int* m_numObservedDataThisPEAccumulated;

	// Types of distortion parameters whose value is not fixed
	std::vector<int> m_typesOfDistortionParamsNotFixed;

	// Add new frequency to the array of all frequencies for which observed data exists after checking 
	// wheter inputed frequency have not been contained
	void checkAndAddNewFrequency( const double freq );

	// Check whether magnetic field value of the specified station is used to calculate response functions of the specified frequency
	bool isUseMagneticFieldOfTheStation( const double freq, const int staID );

	// Get instance of the station where magnetic field is observed
	ObservedDataStationPoint* getInstanceOfMagneticStation( const int IDOfMagSta ) const;

	// Calculate total number of components of distortion parameters whose value is not fixed
	void calcNumDistortionParamsNotFixed();

};

#endif
