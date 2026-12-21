//-------------------------------------------------------------------------------------------------------
// The MIT License (MIT)
//
// Original FEMTIC source:
// Copyright (c) 2021 Yoshiya Usui
//
// FEMTIC-DABIC modifications and extensions:
// Copyright (c) 2025-2026 Han Song
//
// HDF5 support by Volker Rath (DIAS; 2026-08-21 to 2026-09-14).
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
#include "Inversion.h"
#include <algorithm>
#include <limits>
#include <new>
#include "ObservedData.h"
#include "AnalysisControl.h"
#include "OutputFiles.h"
#include "ResistivityBlock.h"
#include "RougheningMatrix.h"
#include "ComplexSparseMatrix.h"
#include "MeshDataBrickElement.h"
#ifdef _HDF5_JAC
#include "OutputHDF5.h"
#endif // _HDF5_JAC
#ifdef _HDF5_JAC
#ifdef _LINUX
#include <unistd.h>
#endif // _LINUX
#endif // _HDF5_JAC
#include <sstream>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <utility>
#include <vector>

#include "mkl_lapacke.h"
#include "mpi.h"

// Default constructer
Inversion::Inversion():
	m_numModel(0),
	m_numData(0),
	alphawithmaxc(0.0),
	determinant(0.0),
	m_sensitivityScalarValues(NULL)
{
	for( int i = 0; i < 2; ++i ){
		m_derivativesOfEMField[i] = NULL;
	}
}

// Constructor
Inversion::Inversion( const int nModel, const int nData ):
	m_numModel(nModel),
	m_numData(nData),
	m_sensitivityScalarValues(NULL)
{
	for( int i = 0; i < 2; ++i ){
		m_derivativesOfEMField[i] = NULL;
	}
}

// Destructor
Inversion::~Inversion(){

	for( int i = 0; i < 2; ++i ){
		if( m_derivativesOfEMField[i] != NULL ){
			delete [] m_derivativesOfEMField[i];
			m_derivativesOfEMField[i] = NULL;
		}
	}
	
	if( m_sensitivityScalarValues != NULL ){
		delete [] m_sensitivityScalarValues;
		m_sensitivityScalarValues = NULL;
	}

}

// Calculate derivatives of EM field
void Inversion::calculateDerivativesOfEMField( Forward3D* const ptrForward3D, const double freq, const int iPol ){

	ObservedData* const ptrObservedData = ObservedData::getInstance();
	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();
	const ResistivityBlock* const ptrResistivityBlock = ResistivityBlock::getInstance();

	const int numEquationFinallySolved = ptrForward3D->getNumOfEquationFinallySolved();;
	const int numInterpolatorVectors = ptrObservedData->getNumInterpolatorVectors();
	const int nBlkNotFixed = ptrResistivityBlock->getNumResistivityBlockNotFixed();

	//-------------------------------------------------------------------------
	// Calculate right-hand-side vectors consisting of interpolator vectors.
	//-------------------------------------------------------------------------
	OutputFiles::m_logFile << "# Calculate right-hand-side vectors consisting of interpolator vectors." << ptrAnalysisControl->outputElapsedTime() << std::endl;
	ptrObservedData->calculateInterpolatorVectors( ptrForward3D, freq );

	//--------------------------------------------------------------------------------
	// Solve phase for right-hand side vectors consisting of interpolator vectors ---
	//--------------------------------------------------------------------------------

	// Solution vectors of 3D forward computation for right-hand sides vectors consisting of interpolator vectors
	std::complex<double>* solutionForInterpolatorVectors = new std::complex<double>[static_cast<long long>(numEquationFinallySolved) * static_cast<long long>(numInterpolatorVectors)];

	OutputFiles::m_logFile << "# Solve phase of matrix solver for right-hand sides consisting of interpolator vectors." << ptrAnalysisControl->outputElapsedTime() << std::endl;
	ptrForward3D->solvePhaseForRhsConsistingInterpolatorVectors( numInterpolatorVectors, solutionForInterpolatorVectors );

	//--------------------------------------
	// Calculate derivatives of EM field ---
	//--------------------------------------
	if( m_derivativesOfEMField[iPol] != NULL ){
		delete [] m_derivativesOfEMField[iPol];
		m_derivativesOfEMField[iPol] = NULL;
	}
	if( numInterpolatorVectors <= 0 ){
		OutputFiles::m_logFile << "Error : Number of interpolator vectors is less than or equal to zero. numInterpolatorVectors = " << numInterpolatorVectors << std::endl;
		exit(1);
	}
	if( nBlkNotFixed <= 0 ){
		OutputFiles::m_logFile << "Error : Number of resistivity blocks whose values are not fixed is less than or equal to zero. nBlkNotFixed = " << nBlkNotFixed << std::endl;
		exit(1);
	}

	const long long numComps = static_cast<long long>(numInterpolatorVectors) * static_cast<long long>(nBlkNotFixed);
	m_derivativesOfEMField[iPol] = new std::complex<double>[numComps];
	for( long long i = 0; i < numComps; ++i ){
		m_derivativesOfEMField[iPol][i] = std::complex<double>(0.0, 0.0);// Initialize
	}

	OutputFiles::m_logFile << "# Calculate derivatives of EM field." << ptrAnalysisControl->outputElapsedTime() << std::endl;
	ptrForward3D->calculateDerivativesOfEMField( numInterpolatorVectors, solutionForInterpolatorVectors, m_derivativesOfEMField[iPol] );

	delete [] solutionForInterpolatorVectors;
	
}

// Calculate sensitivity matrix
void Inversion::calculateSensitivityMatrix( const int freqIDAmongThisPE, const double freq ){

	const ObservedData* const ptrObservedData = ObservedData::getInstance();
	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();
	const ResistivityBlock* const ptrResistivityBlock = ResistivityBlock::getInstance();

	const int numDataThisPE = ptrObservedData->getNumObservedDataThisPE(freqIDAmongThisPE);
	const int freqIDGlobal = ptrObservedData->getIDsOfFrequenciesCalculatedByThisPE(freqIDAmongThisPE);
	//const int numModel = ptrResistivityBlock->getNumResistivityBlockNotFixed();
	const int numModel = getNumberOfModel();
	const double sensitivityMatrixStartSec = ptrAnalysisControl->getElapsedTimeInSeconds();

	//-------------------------------------------
	// Allocate memory for sensitivity matrix ---
	//-------------------------------------------
	if( numDataThisPE <= 0 ){
		OutputFiles::m_logFile << "Error : Number of data of this PE is less than or equal to zero. numDataThisPE = " << numDataThisPE << std::endl;
		exit(1);
	}
	if( numModel <= 0 ){
		OutputFiles::m_logFile << "Error : Number of model is less than or equal to zero. numModel = " << numModel << std::endl;
		exit(1);
	}
	const long long numComps = static_cast<long long>(numDataThisPE) * static_cast<long long>(numModel);
	double* sensitivityMatrix = new double[numComps];
	for( long long i = 0; i < numComps; ++i ){
		sensitivityMatrix[i] = 0.0;// Initialize
	}

	OutputFiles::m_logFile << "# Calculate sensitivity matrix of frequency " << freq << "[Hz]." << ptrAnalysisControl->outputElapsedTime() << std::endl;
	ptrObservedData->calculateSensitivityMatrix( m_derivativesOfEMField[0], m_derivativesOfEMField[1], freq, numModel, sensitivityMatrix );

	// DISTORTION_SCHEDULE: in a step that holds the distortion fixed, its
	// columns get zero weight. The distortion weights of the roughness matrix
	// are not coupled to resistivity, so the resistivity update is the one
	// obtained without distortion unknowns.
	// Added by Volker Rath (DIAS) with the help of Claude Sonnet 5.5
	// (Anthropic), 2026-11-27.
	if( ptrAnalysisControl->isDistortionHeld() ){
		const int numBlockNotFixed = ptrResistivityBlock->getNumResistivityBlockNotFixed();
		for( long long idat = 0; idat < numDataThisPE; ++idat ){
			double* const row = sensitivityMatrix + idat * numModel;
			std::fill( row + numBlockNotFixed, row + numModel, 0.0 );
		}
	}
	
	// Release memory of derivatives of EM field
	for( int i = 0; i < 2; ++i ){
		if( m_derivativesOfEMField[i] != NULL ){
			delete[] m_derivativesOfEMField[i];
			m_derivativesOfEMField[i] = NULL;
		}
	}

#ifdef _DEBUG_WRITE
	std::cout << "sensitivity matrix. freq = " << freq << std::endl;
	for( int idat = 0; idat < numDataThisPE; ++idat ){
		for( int imdl = 0; imdl < numModel; ++imdl ){
			std::cout << "idat, imdl, val " << idat << " " <<  imdl << " " << sensitivityMatrix[imdl+idat*numModel] << std::endl;
		}
	}
#endif

	//-------------------------------------------------
	// Write sensitivity matrix to out-of-core file ---
	//-------------------------------------------------
	std::ostringstream fileName;
	fileName << "sensMatFreq" << freqIDGlobal;
	//std::ofstream outputFile(fileName.str().c_str(), std::ios::out|std::ios::binary|std::ios::trunc);
	//if( outputFile.fail() ){
	//	OutputFiles::m_logFile << "File open error !! : " << fileName.str() << std::endl;
	//	exit(1);
	//}

	OutputFiles::m_logFile << "# Sensitivity matrix of frequency " << freq << "[Hz] is saved in the out-of-core file " << fileName.str() << "." << std::endl;
	FILE* fp = NULL;
	fp = fopen( fileName.str().c_str(), "wb" );
	if( fp == NULL ){
		OutputFiles::m_logFile << "File open error !! : " << fileName.str() << std::endl;
		exit(1);
	}

	fwrite( &numDataThisPE, sizeof(int), 1, fp );
	fwrite( &numModel, sizeof(int), 1, fp );
	fwrite( sensitivityMatrix, sizeof(double), static_cast<long long>(numDataThisPE) * static_cast<long long>(numModel), fp );
	fclose( fp );
	OutputFiles::m_logFile << "# Timing sensitivity-matrix write stage. Frequency : " << freq
						   << " [Hz], elapsed : "
						   << ptrAnalysisControl->getElapsedTimeInSeconds() - sensitivityMatrixStartSec
						   << " sec." << std::endl;

	//---------------------------------------------
	//--- Calculate scaled sensitivity values ---
	//---------------------------------------------
	if( ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY)
		|| true // always accumulate -- see the matching allocation-site
		        // comment in AnalysisControl.cpp (2026-09-14) for why this
		        // is now unconditional
		){// if output sensitivity, HDF5 model output, or the sensitivity .dat files

		const int nBlkTotal = ptrResistivityBlock->getNumResistivityBlockTotal();
		for( int iblk = 0; iblk < nBlkTotal; ++iblk ){
			if( ptrResistivityBlock->isFixedResistivityValue( iblk ) ){
				continue;
			}
			const int imdl = ptrResistivityBlock->getModelIDFromBlockID(iblk);
			for( int idat = 0; idat < numDataThisPE; ++idat ){
				const long long index = static_cast<long long>(imdl) + static_cast<long long>(idat) * static_cast<long long>(numModel);
				m_sensitivityScalarValues[imdl] += std::abs( sensitivityMatrix[index] ); //0525
			}
		}

		//MPI_Allreduce( sensitivityScalarValuesThisPE, m_sensitivityScalarValues, numModel, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

	}

#ifdef _HDF5_OUT
	// --- Data-misfit gradient ---
	// Add J^T r of this frequency. J and r are both divided by the data SD.
	// The residuals belong to the model being linearised: they were computed
	// by calculateResponseFunctionOfAllStations(), or restored from the
	// selected line-search trial. Distortion columns are skipped.
	// Added by Volker Rath (DIAS) with the help of Claude Sonnet 5.5
	// (Anthropic), 2026-12-16.
	if( ptrAnalysisControl->isHDF5ResultsActive() ){
		// Only this frequency: the data IDs of later ones are not yet set.
		std::vector<double> residual( numDataThisPE, 0.0 );
		ptrObservedData->calculateResidualVectorOfOneFrequency( freqIDAmongThisPE, 0, residual.data() );
		const int numBlockNotFixed = static_cast<int>( m_JtrThisPE.size() );
		for( int idat = 0; idat < numDataThisPE; ++idat ){
			const double* const row = sensitivityMatrix + static_cast<long long>(idat) * numModel;
			const double res = residual[idat];
			for( int imdl = 0; imdl < numBlockNotFixed; ++imdl ){
				m_JtrThisPE[imdl] += row[imdl] * res;
			}
		}
	}
#endif // _HDF5_OUT

	delete [] sensitivityMatrix;

#ifdef _DEBUG_WRITE
	std::cout << "read binary file and write agein." << std::endl;
	fp = fopen( fileName.str().c_str(), "rb" );
	if( fp == NULL ){
		OutputFiles::m_logFile << "File open error !! : " << fileName.str() << std::endl;
		exit(1);
	}

	int ndata(0);
	int nmodel(0);
	fread( &ndata, sizeof(int), 1, fp );
	fread( &nmodel, sizeof(int), 1, fp );

	double* temp = new double[ numDataThisPE * numModel ];
	fread( temp, sizeof(double), ndata * nmodel, fp );

	for( int idat = 0; idat < ndata; ++idat ){
		for( int imdl = 0; imdl < nmodel; ++imdl ){
			std::cout << "idat, imdl, val " << idat << " " <<  imdl << " " << temp[imdl+idat*numModel] << std::endl;
		}
	}

	fclose( fp );
#endif

}

// Allocate memory for  sensitivity values
void Inversion::allocateMemoryForSensitivityScalarValues(){

	//const int numModel = ( ResistivityBlock::getInstance() )->getNumResistivityBlockNotFixed();
	const int numModel = getNumberOfModel();

	if( m_sensitivityScalarValues != NULL ){
		delete [] m_sensitivityScalarValues;
		m_sensitivityScalarValues = NULL;
	}

	m_sensitivityScalarValues = new double[ numModel ];

	for( int i = 0; i < numModel; ++i ){
		m_sensitivityScalarValues[i] = 0.0;
	}

#ifdef _HDF5_OUT
	// Reset together with the sensitivities, i.e. at every retrial
	m_JtrThisPE.assign( ResistivityBlock::getInstance()->getNumResistivityBlockNotFixed(), 0.0 );
#endif // _HDF5_OUT
	
}

// Release memory of sensitivity values
void Inversion::releaseMemoryOfSensitivityScalarValues(){

	if( m_sensitivityScalarValues != NULL ){
		delete [] m_sensitivityScalarValues;
		m_sensitivityScalarValues = NULL;
	}

}

// Output scalar sensitivity values to vtk file
void Inversion::outputSensitivityScalarValuesToVtk(const int iterNum) const{
	
	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();

	if( !ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY ) &&
		!ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY_DENSITY ) ){
		return;
	}

	const double criteria = 1.0e-20;
	const double criteria1 = 1.0e-4;
	const double criteria2 = 1.0e+1;
	const int numModel = getNumberOfModel();
	double* sensitivityScalarValuesForOutput = new double[ numModel ];

#ifdef _DEBUG_WRITE
	// Get process ID and total process number
	//int myProcessID(0);
	//MPI_Comm_rank ( MPI_COMM_WORLD, &myProcessID );
	const int myProcessID = ptrAnalysisControl->getMyPE();
	for( int i = 0; i < numModel; ++i ){
		std::cout << "PE i m_sensitivityScalarValues : " << myProcessID << " " << i << " " << m_sensitivityScalarValues[i] << std::endl;
	}
#endif

	MPI_Allreduce( m_sensitivityScalarValues, sensitivityScalarValuesForOutput, numModel, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

#ifdef _DEBUG_WRITE
	for( int i = 0; i < numModel; ++i ){
		std::cout << "PE i sensitivityScalarValuesForOutput : " << myProcessID << " " << i << " " << sensitivityScalarValuesForOutput[i] << std::endl;
	}
#endif

	const MeshData* const ptrMeshData =ptrAnalysisControl->getPointerOfMeshData();
	const int nElem = ptrMeshData->getNumElemTotal();
	const ResistivityBlock* const ptrResistivityBlock = ResistivityBlock::getInstance();

	if( ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY ) ){// Output sensitivity
		OutputFiles::m_vtkFile << "SCALARS Sensitivity float" <<  std::endl;
		OutputFiles::m_vtkFile << "LOOKUP_TABLE default" <<  std::endl;

		double maxSensitivity(-1.0);
		for (int iElem = 0; iElem < nElem; ++iElem) {
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID(iElem);

			if (ptrResistivityBlock->isFixedResistivityValue(iblk)) {
			}
			else {
				const double a = (ptrResistivityBlock->calcVolumeOfBlock(iblk)) * 1.0e-9; //��mΪ��λ��ΪkmΪ��λ
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID(iblk);
				double sensitivity = fabs(sensitivityScalarValuesForOutput[imdl]);
				if (sensitivity > maxSensitivity) {
					maxSensitivity = sensitivity;
				}
			}
		}
		const double divMax = 1.0 / maxSensitivity;
		OutputFiles::m_logFile << "maxSensitivity : " << maxSensitivity << std::endl;



		std::ostringstream fileSensitivity;
		//fileName << "resistivity_model" << iterNum << ".dat";
		//fileName << "resistivity_model_iter" << iterNum << ".dat";
		fileSensitivity << "resistivity_block_iter" << 50+iterNum << ".dat";

		FILE* fp;
		if ((fp = fopen(fileSensitivity.str().c_str(), "w")) == NULL) {
			OutputFiles::m_logFile << "File open error !! : " << fileSensitivity.str() << std::endl;
			exit(1);
		}

		//const int numElemTotal = ptrMeshDataBrickElement->getNumElemTotal();
		const int numElemTotal = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getNumElemTotal();
		const int numBlkTotal = ptrResistivityBlock->getNumResistivityBlockTotal();
		fprintf(fp, "%10d%10d\n", numElemTotal, numBlkTotal);

		for (int iElem = 0; iElem < numElemTotal; ++iElem) {
			const int iBlk = ptrResistivityBlock->getBlockIDFromElemID(iElem);
			fprintf(fp, "%10d%10d\n", iElem, iBlk);
		}

		for (int iBlk = 0; iBlk < numBlkTotal; ++iBlk) {
			

			if (ptrResistivityBlock->isFixedResistivityValue(iBlk)) {
				OutputFiles::m_vtkFile << criteria << std::endl;
				fprintf(fp, "%10d%5s%15e%15e%15e%15e%10d\n", iBlk, "     ",
					criteria, 1.0e-20, 1.0e+20, 1.0, 1);
			}
			else {

				const double volume = (ptrResistivityBlock->calcVolumeOfBlock(iBlk)) * 1.0e-9; //��mΪ��λ��ΪkmΪ��λ
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID(iBlk);
				//OutputFiles::m_logFile << "ModelID:  " << imdl << ";  " << "BlockID:  " << iblk << std::endl;
				//double sensitivity = fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) );
				double sensitivity = fabs(sensitivityScalarValuesForOutput[imdl])/ volume;
				const int node0ID = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getNodesOfElements(iBlk + 5886, 0);
				float x0 = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getXCoordinatesOfNodes(node0ID);
				float y0 = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getYCoordinatesOfNodes(node0ID);
				float z0 = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getZCoordinatesOfNodes(node0ID);
				const int node6ID = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getNodesOfElements(iBlk + 5886, 6);
				float x1 = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getXCoordinatesOfNodes(node6ID);
				float y1 = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getYCoordinatesOfNodes(node6ID);
				float z1 = ((AnalysisControl::getInstance())->getPointerOfMeshData())->getZCoordinatesOfNodes(node6ID);
				if (fabs(x0) > 60.0 * 1000.0 || fabs(y0) > 60.0 * 1000.0 || fabs(z0) > 60.0 * 1000.0 || fabs(x1) > 60.0 * 1000.0 || fabs(y1) > 60.0 * 1000.0 || fabs(z1) > 60.0 * 1000.0) {
					sensitivity = 1.0;
				}

				/*if (sensitivity < criteria1) {
					sensitivity = criteria1;
				}
				if (sensitivity > criteria2) {
					sensitivity = criteria2;
				}*/
				//sensitivity = sensitivity * 100.0;
				fprintf(fp, "%10d%5s%15e%15e%15e%15e%10d\n", iBlk, "     ",
					sensitivity, 1.0e-20, 1.0e+20, 1.0, 0);
			}
		}

		fclose(fp);

		//double maxSensitivity(-1.0);
		for( int iElem = 0 ; iElem < nElem; ++iElem ){
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID( iElem );

			if( ptrResistivityBlock->isFixedResistivityValue( iblk ) ){
				OutputFiles::m_vtkFile << criteria << std::endl;
			}else{
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID( iblk );
				//OutputFiles::m_logFile << "ModelID:  " << imdl << ";  " << "BlockID:  " << iblk << std::endl;
				//double sensitivity = fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) );
				double sensitivity = fabs( sensitivityScalarValuesForOutput[imdl] );
				if( sensitivity < criteria ){
					sensitivity = criteria;
				}
				OutputFiles::m_vtkFile << sensitivity << std::endl;
				//if( sensitivity > maxSensitivity ){
				//	maxSensitivity = sensitivity;
				//}
			}
		}

		//divMax = 1.0 / maxSensitivity;

		OutputFiles::m_vtkFile << "SCALARS NormalizedSensitivity float" <<  std::endl;
		OutputFiles::m_vtkFile << "LOOKUP_TABLE default" <<  std::endl;

		for( int iElem = 0 ; iElem < nElem; ++iElem ){
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID( iElem );

			if( ptrResistivityBlock->isFixedResistivityValue( iblk ) ){
				OutputFiles::m_vtkFile << criteria << std::endl;
			}else{
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID( iblk );
				//double sensitivityNormalized = divMax * fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) );
				double sensitivityNormalized = divMax * fabs( sensitivityScalarValuesForOutput[imdl] );
				if( sensitivityNormalized < criteria ){
					sensitivityNormalized = criteria;
				}
				OutputFiles::m_vtkFile << sensitivityNormalized << std::endl;
			}
		}
	}

	if( ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY_DENSITY ) ){// Output sensitivity density
		OutputFiles::m_vtkFile << "SCALARS SensitivityDensity float" <<  std::endl;
		OutputFiles::m_vtkFile << "LOOKUP_TABLE default" <<  std::endl;

		double maxSensitivityDensity(-1.0);
		for( int iElem = 0 ; iElem < nElem; ++iElem ){
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID( iElem );

			if( ptrResistivityBlock->isFixedResistivityValue( iblk ) ){
				OutputFiles::m_vtkFile << criteria << std::endl;
			}else{
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID( iblk );
				const double volume = ptrResistivityBlock->calcVolumeOfBlock( iblk );
				//double sensitivityDensity = fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) ) / volume;
				double sensitivityDensity = fabs( sensitivityScalarValuesForOutput[imdl] ) / volume;
				if( sensitivityDensity < criteria ){
					sensitivityDensity = criteria;
				}
				OutputFiles::m_vtkFile << sensitivityDensity << std::endl;
				if( sensitivityDensity > maxSensitivityDensity ){
					maxSensitivityDensity = sensitivityDensity;
				}
			}
		}

		const double divMax = 1.0 / maxSensitivityDensity;

		OutputFiles::m_vtkFile << "SCALARS NormalizedSensitivityDensity float" <<  std::endl;
		OutputFiles::m_vtkFile << "LOOKUP_TABLE default" <<  std::endl;

		for( int iElem = 0 ; iElem < nElem; ++iElem ){
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID( iElem );

			if( ptrResistivityBlock->isFixedResistivityValue( iblk ) ){
				OutputFiles::m_vtkFile << criteria << std::endl;
			}else{
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID( iblk );
				const double volume = ptrResistivityBlock->calcVolumeOfBlock( iblk );
				//double sensitivityDensityNormalized = divMax * fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) ) / volume;
				double sensitivityDensityNormalized = divMax * fabs( sensitivityScalarValuesForOutput[imdl] ) / volume;
				if( sensitivityDensityNormalized < criteria ){
					sensitivityDensityNormalized = criteria;
				}
				OutputFiles::m_vtkFile << sensitivityDensityNormalized << std::endl;
			}
		}
	}

	delete [] sensitivityScalarValuesForOutput;
}

// Output scalar sensitivity values to binary file
void Inversion::outputSensitivityScalarValuesToBinary( const int interNum ) const{

	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();

	if( !ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY ) &&
		!ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY_DENSITY ) ){
		return;
	}

	const double criteria = 1.0e-20;
	const int numModel = getNumberOfModel();
	double* sensitivityScalarValuesForOutput = new double[ numModel ];

	MPI_Allreduce( m_sensitivityScalarValues, sensitivityScalarValuesForOutput, numModel, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );

	if( ptrAnalysisControl->getMyPE() != 0 ){// Only PE 0 output sensitivity
		delete [] sensitivityScalarValuesForOutput;
		return;
	}

	const MeshData* const ptrMeshData =ptrAnalysisControl->getPointerOfMeshData();
	const ResistivityBlock* const ptrResistivityBlock = ResistivityBlock::getInstance();
	const int nElem = ptrMeshData->getNumElemTotal();

	if( ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY ) ){// Output sensitivity
		std::ostringstream oss;
		oss << "Sensitivity.iter" << interNum;
		std::ofstream fout;

		// Output sensitivity
		fout.open( oss.str().c_str(), std::ios::out | std::ios::binary | std::ios::trunc );

		char line[80];
		std::ostringstream ossTitle;
		ossTitle << "Sensitivity";
		strcpy( line, ossTitle.str().c_str() );
		fout.write( line, 80 );

		strcpy( line, "part" );
		fout.write( line, 80 );

		int ibuf(1);
		fout.write( (char*) &ibuf, sizeof( int ) );

		if( ptrAnalysisControl->getTypeOfMesh() ==  MeshData::TETRA ){
			strcpy( line, "tetra4" );
		}
		else{
			strcpy( line, "hexa8" );
		}
		fout.write( line, 80 );

		double maxSensitivity(-1.0);
		for( int iElem = 0 ; iElem < nElem; ++iElem ){
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID( iElem );

			float dbuf(criteria);
			if( !ptrResistivityBlock->isFixedResistivityValue( iblk ) ){// Modifiable resistivity
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID( iblk );
				//dbuf = static_cast<float>( fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) ) );
				dbuf = static_cast<float>( fabs( sensitivityScalarValuesForOutput[imdl] ) );
				if( dbuf < criteria ){
					dbuf = criteria;
				}
				if( dbuf > maxSensitivity ){
					maxSensitivity = dbuf;
				}
			}
			fout.write( (char*) &dbuf, sizeof( float ) );
		}
		fout.close();

		const double divMax = 1.0 / maxSensitivity;

		// Output normalized sensitivity
		const std::string outputFileName = "Normalized"+oss.str();
		fout.open( outputFileName.c_str(), std::ios::out | std::ios::binary | std::ios::trunc );

		ossTitle.clear();
		ossTitle << "NormalizedSensitivity";
		strcpy( line, ossTitle.str().c_str() );
		fout.write( line, 80 );

		strcpy( line, "part" );
		fout.write( line, 80 );

		fout.write( (char*) &ibuf, sizeof( int ) );

		if( ptrAnalysisControl->getTypeOfMesh() ==  MeshData::TETRA ){
			strcpy( line, "tetra4" );
		}
		else{
			strcpy( line, "hexa8" );
		}
		fout.write( line, 80 );

		for( int iElem = 0 ; iElem < nElem; ++iElem ){
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID( iElem );

			float dbuf(criteria);
			if( !ptrResistivityBlock->isFixedResistivityValue( iblk ) ){// Modifiable resistivity
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID( iblk );
				//dbuf = static_cast<float>( divMax * fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) ) );
				dbuf = static_cast<float>( divMax * fabs( sensitivityScalarValuesForOutput[imdl] ) );
				if( dbuf < criteria ){
					dbuf = criteria;
				}
			}
			fout.write( (char*) &dbuf, sizeof( float ) );
		}

		fout.close();
	}

	if( ptrAnalysisControl->doesOutputToVTK( AnalysisControl::OUTPUT_SENSITIVITY_DENSITY ) ){// Output sensitivity density
		std::ostringstream oss;
		oss << "SensitivityDensity.iter" << interNum;
		std::ofstream fout;

		// Output sensitivity
		fout.open( oss.str().c_str(), std::ios::out | std::ios::binary | std::ios::trunc );

		char line[80];
		std::ostringstream ossTitle;
		ossTitle << "SensitivityDensity";
		strcpy( line, ossTitle.str().c_str() );
		fout.write( line, 80 );

		strcpy( line, "part" );
		fout.write( line, 80 );

		int ibuf(1);
		fout.write( (char*) &ibuf, sizeof( int ) );

		if( ptrAnalysisControl->getTypeOfMesh() ==  MeshData::TETRA ){
			strcpy( line, "tetra4" );
		}
		else{
			strcpy( line, "hexa8" );
		}
		fout.write( line, 80 );

		double maxSensitivityDensity(-1.0);
		for( int iElem = 0 ; iElem < nElem; ++iElem ){
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID( iElem );

			float dbuf(criteria);
			if( !ptrResistivityBlock->isFixedResistivityValue( iblk ) ){// Modifiable resistivity
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID( iblk );
				const double volume = ptrResistivityBlock->calcVolumeOfBlock( iblk );
				//dbuf = static_cast<float>( fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) ) / volume );
				dbuf = static_cast<float>( fabs( sensitivityScalarValuesForOutput[imdl] ) / volume );
				if( dbuf < criteria ){
					dbuf = criteria;
				}
				if( dbuf > maxSensitivityDensity ){
					maxSensitivityDensity = dbuf;
				}
			}
			fout.write( (char*) &dbuf, sizeof( float ) );
		}

		fout.close();

		const double divMax = 1.0 / maxSensitivityDensity;

		// Output normalized sensitivity
		const std::string outputFileName = "Normalized"+oss.str();
		fout.open( outputFileName.c_str(), std::ios::out | std::ios::binary | std::ios::trunc );

		ossTitle.clear();
		ossTitle << "NormalizedSensitivityDensity";
		strcpy( line, ossTitle.str().c_str() );
		fout.write( line, 80 );

		strcpy( line, "part" );
		fout.write( line, 80 );

		fout.write( (char*) &ibuf, sizeof( int ) );

		if( ptrAnalysisControl->getTypeOfMesh() ==  MeshData::TETRA ){
			strcpy( line, "tetra4" );
		}
		else{
			strcpy( line, "hexa8" );
		}
		fout.write( line, 80 );

		for( int iElem = 0 ; iElem < nElem; ++iElem ){
			const int iblk = ptrResistivityBlock->getBlockIDFromElemID( iElem );

			float dbuf(criteria);
			if( !ptrResistivityBlock->isFixedResistivityValue( iblk ) ){// Modifiable resistivity
				const int imdl = ptrResistivityBlock->getModelIDFromBlockID( iblk );
				const double volume = ptrResistivityBlock->calcVolumeOfBlock( iblk );
				//dbuf = static_cast<float>( divMax * fabs( sensitivityScalarValuesForOutput[imdl] * log10( ptrResistivityBlock->getResistivityValuesFromBlockID(iblk) ) ) / volume );
				dbuf = static_cast<float>( divMax * fabs( sensitivityScalarValuesForOutput[imdl] ) / volume );
				if( dbuf < criteria ){
					dbuf = criteria;
				}
			}
			fout.write( (char*) &dbuf, sizeof( float ) );
		}

		fout.close();
	}

	delete [] sensitivityScalarValuesForOutput;
}



void Inversion::setdeterminant(double value) {
	determinant = value;
}

double Inversion::getdeterminant() const {
	return determinant;
}

void Inversion::setdeterminantRTR(double value) {
	determinantRTR = value;
}

double Inversion::getdeterminantRTR() const {
	return determinantRTR;
}

void Inversion::setAlphawithmaxc(double value) {
	alphawithmaxc = value;
}

double Inversion::getAlphawithmaxc() const {
	return alphawithmaxc;
}

void Inversion::setrms(double value) {
	rms = value;
}

double Inversion::getrms() const {
	return rms;
}

double Inversion::getminABIC() const {
	return ABICmin;
}

void Inversion::setabic(const std::vector<double>& values) {
	abicVec = values;
}

const std::vector<double>& Inversion::getabic() const {
	return abicVec;
}

void Inversion::setmratio(double value) {
	mratio = value;
}

double Inversion::getmratio() const {
	return mratio;
}



// Calculate constraining matrix
void Inversion::calcConstrainingMatrix( DoubleSparseMatrix& constrainingMatrix ) const{

	const ObservedData* const ptrObservedData = ObservedData::getInstance();
	const int numDistortionParamsNotFixed = ptrObservedData->getNumDistortionParamsNotFixed();
	const int numResistivityBlockNotFixed = ( ResistivityBlock::getInstance() )->getNumResistivityBlockNotFixed();
	const int numModel = numResistivityBlockNotFixed + numDistortionParamsNotFixed;
	constrainingMatrix.setNumRowsAndColumns( numModel, numModel );

	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();
	const double factor1 = ptrAnalysisControl->getTradeOffParameterForResistivityValue();
	( ResistivityBlock::getInstance() )->calcRougheningMatrixDegeneratedForLaplacianFilter( constrainingMatrix, factor1 );

	const int nBlkNotFixed = ( ResistivityBlock::getInstance() )->getNumResistivityBlockNotFixed();
	int iMdl = nBlkNotFixed;

	if( ptrAnalysisControl->getTypeOfDistortion() == AnalysisControl::ESTIMATE_DISTORTION_MATRIX_DIFFERENCE ){
		// For distortion matrix components
		const double factor2 = ptrAnalysisControl->getTradeOffParameterForDistortionMatrixComplexity();
		for( int iParamsNotFixed = 0; iParamsNotFixed < numDistortionParamsNotFixed; ++iParamsNotFixed ){
			constrainingMatrix.setStructureAndAddValueByTripletFormat( iMdl, iMdl, factor2 ); 
			++iMdl;
		}
	}
	else if( ptrAnalysisControl->getTypeOfDistortion() == AnalysisControl::ESTIMATE_GAINS_AND_ROTATIONS ){
		// For gains and rotations of distortion matrix
		const double factor2 = ptrAnalysisControl->getTradeOffParameterForGainsOfDistortionMatrix();
		const double factor3 = ptrAnalysisControl->getTradeOffParameterForRotationsOfDistortionMatrix();
		for( int iParamsNotFixed = 0; iParamsNotFixed < numDistortionParamsNotFixed; ++iParamsNotFixed ){
			if( ptrObservedData->getTypesOfDistortionParamsNotFixed(iParamsNotFixed) == ObservedDataStationMT::EX_GAIN ||
				ptrObservedData->getTypesOfDistortionParamsNotFixed(iParamsNotFixed) == ObservedDataStationMT::EY_GAIN ){
				// Gains
				constrainingMatrix.setStructureAndAddValueByTripletFormat( iMdl, iMdl, factor2 );
			}else{
				// Rotations
				constrainingMatrix.setStructureAndAddValueByTripletFormat( iMdl, iMdl, factor3 );
			}
			++iMdl;
		}
	}
	else if( ptrAnalysisControl->getTypeOfDistortion() == AnalysisControl::ESTIMATE_GAINS_ONLY ){
		// For gains of distortion matrix
		const double factor2 = ptrAnalysisControl->getTradeOffParameterForGainsOfDistortionMatrix();
		for( int iParamsNotFixed = 0; iParamsNotFixed < numDistortionParamsNotFixed; ++iParamsNotFixed ){
			constrainingMatrix.setStructureAndAddValueByTripletFormat( iMdl, iMdl, factor2 );
			++iMdl;
		}
	}

	constrainingMatrix.convertToCRSFormat();

}

void Inversion::calcRoughnessMatrix(DoubleSparseMatrix& constrainingMatrix) const
{
	const int numResistivityBlockNotFixed = (ResistivityBlock::getInstance())->getNumResistivityBlockNotFixed();
	constrainingMatrix.setNumRowsAndColumns(numResistivityBlockNotFixed, numResistivityBlockNotFixed);

	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();
	const double factor = ptrAnalysisControl->getTradeOffParameterForResistivityValue();
	(ResistivityBlock::getInstance())->calcRougheningMatrixDegeneratedForLaplacianFilter(constrainingMatrix, factor);
	constrainingMatrix.convertToCRSFormat();
}

void Inversion::calcRoughnessMatrix(DoubleSparseMatrix& constrainingMatrix, const int ito) const
{
	const int numResistivityBlockNotFixed = (ResistivityBlock::getInstance())->getNumResistivityBlockNotFixed();
	constrainingMatrix.setNumRowsAndColumns(numResistivityBlockNotFixed, numResistivityBlockNotFixed);

	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();
	const double factor = ptrAnalysisControl->get_ithTradeOffParameterForResistivityValue(ito);
	(ResistivityBlock::getInstance())->calcRougheningMatrixDegeneratedForLaplacianFilter(constrainingMatrix, factor);
	constrainingMatrix.convertToCRSFormat();
}

void Inversion::calcRoughnessMatrix_OCCAM(DoubleSparseMatrix& constrainingMatrix) const
{
	calcConstrainingMatrix(constrainingMatrix);
}

void Inversion::calcConstrainingMatrixForDifferenceFilterShared(DoubleSparseMatrix& constrainingMatrix) const
{
	const ObservedData* const ptrObservedData = ObservedData::getInstance();
	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();
	const int numDistortionParamsNotFixed = ptrObservedData->getNumDistortionParamsNotFixed();
	const int numResistivityBlockNotFixed = (ResistivityBlock::getInstance())->getNumResistivityBlockNotFixed();
	const bool runCrossGradient = ptrAnalysisControl->runCG();
	const int numModel = numResistivityBlockNotFixed + numDistortionParamsNotFixed;

	std::vector<std::pair<int, int> > nonZeroCols;
	std::vector<double> matValues;
	std::vector<double> rhsValues;
	nonZeroCols.reserve(numModel);
	matValues.reserve(numModel);
	rhsValues.reserve(numModel);

	const double factor1 = ptrAnalysisControl->getTradeOffParameterForResistivityValue();
	(ResistivityBlock::getInstance())->calcRougheningMatrixDegeneratedForDifferenceFilter(
		factor1,
		nonZeroCols,
		matValues,
		rhsValues);

	const int nBlkNotFixed = (ResistivityBlock::getInstance())->getNumResistivityBlockNotFixed();
	int iMdl = nBlkNotFixed;
	if (ptrAnalysisControl->getTypeOfDistortion() == AnalysisControl::ESTIMATE_DISTORTION_MATRIX_DIFFERENCE) {
		const double factor2 = ptrAnalysisControl->getTradeOffParameterForDistortionMatrixComplexity();
		for (int iParamsNotFixed = 0; iParamsNotFixed < numDistortionParamsNotFixed; ++iParamsNotFixed) {
			nonZeroCols.push_back(std::make_pair(iMdl, -1));
			matValues.push_back(factor2);
			rhsValues.push_back(0.0);
			++iMdl;
		}
	} else if (ptrAnalysisControl->getTypeOfDistortion() == AnalysisControl::ESTIMATE_GAINS_AND_ROTATIONS) {
		const double factor2 = ptrAnalysisControl->getTradeOffParameterForGainsOfDistortionMatrix();
		const double factor3 = ptrAnalysisControl->getTradeOffParameterForRotationsOfDistortionMatrix();
		for (int iParamsNotFixed = 0; iParamsNotFixed < numDistortionParamsNotFixed; ++iParamsNotFixed) {
			if (ptrObservedData->getTypesOfDistortionParamsNotFixed(iParamsNotFixed) == ObservedDataStationMT::EX_GAIN ||
				ptrObservedData->getTypesOfDistortionParamsNotFixed(iParamsNotFixed) == ObservedDataStationMT::EY_GAIN) {
				nonZeroCols.push_back(std::make_pair(iMdl, -1));
				matValues.push_back(factor2);
			} else {
				nonZeroCols.push_back(std::make_pair(iMdl, -1));
				matValues.push_back(factor3);
			}
			rhsValues.push_back(0.0);
			++iMdl;
		}
	} else if (ptrAnalysisControl->getTypeOfDistortion() == AnalysisControl::ESTIMATE_GAINS_ONLY) {
		const double factor2 = ptrAnalysisControl->getTradeOffParameterForGainsOfDistortionMatrix();
		for (int iParamsNotFixed = 0; iParamsNotFixed < numDistortionParamsNotFixed; ++iParamsNotFixed) {
			nonZeroCols.push_back(std::make_pair(iMdl, -1));
			matValues.push_back(factor2);
			rhsValues.push_back(0.0);
			++iMdl;
		}
	}

	assert(nonZeroCols.size() == matValues.size());
	assert(nonZeroCols.size() == rhsValues.size());
	const int numRows = static_cast<int>(nonZeroCols.size());
	if (runCrossGradient) {
		constrainingMatrix.setNumRowsAndColumns(numRows + nBlkNotFixed, numModel);
	} else {
		constrainingMatrix.setNumRowsAndColumns(numRows, numModel);
	}

	for (int iRow = 0; iRow < numRows; ++iRow) {
		constrainingMatrix.setStructureAndAddValueByTripletFormat(iRow, nonZeroCols[iRow].first, matValues[iRow]);
		if (nonZeroCols[iRow].second >= 0) {
			constrainingMatrix.setStructureAndAddValueByTripletFormat(iRow, nonZeroCols[iRow].second, -matValues[iRow]);
		}
		constrainingMatrix.addRightHandSideVector(iRow, rhsValues[iRow]);
	}

	if (runCrossGradient) {
		const double factor3 = ptrAnalysisControl->getTradeOffParameterForCrossGradient();
		(ResistivityBlock::getInstance())->calcCrossGradientMatrixDegenerated(constrainingMatrix, factor3, iMdl);
	}
	constrainingMatrix.convertToCRSFormat();
}

void Inversion::buildProductionAppraisalRougheningState(
	RougheningMatrix& constrainingMatrix,
	DoubleSparseSquareSymmetricMatrix& rtrMatrix) const
{
	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();
	if (ptrAnalysisControl->useDifferenceFilter()) {
		calcConstrainingMatrixForDifferenceFilterShared(constrainingMatrix);
	} else {
		calcConstrainingMatrix(constrainingMatrix);
	}

	const ResistivityBlock* const ptrResistivityBlock = ResistivityBlock::getInstance();
	if (ptrResistivityBlock->getFlagAddSmallValueToDiagonals()) {
		constrainingMatrix.makeRTRMatrix(rtrMatrix, ptrResistivityBlock->getSmallValueAddedToDiagonals());
	} else {
		constrainingMatrix.makeRTRMatrix(rtrMatrix);
	}
}


// Copy model transforming jacobian matrix
void Inversion::copyModelTransformingJacobian( const int numBlockNotFixed, const int numModel, double* jacobian ) const{

	( ResistivityBlock::getInstance() )->copyDerivativeLog10ResistivityWithRespectToX( jacobian );
	for( int iMdl = numBlockNotFixed; iMdl < numModel; ++iMdl ){
		jacobian[iMdl] = 1.0;
	}

}

// Multiply model transforming jacobian matrix
void Inversion::multiplyModelTransformingJacobian( const int numData, const int numModel, const double* jacobian, double* matrix ) const{

	int iDat(0);
	int offset(0);
	int iMdl(0);
#ifdef _USE_OMP
	#pragma omp parallel for default(shared) private( iDat, offset, iMdl )
#endif
	for( iDat = 0; iDat < numData; ++iDat ){
		offset = iDat * numModel;
		for( iMdl = 0; iMdl < numModel; ++iMdl ){
			matrix[ iMdl + offset ] *= jacobian[iMdl];
		}
	}

}

// Delete out-of-core file all
void Inversion::deleteOutOfCoreFileAll(){

	const ObservedData* const ptrObservedData = ObservedData::getInstance();
	const int nFreq = ptrObservedData->getNumOfFrequenciesCalculatedByThisPE();
	for( int iFreq = 0; iFreq < nFreq; ++iFreq ){
		const int freqID = ptrObservedData->getIDsOfFrequenciesCalculatedByThisPE(iFreq);
		std::ostringstream fileName;
		fileName << "sensMatFreq" << freqID;
		FILE* fp = fopen( fileName.str().c_str(), "rb" );
		if( fp != NULL ){// File exists
			fclose( fp );
			if( remove( fileName.str().c_str() ) != 0 ){
				OutputFiles::m_logFile << "Error : Fail to delete " << fileName.str() << std::endl;
				exit(1);
			}
		}
	}

}

// Get number of model
int Inversion::getNumberOfModel() const{

	int numModel = ( ResistivityBlock::getInstance() )->getNumResistivityBlockNotFixed();

	numModel+= ( ObservedData::getInstance() )->getNumDistortionParamsNotFixed();

	return numModel;

}

// Return globally-reduced sensitivity scalar values (sum over all PEs).
// Caller must delete[] the returned array. Ported from femtic_v4_src, 2026-08-21.
// COLLECTIVE CALL: this performs MPI_Allreduce internally, so it must be
// invoked by every PE in MPI_COMM_WORLD, never from a "myProcessID == 0"-only
// branch — doing so deadlocks the run (fixed in AnalysisControl.cpp,
// 2026-09-09; every PE now calls this before branching on myProcessID, and
// only PE 0's result is actually used/written).
// Made unconditional (no longer requires _HDF5_OUT) 2026-09-14, since
// ResistivityBlock::outputSensitivityBlock() now also writes the reduced
// sensitivity into sensitivity_iterN.dat / sensitivity_normalized_iterN.dat
// unconditionally -- see AnalysisControl.cpp's call site and that
// function's changelog for that date.
double* Inversion::getSensitivityScalarValuesReduced() const{
	const int numModel = getNumberOfModel();
	double* out = new double[numModel];
	MPI_Allreduce( m_sensitivityScalarValues, out, numModel, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
	return out;
}

#ifdef _HDF5_OUT
// Data-misfit gradient -2 J^T r summed over all PEs. COLLECTIVE CALL.
// Added by Volker Rath (DIAS) with the help of Claude Sonnet 5.5
// (Anthropic), 2026-12-16.
std::vector<double> Inversion::getDataMisfitGradientReduced() const{
	const int num = static_cast<int>( m_JtrThisPE.size() );
	std::vector<double> gradient( num, 0.0 );
	MPI_Allreduce( m_JtrThisPE.data(), gradient.data(), num, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
	for( int i = 0; i < num; ++i ){
		gradient[i] *= -2.0;
	}
	return gradient;
}
#endif // _HDF5_OUT

#ifdef _HDF5_JAC
// Assemble the full dense Jacobian for iterNum from the out-of-core
// per-frequency sensitivity-matrix files and write jacobian.h5. Ported
// from femtic_v4_src, 2026-09-11 -- see the declaration in Inversion.h
// for why this exists as a shared function and who calls it. COLLECTIVE
// CALL: performs MPI_Allgather and MPI_Gatherv, so must be invoked by
// every PE — never from a "myProcessID == 0"-only branch (same class of
// deadlock as getSensitivityScalarValuesReduced() above and the original
// _HDF5_JAC bug fixed 2026-09-09).
void Inversion::assembleAndWriteJacobianToHDF5( const int iterNum ) const{

	const AnalysisControl* const ptrAnalysisControl = AnalysisControl::getInstance();
	const int myProcessID = ptrAnalysisControl->getMyPE();
	const int numProcessTotal = ptrAnalysisControl->getTotalPE();

	ObservedData* const ptrObservedData = ObservedData::getInstance();
	const int numDataThisPE = ptrObservedData->getNumObservedDataThisPETotal();

	int* numDataLocal = new int[numProcessTotal];
	MPI_Allgather( &numDataThisPE, 1, MPI_INT, numDataLocal, 1, MPI_INT, MPI_COMM_WORLD );

	int* displacements = new int[ numProcessTotal + 1 ];
	displacements[0] = 0;
	for( int i = 0; i < numProcessTotal; ++i ){
		if( numDataLocal[i] < 0 || numDataLocal[i] > std::numeric_limits<int>::max() - displacements[i] ){
			if( myProcessID == 0 ) OutputFiles::m_logFile << "# Warning: invalid or overflowing HDF5 data count -- skipping exchange.h5." << std::endl;
			delete [] numDataLocal;
			delete [] displacements;
			return; // All PEs have identical gathered counts.
		}
		displacements[i+1] = displacements[i] + numDataLocal[i];
	}
	const int numDataTotal = displacements[numProcessTotal];

	const int numModel = getNumberOfModel();
	const long long int numModel_64     = static_cast<long long int>(numModel);
	const long long int numDataTotal_64 = static_cast<long long int>(numDataTotal);

	// --- gather per-datum error/SD vector collectively, on EVERY PE ---
	double* errVecThisPE = new double[numDataThisPE];
	for( int i = 0; i < numDataThisPE; ++i ) errVecThisPE[i] = 0.0;
	ptrObservedData->collectErrorVectorOfDataThisPE( errVecThisPE );
	double* errVecTotal = NULL;
	if( myProcessID == 0 ) errVecTotal = new double[numDataTotal];
	MPI_Gatherv( errVecThisPE, numDataThisPE, MPI_DOUBLE,
	             errVecTotal, numDataLocal, displacements, MPI_DOUBLE,
	             0, MPI_COMM_WORLD );
	delete [] errVecThisPE;
	delete [] numDataLocal;
	delete [] displacements;

	if( myProcessID != 0 ){
		// Only PE 0 holds/reads the full out-of-core files and writes.
		return;
	}

	const int nFreq = ptrObservedData->getTotalNumberOfDifferenetFrequencies();

	// sensMatFreq<N> files are written by calculateSensitivityMatrix() in
	// row-major [numDataThisFreq][numModel] order (model index fastest);
	// concatenating them along the data axis therefore already yields the
	// exact [numDataTotal][numModel] row-major layout outputJacobianToHDF5()
	// writes to /jacobian -- no transpose is needed here.
	if( numModel <= 0 || numDataTotal <= 0 ||
	    static_cast<size_t>(numDataTotal) > std::numeric_limits<size_t>::max() / sizeof(double) / static_cast<size_t>(numModel) ){
		OutputFiles::m_logFile << "# Warning: invalid or overflowing Jacobian dimensions -- skipping exchange.h5 for iteration " << iterNum << std::endl;
		delete [] errVecTotal;
		return;
	}
	const size_t numValues = static_cast<size_t>(numDataTotal) * static_cast<size_t>(numModel);
	double* jacRowMajor = new(std::nothrow) double[numValues];
	if( jacRowMajor == NULL ){
		OutputFiles::m_logFile << "# Warning: cannot allocate the optional Jacobian buffer -- skipping exchange.h5 for iteration " << iterNum << std::endl;
		delete [] errVecTotal;
		return;
	}
	for( size_t i = 0; i < numValues; ++i ){
		jacRowMajor[i] = 0.0;
	}

	// IMPORTANT (fixed 2026-09-12, after a real run crashed): missing or
	// mismatched sensMatFreq<N> files must NEVER call exit()/abort() here.
	// This function runs on PE 0 only (see the early return above), and
	// jacobian.h5 is an optional diagnostic dump layered on top of an
	// otherwise-complete inversion; a hard exit() on PE 0 alone, outside
	// MPI_Finalize/MPI_Abort, does not cleanly shut down the job -- under
	// mpirun it manifests as "BAD TERMINATION ... KILLED BY SIGNAL: 9" on
	// every OTHER rank, discarding a run that may have taken hours.
	// (readSensitivityMatrix()-style helpers elsewhere in this codebase
	// correctly exit() on a missing file because those reads are load-
	// bearing for the inversion itself; this one is not, so the failure
	// mode must be "skip the Jacobian, keep the run's real result" rather
	// than "kill everything".) On any problem, log a clear warning,
	// release what's been allocated so far, and return without writing
	// jacobian.h5 -- the rest of the program is unaffected either way.
	bool ok = true;
	long long int numDataAccumulated_64(0);
	for( int iFreq = 0; ok && iFreq < nFreq; ++iFreq ){

		const int freqID = iFreq;
		std::ostringstream fileName;
		if( !ptrAnalysisControl->getDirectoryOfOutOfCoreFilesForSensitivityMatrix().empty() ){
#ifdef _LINUX
			fileName << ptrAnalysisControl->getDirectoryOfOutOfCoreFilesForSensitivityMatrix() + "\/";
#else
			fileName << ptrAnalysisControl->getDirectoryOfOutOfCoreFilesForSensitivityMatrix() + "\\";
#endif
		}
		fileName << "sensMatFreq" << freqID;
		// Retry-with-backoff before giving up (added 2026-09-12, after a
		// real crashed run whose root cause could not be conclusively
		// identified -- see ECOSYSTEM_STATUS.md. All structural
		// explanations checked out (frequency-to-PE assignment is a
		// complete, non-overlapping partition; convergence/retrial state
		// is broadcast so every PE is synchronized; all ranks were on the
		// same node, ruling out cross-node filesystem cache-visibility
		// delay), leaving a transient same-node I/O race under heavy
		// concurrent multi-rank file I/O as the leading hypothesis. A
		// short bounded retry costs nothing in the common case (the file
		// is normally already there) and may paper over exactly that kind
		// of race if it's the real cause; if it isn't, this still falls
		// through to the same graceful warning-and-skip as before.
		FILE* fp = NULL;
		for( int attempt = 0; attempt < 5 && fp == NULL; ++attempt ){
			fp = fopen( fileName.str().c_str(), "rb" );
#ifdef _LINUX
			if( fp == NULL && attempt < 4 ) usleep( 200000 ); // 200 ms
#endif // _LINUX
		}
		if( fp == NULL ){
			OutputFiles::m_logFile << "# Warning: could not open " << fileName.str()
			                       << " while assembling jacobian.h5 for iteration " << iterNum
			                       << " -- skipping the Jacobian dump for this iteration"
			                       << " (the rest of the run is unaffected)." << std::endl;
			ok = false;
			break;
		}

		int numDataThisFreq(0);
		int numModelTemp(0);
		if( fread( &numDataThisFreq, sizeof(int), 1, fp ) != 1 ||
		    fread( &numModelTemp, sizeof(int), 1, fp ) != 1 ){
			OutputFiles::m_logFile << "# Warning: incomplete sensitivity header in " << fileName.str()
			                       << " -- skipping exchange.h5 for iteration " << iterNum << std::endl;
			fclose( fp );
			ok = false;
			break;
		}
		if( numModel != numModelTemp ){
			OutputFiles::m_logFile << "# Warning: " << fileName.str()
			                       << " has numModel=" << numModelTemp << ", expected " << numModel
			                       << " -- skipping the Jacobian dump for iteration " << iterNum
			                       << " (the rest of the run is unaffected)." << std::endl;
			fclose( fp );
			ok = false;
			break;
		}
		if( numDataThisFreq < 0 || static_cast<long long int>(numDataThisFreq) > numDataTotal_64 - numDataAccumulated_64 ){
			OutputFiles::m_logFile << "# Warning: " << fileName.str()
			                       << " has an invalid row count " << numDataThisFreq
			                       << " with " << numDataTotal_64 - numDataAccumulated_64
			                       << " rows remaining -- skipping the Jacobian dump for iteration "
			                       << iterNum << " (the rest of the run is unaffected)." << std::endl;
			fclose( fp );
			ok = false;
			break;
		}

		const long long int numDataThisFreq_64 = static_cast<long long int>(numDataThisFreq);
		const size_t expected = static_cast<size_t>(numDataThisFreq) * static_cast<size_t>(numModel);
		const size_t actual = fread( jacRowMajor + numDataAccumulated_64 * numModel_64,
		                            sizeof(double), expected, fp );
		const bool readFailed = ferror( fp ) != 0;
		const int closeStatus = fclose( fp );
		if( actual != expected || readFailed || closeStatus != 0 ){
			OutputFiles::m_logFile << "# Warning: incomplete or failed sensitivity read in " << fileName.str()
			                       << " (" << actual << " of " << expected << " values)"
			                       << " -- skipping exchange.h5 for iteration " << iterNum << std::endl;
			ok = false;
			break;
		}

		numDataAccumulated_64 += numDataThisFreq_64;
	}

	if( ok && numDataAccumulated_64 != numDataTotal_64 ){
		OutputFiles::m_logFile << "# Warning: assembled Jacobian has " << numDataAccumulated_64
		                       << " data rows but " << numDataTotal_64 << " were expected"
		                       << " -- skipping the Jacobian dump for iteration " << iterNum
		                       << " (the rest of the run is unaffected)." << std::endl;
		ok = false;
	}

	if( ok ){
		outputJacobianToHDF5( iterNum, numDataTotal, numModel, jacRowMajor, errVecTotal );
	} else {
		OutputFiles::m_logFile << "# Warning: no new exchange.h5 was written; any existing file is from an earlier export. Inversion continues." << std::endl;
	}

	delete [] jacRowMajor;
	delete [] errVecTotal;
}
#endif // _HDF5_JAC

// Get damping factor for resistivity value
double Inversion::alphawithmaxcurvature() const {
	std::cout << "Inside alphawithmaxcurvature, alphawithmaxc is: " << alphawithmaxc << std::endl;
	std::cout << "Address of alphawithmaxc: " << &alphawithmaxc << std::endl;

	return alphawithmaxc;
}

// Output number of model to log file
void Inversion::outputNumberOfModel() const{

	const int numBlockNotFixed = ( ResistivityBlock::getInstance() )->getNumResistivityBlockNotFixed();
	const int numDistortionParams = ( ObservedData::getInstance() )->getNumDistortionParamsNotFixed();

	OutputFiles::m_logFile << "#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++" << std::endl;
	OutputFiles::m_logFile << "# Total number of model parameter : " << getNumberOfModel() << "." << std::endl;
	if( numBlockNotFixed > 0 ){
		OutputFiles::m_logFile << "#  - Number of modifiable resistivity values : " << numBlockNotFixed << "." << std::endl;
	}
	if( ( AnalysisControl::getInstance() )->estimateDistortionMatrix() ){
		OutputFiles::m_logFile << "#  - Number of modifiable distortion parameters : " << numDistortionParams << "." << std::endl;
	}
	OutputFiles::m_logFile << "#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++" << std::endl;


}
