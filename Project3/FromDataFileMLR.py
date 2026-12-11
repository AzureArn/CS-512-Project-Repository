import time                 # provides timing for benchmarks
from numpy import array, float64, sqrt      # provides complex math and array functions
#from sklearn import svm	    # provides Support Vector Regression
import csv
import math
import sys

class DataFromFile:
    #------------------------------------------------------------------------------
    def getTwoDecPoint(self, x):
        return float("%.2f"%x)
    #------------------------------------------------------------------------------
    def placeDataIntoArray(self, fileName):
        with open(fileName, mode='r') as csvfile:
            datareader = csv.reader(csvfile, delimiter=',', quotechar=' ')
            dataArray = array([row for row in datareader], dtype=float64, order='C')

        if (min(dataArray.shape) == 1): # flatten arrays of one row or column
            return dataArray.flatten(order='C')
        else:
            return dataArray
    #------------------------------------------------------------------------------
    def getAllOfTheData(self):
        TrainX = self.placeDataIntoArray('Train-Data.csv')
        TrainY = self.placeDataIntoArray('Train-pIC50.csv')
        ValidateX = self.placeDataIntoArray('Validation-Data.csv')
        ValidateY = self.placeDataIntoArray('Validation-pIC50.csv')
        TestX = self.placeDataIntoArray('Test-Data.csv')
        TestY = self.placeDataIntoArray('Test-pIC50.csv')
        return TrainX, TrainY, ValidateX, ValidateY, TestX, TestY
    #------------------------------------------------------------------------------

    def rescaleTheData(self, TrainX, ValidateX, TestX):

        # 1 degree of freedom means (ddof) N-1 unbiased estimation
        TrainXVar = TrainX.var(axis = 0, ddof=1)
        TrainXMean = TrainX.mean(axis = 0)

        TrainXStd = sqrt(TrainXVar)
        TrainXStd[TrainXStd == 0] = 1  # constant columns -> zeros instead of NaN

        for i in range(0, TrainX.shape[0]):
            TrainX[i, :] = (TrainX[i, :] - TrainXMean) / TrainXStd
        for i in range(0, ValidateX.shape[0]):
            ValidateX[i, :] = (ValidateX[i, :] - TrainXMean) / TrainXStd
        for i in range(0, TestX.shape[0]):
            TestX[i, :] = (TestX[i, :] - TrainXMean) / TrainXStd

        return TrainX, ValidateX, TestX
    #------------------------------------------------------------------------------
