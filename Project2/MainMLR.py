import time                 #provides timing for benchmarks
from random import random

from numpy  import *        #provides complex math and array functions
#from sklearn import svm     #provides Support Vector Regression
import csv
import os

#Local files created by me
import mlr
import FromDataFileMLR
import FromFinessFileMLR

class BPSO:
    def __init__(self, numOfPop, numOfFea):
        # Acquires and formats data from Train, Validation, Test .csv files
        self.filedata = FromDataFileMLR.DataFromFile()
        # Performs data analysis on training, validation, and test data
        self.analyzer = FromFinessFileMLR.FitnessResults()
        self.NumIterations = 1000
        self.alpha = 0.5  # starting alpha value
        self.alphaStart = 0.5
        self.alphaEnd = 0.33
        self.minFeatures = 3
        self.maxFeatures = 15  # no particle may keep more than this many features
        self.GlobalBestRow = ndarray(numOfFea)  # best-fitting population yet found
        self.GlobalBestFitness = 10000  # fitness of GlobalBestRow, initialized very high
        self.VelocityM = ndarray((numOfPop, numOfFea))  # Velocity matrix
        self.LocalBestM = ndarray((numOfPop, numOfFea))  # local best matrix
        self.LocalBestM_Fit = ndarray(numOfPop)  # local best matrix fitnesses

    #------------------------------------------------------------------------------
    def getRand(self):
        return int.from_bytes(os.urandom(8), byteorder="big") / ((1 << 64) - 1)
    #------------------------------------------------------------------------------
    def CreateInitialVelocity(self, numOfPop, numOfFea):
        # Each element in initial VelocityMatrix is randomly determined
        for i in range(numOfPop):
            for j in range(numOfFea):
                self.VelocityM[i][j] = random.random() # returns a randm number between 0 and 1
    #------------------------------------------------------------------------------
    def getAValidrow(self, numOfFea, eps=0.015):
        # Returns a row with at least three features
        sum = 0
        while (sum < 5) or (sum >15):
           V = zeros(numOfFea)
           for j in range(numOfFea):
              r = random.uniform(0,1)
              if (r < eps):
                 V[j] = 1
              else:
                 V[j] = 0
           sum  = V.sum()
        return V
    #------------------------------------------------------------------------------
    def Create_A_Population(self, numOfPop, numOfFea):
        # Initializes the first population using getAValidRow
        population = random.random((numOfPop,numOfFea))
        for i in range(numOfPop):
            V = self.getAValidrow(numOfFea)
            for j in range(numOfFea):
                population[i][j] = V[j]
        return population
    #------------------------------------------------------------------------------
    # The following creates an output file. Every time a model is created the
    # descriptors of the model, the ame of the model (ex: "MLR" for multiple
    # linear regression of "SVM" support vector machine) the R^2 of training, Q^2
    # of training,R^2 of validation, and R^2 of test is placed in the output file
    def createAnOutputFile(self):
        file_name = None
        algorithm = None

        timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        if ( (file_name == None) and (algorithm != None)):
            file_name = "{}_{}_gen{}_{}.csv".format(algorithm.__class__.__name__,
                            algorithm.model.__class__.__name__, algorithm.gen_max,timestamp)
        elif file_name==None:
            file_name = "{}.csv".format(timestamp)
        fileOut = open(file_name, 'w', newline='')
        self.fileOut = fileOut
        self.outputFileName = file_name
        fileW = csv.writer(fileOut)

        fileW.writerow(['Descriptor ID', 'Fitness', 'Model','R2', 'Q2',
                'R2Pred_Validation', 'R2Pred_Test'])

        return fileW

    # -------------------------------------------------------------------------------------------
    # function added to sort output file
    def sortOutputFile(self):
        # Close the file so everything is written, then re-read it, sort by R2
        # (column 3, highest first), and write it back out
        self.fileOut.close()

        with open(self.outputFileName, 'r', newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        def r2Key(row):
            v = float(row[3])
            return v if v == v else float('-inf')  # push any NaN to the bottom

        rows.sort(key=r2Key, reverse=True)

        with open(self.outputFileName, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    #-------------------------------------------------------------------------------------------
    def createANewPopulation(self, numOfPop, numOfFea, OldPopulation):
        # The following sets the value of NewPopulation to te Old Population to start with:
        NewPopulation = OldPopulation.copy()

        # Then it updates the value of alpha and the value pf "p"
        self.alpha = self.alpha - (self.alphaStart - self.alphaEnd) / self.NumIterations
        if self.alpha < self.alphaEnd:
            self.alpha = self.alphaEnd
        p = (1 + self.alpha) / 2

        # Next it will go through the new population and changes the values based on
        # what is given in the algorithm. The change will take place using the currrent
        # value of velocity matrix, local bet matrix and global best row.
        V = self.VelocityM
        fromLocal = (V >= self.alpha) & (V < p)
        fromGlobal = (V >= p)
        NewPopulation = where(fromLocal, self.LocalBestM, NewPopulation)
        NewPopulation = where(fromGlobal, self.GlobalBestRow, NewPopulation)

        mutationRate = 2.0 / numOfFea  # about 2 bit flips per particle per generation
        flip = random.random(NewPopulation.shape) < mutationRate
        NewPopulation = where(flip, 1 - NewPopulation, NewPopulation)

        for i in range(numOfPop):
            count = int(NewPopulation[i].sum())
            if count < self.minFeatures:
                off = where(NewPopulation[i] == 0)[0]
                pick = random.choice(off, self.minFeatures - count, replace=False)
                NewPopulation[i][pick] = 1
            elif count > self.maxFeatures:
                on = where(NewPopulation[i] == 1)[0]
                drop = random.choice(on, count - self.maxFeatures, replace=False)
                NewPopulation[i][drop] = 0

        popChanges = int((NewPopulation != OldPopulation).sum())
        
        return NewPopulation.copy(), popChanges
    #-------------------------------------------------------------------------------------------
    def FindGlobalBestRow(self):
        # this routine finds the GlobalBetRow and update its fitness if necessary
        best = argmin(self.LocalBestM_Fit)
        if self.LocalBestM_Fit[best] < self.GlobalBestFitness:
            self.GlobalBestFitness = self.LocalBestM_Fit[best]
            self.GlobalBestRow = self.LocalBestM[best].copy()

        return

    #-------------------------------------------------------------------------------------------
    def UpdateLocalMatrix(self, NewPopulation, NewPopFitness):
        # this routine finds the LocalBestMatrix and update the fitnesses if necessary
        better = NewPopFitness < self.LocalBestM_Fit
        self.LocalBestM[better] = NewPopulation[better]
        self.LocalBestM_Fit[better] = NewPopFitness[better]

        return

    #-------------------------------------------------------------------------------------------
    def UpdateVelocityMatrix(self, NewPop, c1=2, c2=2, inertiaWeight=0.9):
        # This routine updates the value of velocity matrix using the
        # constants c1, and c2, and local best matrx and global best row. 
        # and returns the value of average velocity. The values of each 
        # Velocity[i][j] must be positive. Therefore, you need to take the 
        # absolute value of the Velocity[i][j]. This function adds all velocity
        # together and returns the average velocity
        r1 = random.random(NewPop.shape)
        r2 = random.random(NewPop.shape)
        self.VelocityM = (inertiaWeight * self.VelocityM + c1 * r1 * (self.LocalBestM - NewPop) + c2 * r2 * (self.LocalBestM - NewPop))
        vcount = abs(self.VelocityM).sum()
        return vcount / NewPop.size
    #-------------------------------------------------------------------------------------------
    def PerformOneThousndIterations(self, numOfPop, numOfFea, population, fitness, model, fileW,
                                   TrainX, TrainY, ValidateX, ValidateY, TestX, TestY):
        NumOfGenerations = 1
        waittime = 0  # tracks how many passes have occurred since a certain time X

        while NumOfGenerations < self.NumIterations:
            print("Generation", NumOfGenerations)
            OldPopulation = population.copy()
            population, popchanges = self.createANewPopulation(numOfPop, numOfFea, OldPopulation)
            fittingStatus, fitness = self.analyzer.validate_model(model,fileW, population,
                                    TrainX, TrainY, ValidateX, ValidateY, TestX, TestY)

            self.UpdateLocalMatrix(population, fitness)
            self.FindGlobalBestRow()
            avgV = self.UpdateVelocityMatrix(population)

            NumOfGenerations = NumOfGenerations + 1
        return
#end of BPSO class

#--------------------------------------------------------------------------------------------
#Main program
def main():
    # Number of descriptor should be 385 and number of population should be 50 or more
    numOfPop = 50
    numOfFea = 1601  # this is the number of features. Yours could be a bit different
    # create an object of Multiple Linear Regression model.
    # The class is located in mlr file
    model = mlr.MLR()
    dataminer = BPSO(numOfPop, numOfFea)
    # create an output file. Name the object to be FileW 
    fileW = dataminer.createAnOutputFile()

    # we continue exhancing the model; however if after 1000 iteration no
    # enhancement is done, we can quit
    unfit = 10

    # Final model requirements: The following is used to evaluate each model. The minimum
    # values for R^2 of training should be 0.6, R^2 of Validation should be 0.5 and R^2 of
    # test should be 0.5
    R2req_train    = .6 
    R2req_validate = .5
    R2req_test     = .5

    # getAllOfTheData is in FromDataFileMLR file. The following places the data
    # (training data, validation data, and test data) into associated matrices
    TrainX, TrainY, ValidateX, ValidateY, TestX, TestY = dataminer.filedata.getAllOfTheData()
    TrainX, ValidateX, TestX = dataminer.filedata.rescaleTheData(TrainX, ValidateX, TestX)

    fittingStatus = unfit
    # Initializing and finding the fitness of the first population
    population = dataminer.Create_A_Population(numOfPop,numOfFea)
    fittingStatus, fitness = dataminer.analyzer.validate_model(model,fileW, population,
        TrainX, TrainY, ValidateX, ValidateY, TestX, TestY)
    # Initializing the first VelocityMatrix
    dataminer.CreateInitialVelocity(numOfPop, numOfFea)
    # initializing LocalBestMatrix as the initial population
    dataminer.LocalBestM = population.copy()
    # initializing LocalBestMatrix's fitness as the initial population's fitness
    dataminer.LocalBestM_Fit = fitness.copy()
    dataminer.FindGlobalBestRow()
    dataminer.PerformOneThousndIterations(numOfPop, numOfFea, population, fitness, model, fileW,
                               TrainX, TrainY, ValidateX, ValidateY, TestX, TestY)
    dataminer.sortOutputFile()

#main routine ends in here
#------------------------------------------------------------------------------
if __name__ == "__main__":
    main()
#------------------------------------------------------------------------------



