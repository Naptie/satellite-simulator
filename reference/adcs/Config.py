from datetime import datetime, timezone
import numpy as np
import math
class Config:

    # For time sampling
    DT = 1  # minimum 1 seconds
    DT_multipler = 0.25 #this is muitipler to turn DT into floating points in seconds
    RK_Step_Size = 100
    TOTAL_DAYS = 1/12 # in days

    SamplingStep_MT = 6 #Momentum Dumping Sampling Step, in seconds
    Biascalib_horizon = 70; #in seconds
    
    # Earth Parameters
    MU = 398600.4
    EARTH_RADIUS = 6378.145
    MINALT = 100    
    B_ref = 50000 # in nT, reference strength field
    
    # GROUND STATION, lon in deg , lat in deg and heigh in m
    LON = 103.85196
    LAT = 1.29027
    HEIGHT = 10
    minElevation = 10
    
    
    # Actuators
    DtumbEntry = np.deg2rad(4) #detumbling entry
    DtumbExit = np.deg2rad(3)  #detumbling exit  

    # Sensors
    SSError = 0.3/3
    SS_noise = math.radians(0.1)
    RW_noise = 10
    RW_V = np.array([12400,12650])
    RW_I = np.array([[70,95],[105,180]])

    IMU_Temp_s = np.array([23,30])
    IMU_Temp_e = np.array([12,18])
    IMU_V = np.array([3370,3375])
    IMU_I = np.array([230,235])

    ADIS_Gyro_Noise = 0.135
    ADIS_Gyro_ARW = 0.26
    ADIS_BTC= 0.0025
    ADIS_bias = 0
    EPSON_Gyro_Noise = 0.001287498*180/math.pi
    EPSON_Gyro_ARW = 0.09
    EPSON_BTC= 0.0005
    EPSON_bias = 0
    
    GYRO_noise = 0.135
    GYRO_X = np.array([-500,500])
    GYRO_Y = np.array([-500,500])
    GYRO_Z = np.array([-1000,1000])
    GYRO_bias = np.zeros((3))
    
    
    ADIS_Mag_Noise = 22 # in nanotesla, was 0.22 m gass
    MT_V = np.array([5050,5115])
    MT_I = np.array([[0,10],[130,140]])
    

    
    
    
    