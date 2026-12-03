# -------------------------- Import Line ----------------------------#
import numpy as np
import pandas as pd
import datetime
import time
import math
import random
import satkit as sk
import ppigrf
from OrbitUtilities import TLEGenerator, lla_to_ecef, GSVisibility, ned_to_ecef, sunoccultation
import attitude
from Config import Config
from Param import Param
from controller import gyromodel, magsensormodel, sun_sensor_model, calculate_rotation, detumbling_ornot

# List of Parameters
dflist={'PARAMETER':[],
'YYYY-mm-ddTHH:MM:SS (Satellite)':[],
'IMU.A_Temperature':[],
'IMU.A_Gyroscope X':[],
'IMU.A_Gyroscope Y':[],
'IMU.A_Gyroscope Z':[],
'IMU.A_Magnetometer X':[],
'IMU.A_Magnetometer Y':[],
'IMU.A_Magnetometer Z':[],
'FSS.NZ Sun Vector X':[],
'FSS.NZ Sun Vector Y':[],
'FSS.NZ Sun Vector Z':[],
'RW.X Set Speed':[],
'RW.X Current Speed':[],
'RW.X.max_speed_rpm':[],
'RW.Y Set Speed':[],
'RW.Y Current Speed':[],
'RW.Y.max_speed_rpm':[],
'RW.Z Set Speed':[],
'RW.Z Current Speed':[],
'RW.Z.max_speed_rpm':[],
'GPS.GPSweek':[],
'GPS.GPSmsec':[],
'GPS.rEF.Matrix[1]':[],
'GPS.rEF.Matrix[2]':[],
'GPS.rEF.Matrix[3]':[],
'ADCS MODE':[],
'RW MODE':[],
'MT MODE':[],
'ADCS_Quaternion[0]':[],
'ADCS_Quaternion[1]':[],
'ADCS_Quaternion[2]':[],
'ADCS_Quaternion[3]':[],
'ADCS_ADC_MT.current[0]':[],
'ADCS_ADC_MT.current[1]':[],
'ADCS_ADC_MT.current[2]':[],
'ADCS_ADC_MT.voltage[0]':[],
'ADCS_ADC_MT.voltage[1]':[],
'ADCS_ADC_MT.voltage[2]':[],
'pSun[1]':[],
'pSun[2]':[],
'pSun[3]':[],
'SunOccult':[],
'B_ECEF[1]':[],
'B_ECEF[2]':[],
'B_ECEF[3]':[],
'ADC_RW X Voltage':[],
'ADC_RW Y Voltage':[],
'ADC_RW Z Voltage':[],
'ADC_RW X Current':[],
'ADC_RW Y Current':[],
'ADC_RW Z Current':[],
'ADC_IMUA Voltage':[],
'ADC_IMUA Current':[],
'GPS_LockFail':[],
'IMU_A_OverHeat':[],
'IMU_A_OverCurrent':[],
'IMUA_GyroScope_CalibrationError':[],
'MagnetoMeter_CalibrationError':[],
'MagneticTorquerFail':[],
'Reaction_Wheel_NoResponse':[],
'Reaction_Wheel_Tripped':[],
'Reaction_Wheel_Saturation':[],
'ADS_TumblingError':[]}


# Generate Error
#'GPS_LockFail' = 0
#'IMU_A_OverHeat' = 1
#'IMU_A_OverCurrent' = 2
#'IMUA_GyroScope_CalibrationError' = 3
#'MagnetoMeter_CalibrationError' = 4
#'MagneticTorquerFail' = 5
#'Reaction_Wheel_NoResponse' = 6
#'Reaction_Wheel_Tripped' = 7
#'Reaction_Wheel_Saturation' = 8
#'ADS_TumblingError' = 9
# MagnetoMeter_CalibrationError + IMUA_GyroScope_CalibrationError = 43
# IMU_A_OverCurrent + GPS_Lockfail = 20
# IMU_A_OverCurrent +'Reaction_Wheel_NoResponse' = 26
# MagneticTorquerFail + Reaction_Wheel_Saturation = 78
# Reaction_Wheel_Saturation + ADS_TumblingError = 89


# Time configuration for simulation
sunperiod = 65
eclipseperiod = 30
dt = 1000 # time step size in milisecond, change to 100 or 10 when real sim
sec2mili = 1000 #convert second to mili for step size purpose
N_slice = 10   # into number of substeps               
# N_slice = 1 # for simple integration, need comment this

error_type = {'GPS_LockFail',
              'IMU_A_OverHeat',
              'IMU_A_OverCurrent',
              'IMUA_GyroScope_CalibrationError',
              'MagnetoMeter_CalibrationError',
              'MagneticTorquerFail',
              'Reaction_Wheel_NoResponse',
              'Reaction_Wheel_Tripped',
              'Reaction_Wheel_Saturation',
              'ADS_TumblingError'}
healthy_event = 99999
num_error = 5 #each error repeats for num_error of time
error_linspace = np.array([0,1,2,3,4,5,6,7,8,9,20,26,43,78,89])
error_vec = np.zeros((len(error_linspace)*num_error))

for i in range(0,num_error):
    np.random.shuffle(error_linspace)
    error_vec[i*len(error_linspace):i*len(error_linspace)+len(error_linspace)] = error_linspace

#  Generate time range of healthy and time range of each error
time_sequence = np.zeros((2*len(error_vec)+1,))
error_seq =  np.zeros((2*len(error_vec)+1,))
for i in range(0,len(error_vec),1):
    # time_sequence[2*i-2] = random.randrange(180,720) # original
    time_sequence[2*i] = random.randrange(60,151)*60*sec2mili # shortern, healthy
    error_seq[2*i] = healthy_event
    # time_sequence[2*i-1] = random.randrange(60,120) # original    
    time_sequence[2*i+1] = random.randrange(50,91)*60*sec2mili # shortern, contain error     
    error_seq[2*i+1] = error_vec[i]   
# time_sequence[-1] = random.randrange(180,720) # original
time_sequence[-1] = random.randrange(50,61)*60*sec2mili # shortern
error_seq[-1] = healthy_event

error_index_sequence = np.zeros((int(time_sequence.sum()/dt),))
err_step = 0
for i in range(0,len(error_index_sequence)):
    if (((i+1)*dt > time_sequence[:err_step+1].sum()) and (err_step != len(time_sequence))):
        err_step += 1
    error_index_sequence[i] = error_seq[err_step]
    
# create satellite data
tle_lines = [
    '0 LUMELITE-4',
    '1 56309U 23057B   23339.51677744  .00006882  00000-0  50892-3 0  9992',
    '2 56309   9.9924  96.0123 0008037 341.8760  18.1167 14.97946339 34079'
]


datasize = len(error_index_sequence) # how many data to produce
starttime = datetime.datetime(2024,10,20,13,6,27) # train
# starttime = datetime.datetime(2024,6,1,0,0,0) # test
# starttime = datetime.datetime(2024,1,15,0,0,0) # multi-faut test

endtime = datetime.datetime.fromtimestamp(int(starttime.timestamp()+datasize*dt/sec2mili))


# Create a TLE object
L4 = sk.TLE.from_lines(tle_lines)
time_temp = starttime
timenow = sk.time(time_temp.year, time_temp.month, time_temp.day, time_temp.hour, time_temp.minute, time_temp.second)
pTEME, vTEME = sk.sgp4(L4, timenow)

# pointing target vector in body frame
suntgt = np.array(([0,0,-1]))
suntgt = suntgt.reshape(3,)
nadirtgt = np.array(([0,0,-1]))
nadirtgt = nadirtgt.reshape(3,)
groundtgt = np.array(([0,0,1]))
groundtgt = groundtgt.reshape(3,)
control_acc = 0.3 # attitude control accuracy

# initialize parameters
satq = np.array(([0,0,0,1])) #quaternion
satq = satq.reshape(4,)

gyro_prev = np.zeros((3,)) # last known gyro value, for adjust RW
gyro_used = np.zeros((3,))
adis_gyro = np.zeros((3,))
epson_gyro = np.zeros((3,))
gyro_select = 0 # 0  = adis, 1 = epson
rw_prev = np.zeros((3,)) # last known RW value, for adjust MT
max_rw_ramp = 1509 # how much rpm change per sec
rw_max_time = 15 # how long rw take to reach the speed
min_rw_speed = 50 # miminal speed to run, rpm

maxslew = np.deg2rad(1.2) # max slew rate in rad/s, from deg/s
MT_Sampling = 6 # activation interval of magnetic torquer, last for a seconds
Control_Sampling = 2 # controller sampling

# fault parameter
Overheat_Threshold = 55 #IMU temperature threshold

# Setup GPS reference Time
gpsreftime = datetime.datetime(1980,1,5,23,59,42) # with leap seconds

# everything initialize in case not sunlight

gyro_x = np.deg2rad(int(random.randrange(-100, 101))/10000)
gyro_y = np.deg2rad(int(random.randrange(-100, 101))/10000)
gyro_z = np.deg2rad(int(random.randrange(-100, 101))/10000)

X_speed = int(random.randrange(-900, 901))
Y_speed = int(random.randrange(-900, 901))
Z_speed = int(random.randrange(-900, 901))
X_set = min(max(-9000,int(X_speed + random.choice((-1, 1))*random.randrange(5,51))),9000)        
Y_set = min(max(-9000,int(Y_speed + random.choice((-1, 1))*random.randrange(5,51))),9000)        
Z_set = min(max(-9000,int(Z_speed + random.choice((-1, 1))*random.randrange(5,51))),9000)

x_speed_temp = X_speed
y_speed_temp = Y_speed
z_speed_temp = Z_speed

# sensor and actuator parameters, not all will use from here. Some from Config.py
SS_noise = math.radians(0.1)
SS_fov = np.cos(np.deg2rad(60))
RW_noise = 10
RW_V = np.array([12400,12650])
RW_I = np.array([[70,95],[105,180]])

IMUA_Temp_s = np.array([23,30])
IMUA_Temp_e = np.array([12,18])
IMUA_V = np.array([3370,3375])
IMUA_I = np.array([230,235])
IMUB_Temp_s = np.array([23,30])
IMUB_Temp_e = np.array([12,18])
IMUB_V = np.array([3370,3375])
IMUB_I = np.array([230,235])

GYRO_noise = 0.01
GYRO_X = np.array([-500,500])
GYRO_Y = np.array([-500,500])
GYRO_Z = np.array([-1000,1000])

MT_V = np.array([5050,5115])
MT_I = np.array([[0,10],[130,140]])


# initialization
gpcount = 0
DLcount = 0 #total downlink size
TO_DO_Nadir = 0
SunOccult = 1

# Start Simulation to Generate Normal Data
for tnum in range(0,int(endtime.timestamp()-starttime.timestamp())*sec2mili,dt):    

    # propagate L4 based on TLE
    time_temp = datetime.datetime.fromtimestamp(starttime.timestamp()+tnum/sec2mili)
    dflist['PARAMETER'].append(int(time_temp.timestamp()*1000))
    dflist['YYYY-mm-ddTHH:MM:SS (Satellite)'].append(time_temp.strftime('%Y-%m-%dT%H:%M:%S'))
    timenow = sk.time(time_temp.year, time_temp.month, time_temp.day, time_temp.hour, time_temp.minute, time_temp.second)
    
    # Calculate Sun Vector in ECI
    pSun_meter = sk.sun.pos_gcrf(timenow)
    pSun = pSun_meter/1000
    
    pTEME, vTEME = sk.sgp4(L4, timenow)
    
    
    # Convert position / velocity to ECI
    qTEME2GCRF= sk.frametransform.qteme2gcrf(timenow)
    pECI = qTEME2GCRF*np.asarray(pTEME,dtype=float)/1000
    vECI = qTEME2GCRF*np.asarray(vTEME,dtype=float)/1000
    # Convert position / velocity to ECEF
    qTEME2ECEF = sk.frametransform.qteme2itrf(timenow)
    pECEF = qTEME2ECEF*np.asarray(pTEME,dtype=float)/1000
    vECEF = qTEME2ECEF*np.asarray(vTEME,dtype=float)/1000
    # For version 0.8.4
    pLLA = sk.itrfcoord(pECEF*1000) 
    # For some other versions. Input has to be in meters, not km
    # pLLA = sk.itrfcoord.from_vector(pECEF*1000) 
    

    # compute earth magnetic field at satellite position
    dt_nomicroseconds = datetime.datetime(time_temp.year, time_temp.month, time_temp.day, time_temp.hour, time_temp.minute, time_temp.second) # remove microseconds for ppigrf.igrf function
    Be, Bn, Bu = ppigrf.igrf(pLLA.longitude_deg, pLLA.latitude_deg, pLLA.altitude/1000, dt_nomicroseconds) # returns east, north, up    
    B_ECEF = ned_to_ecef(np.array([Bn, Be, -Bu]).ravel(), pLLA.latitude_rad, pLLA.longitude_rad) #convert to ECEF frame
    B_ECI = qTEME2GCRF*B_ECEF # convert to ECI frame
    B_strength = np.linalg.norm(B_ECI) # calculate magnetic field strength
    
    # GSvisible = GSVisibility(pStation = pStation, pSat = pECI, minElevation = Config.minElevation)       
    
    # Generate GPS time
    GPS_week = int(np.floor((time_temp.timestamp()-gpsreftime.timestamp())/(7*86400)))
    GPS_msec = int((time_temp.timestamp()-gpsreftime.timestamp()-GPS_week*7*86400)*1000)
    dflist['GPS.GPSweek'].append(int(GPS_week))
    dflist['GPS.GPSmsec'].append(int(GPS_msec))
    dflist['GPS.rEF.Matrix[1]'].append(pTEME[0]/1000)
    dflist['GPS.rEF.Matrix[2]'].append(pTEME[1]/1000)
    dflist['GPS.rEF.Matrix[3]'].append(pTEME[2]/1000)
    
    # Actutor - Reaction Wheel
    dflist['RW.X.max_speed_rpm'].append(int(9000))
    dflist['RW.Y.max_speed_rpm'].append(int(9000))
    dflist['RW.Z.max_speed_rpm'].append(int(9000))
    
    # Sensor - IMU A and B
    IMUA_Temp = random.randrange(IMUA_Temp_e[0],IMUA_Temp_e[1]+1)
    IMUB_Temp = random.randrange(IMUB_Temp_e[0],IMUB_Temp_e[1]+1)
    
    SunOccult = sunoccultation(pECI,pSun, minAlt = 100, earthR = 6378.145)
    
    # this is safety
    if ((np.abs(gyro_x) < Config.DtumbExit) and (np.abs(gyro_y) < Config.DtumbExit) and (np.abs(gyro_z) < Config.DtumbExit)):
        adcs_mode = 3
    if ((np.abs(gyro_x) > Config.DtumbEntry) or (np.abs(gyro_y) > Config.DtumbEntry) or (np.abs(gyro_z) > Config.DtumbEntry)):
        adcs_mode = 1

    if (SunOccult < 1):
        if (TO_DO_Nadir == 0):
            TO_DO_Nadir = random.randrange(1,101)/100            
        # MODE only set if not detumbling
        if (adcs_mode!=1):
            if (adcs_mode == 4):
                rw_mode = 2 # set RW to nadir point
                mt_mode = 3
                if np.dot(pECI,pSun)/np.linalg.norm(pECI)/np.linalg.norm(pSun) >= SS_fov:
                    # set when out of sun sensor view
                    adcs_mode = 3
                    rw_mode = 1
                    mt_mode = 1
                    TO_DO_Nadir = 0.1 # set to low but not reset until eclipse
            elif (TO_DO_Nadir > 0.9):
                adcs_mode = 4
                rw_mode = 2
                mt_mode = 3                
            else:
                adcs_mode = 3 # 1 = detumbling, 2 = eclipse, 3 =  sunpointing, 4 = nadir pointing
                rw_mode = 1 # 1 = sunpointing, 2 = nadir pointing, 9 = momentum hold, 10 = idle
                mt_mode = 1 # 1 = momentum dumping, 2 = detumbling, 3 = idle

        if ((np.abs(gyro_x) > Config.DtumbEntry) or (np.abs(gyro_y) > Config.DtumbEntry) or (np.abs(gyro_z) > Config.DtumbEntry)):
            adcs_mode = 1
            mt_mode = 2
            rw_mode = 10

        if (adcs_mode == 1): # detumbling process
            if ((np.abs(gyro_x) < Config.DtumbExit) and (np.abs(gyro_y) < Config.DtumbExit) and (np.abs(gyro_z) < Config.DtumbExit)):
                adcs_mode = 3
            
            if (np.abs(gyro_x) > Config.DtumbEntry):
                if (tnum%(Control_Sampling*sec2mili)==0): #assume torquer activate based on control sampling when detumbling
                    MT_X_I = -np.sign(gyro_x)*int(random.randrange(MT_I[1,0], MT_I[1,1]+1))
                    gyro_reduce_rate = np.deg2rad(int(random.randrange(180,226))/1000) # convert from deg/s to rad/s
                    gyro_reduction = -np.sign(gyro_x)*gyro_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
                    gyro_x = gyro_x + gyro_reduction

                    # it may also impact RW
                    RW_reduce_rate = int(random.randrange(5,16)) # number of rpm reduce per second
                    speed_reduction = RW_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
                                
                    X_speed = np.sign(X_speed) * max(abs(X_speed) - speed_reduction, min_rw_speed)
                    X_set = X_speed + random.choice((-1, 1))*random.randrange(0,5) 

            if (np.abs(gyro_y) > Config.DtumbEntry):
                if (tnum%(Control_Sampling*sec2mili)==0): #assume torquer activate based on control sampling when detumbling
                    MT_Y_I = -np.sign(gyro_y)*int(random.randrange(MT_I[1,0], MT_I[1,1]+1))
                    gyro_reduce_rate = np.deg2rad(int(random.randrange(180,226))/1000) # convert from deg/s to rad/s
                    gyro_reduction = -np.sign(gyro_y)*gyro_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
                    gyro_y = gyro_y + gyro_reduction

                    # it may also impact RW
                    RW_reduce_rate = int(random.randrange(5,16)) # number of rpm reduce per second
                    speed_reduction = RW_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
                                    
                    Y_speed = np.sign(Y_speed) * max(abs(Y_speed) - speed_reduction, min_rw_speed)
                    Y_set = Y_speed + random.choice((-1, 1))*random.randrange(0,6) 

            if (np.abs(gyro_z) > Config.DtumbEntry):
                if (tnum%(Control_Sampling*sec2mili)==0): #assume torquer activate based on control sampling when detumbling
                    MT_Z_I = -np.sign(gyro_z)*int(random.randrange(MT_I[1,0], MT_I[1,1]+1))
                    gyro_reduce_rate = np.deg2rad(int(random.randrange(180,226))/1000) # convert from deg/s to rad/s
                    gyro_reduction = -np.sign(gyro_z)*gyro_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
                    gyro_z = gyro_z + gyro_reduction           

                    # it may also impact RW
                    RW_reduce_rate = int(random.randrange(5,16)) # number of rpm reduce per second
                    speed_reduction = RW_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
                                        
                    Z_speed = np.sign(Z_speed) * max(abs(Z_speed) - speed_reduction, min_rw_speed)
                    Z_set = Z_speed + random.choice((-1, 1))*random.randrange(0,6) 
        

        elif (adcs_mode == 3): #sun pointing
            rw_mode = 1
            mt_mode = 1
            if (tnum%(Control_Sampling*sec2mili)==0):
                w_rot = calculate_rotation(satq,pSun,suntgt,control_acc,maxslew,dt/sec2mili)
                w_rot = -w_rot
       
                     
            gyro_x = w_rot[0]
            gyro_y = w_rot[1]
            gyro_z = w_rot[2]
            
        elif (adcs_mode == 4): #nadir pointing
            rw_mode = 2 # set RW to nadir point
            if (tnum%(Control_Sampling*sec2mili)==0):
                w_rot = calculate_rotation(satq,pECI,nadirtgt,control_acc,maxslew,dt/sec2mili)
                w_rot = -w_rot           

      
            gyro_x = w_rot[0]
            gyro_y = w_rot[1]
            gyro_z = w_rot[2]
        
        if (tnum == 0):
            gyro_prev = w_rot
            
            X_speed = int(random.randrange(-900, 901))
            Y_speed = int(random.randrange(-900, 901))
            Z_speed = int(random.randrange(-900, 901))
            X_set = min(max(-9000,int(X_speed + random.choice((-1, 1))*random.randrange(5,51))),9000)        
            Y_set = min(max(-9000,int(Y_speed + random.choice((-1, 1))*random.randrange(5,51))),9000)        
            Z_set = min(max(-9000,int(Z_speed + random.choice((-1, 1))*random.randrange(5,51))),9000)
            X_ramp_t = 0
            Y_ramp_t = 0
            Z_ramp_t = 0
            
            rw_prev[0] = X_speed
            rw_prev[1] = Y_speed
            rw_prev[2] = Z_speed
        
        else:
            inertia_rate_actual = int(random.randrange(250, 351)) # additional rpm require to increase every deg/sec
            inertia_rate = 300
            # how much speed to change
            rotation_diff = w_rot.ravel() - gyro_prev.ravel()
            X_ramp = -np.rad2deg(rotation_diff[0])*inertia_rate 
            Y_ramp = -np.rad2deg(rotation_diff[1])*inertia_rate 
            Z_ramp = -np.rad2deg(rotation_diff[2])*inertia_rate   
            
            if (tnum%(Control_Sampling*sec2mili)==0):
                # only update very X amount of seconds
                # expected rotation speed
                X_set = np.clip(X_ramp + X_speed, -9000, 9000)
                Y_set = np.clip(Y_ramp + Y_speed, -9000, 9000)
                Z_set = np.clip(Z_ramp + Z_speed, -9000, 9000)
            
           
                # the actual ramp rate is different that set speed
                X_ramp_t = np.sign(X_set - X_speed)*max_rw_ramp if  (np.abs(X_set - X_speed)> max_rw_ramp) else (X_set - X_speed)
                Y_ramp_t = np.sign(Y_set - Y_speed)*max_rw_ramp if  (np.abs(Y_set - Y_speed) > max_rw_ramp) else (Y_set - Y_speed)
                Z_ramp_t = np.sign(Z_set - Z_speed)*max_rw_ramp if  (np.abs(Z_set - Z_speed) > max_rw_ramp) else (Z_set - Z_speed)
        
            
            # the actual change of rotation will based on the actual change of speed, but not set speed
            w_rot_actual = np.zeros((3,))
            w_rot_actual[0] = gyro_prev[0]+np.sign(rotation_diff[0])*np.abs(np.deg2rad((X_ramp_t)/inertia_rate_actual))*dt/(Control_Sampling*sec2mili)
            w_rot_actual[1] = gyro_prev[1]+np.sign(rotation_diff[1])*np.abs(np.deg2rad((Y_ramp_t)/inertia_rate_actual))*dt/(Control_Sampling*sec2mili)
            w_rot_actual[2] = gyro_prev[2]+np.sign(rotation_diff[2])*np.abs(np.deg2rad((Z_ramp_t)/inertia_rate_actual))*dt/(Control_Sampling*sec2mili)

            # assign prev gyro to updated rate
            gyro_x = w_rot_actual[0]
            gyro_y = w_rot_actual[1]
            gyro_z = w_rot_actual[2]
            
            
        # only do rotation after done setting RW speed           
        dt_slice = dt / N_slice / sec2mili
        q_temp = satq.ravel()
        for _ in range(N_slice):
            q_temp = attitude.omegafun(w_rot, dt_slice) @ q_temp
            satq = q_temp
        
        # get sun reading for Sun Sensor and gyro reading for IMU during nadir pointing
        pSun_n = pSun/np.linalg.norm(pSun)
        pSun_body = attitude.quaatt(satq)@pSun_n
        sunx = pSun_body[0]
        suny = pSun_body[1]
        sunz = pSun_body[2] 
    
        gyro_prev[0] = gyro_x
        gyro_prev[1] = gyro_y
        gyro_prev[2] = gyro_z
            
        # reaction weheel speed
        ramp_step = dt/(Control_Sampling*sec2mili)
        X_speed = X_speed + X_ramp_t/rw_max_time*ramp_step if (X_speed + X_ramp_t/rw_max_time*ramp_step) < X_set else X_set
        Y_speed = Y_speed + Y_ramp_t/rw_max_time*ramp_step if (Y_speed + Y_ramp_t/rw_max_time*ramp_step) < Y_set else Y_set
        Z_speed = Z_speed + Z_ramp_t/rw_max_time*ramp_step if (Z_speed + Z_ramp_t/rw_max_time*ramp_step) < Z_set else Z_set
        
        x_speed_temp = X_speed
        y_speed_temp = Y_speed
        z_speed_temp = Z_speed
        
        RW_X_V = int(random.randrange(RW_V[0], RW_V[1]+1))
        RW_Y_V = int(random.randrange(RW_V[0], RW_V[1]+1))
        RW_Z_V = int(random.randrange(RW_V[0], RW_V[1]+1))

        RW_X_I = int(random.randrange(RW_I[0,0], RW_I[0,1]+1)) if np.abs(X_ramp_t) < 25 else int(random.randrange(RW_I[1,0], RW_I[1,1]+1))
        RW_Y_I = int(random.randrange(RW_I[0,0], RW_I[0,1]+1)) if np.abs(Y_ramp_t) < 25 else int(random.randrange(RW_I[1,0], RW_I[1,1]+1))
        RW_Z_I = int(random.randrange(RW_I[0,0], RW_I[0,1]+1)) if np.abs(Z_ramp_t) < 25 else int(random.randrange(RW_I[1,0], RW_I[1,1]+1))
        

        # (time_temp.timestamp()-starttime.timestamp())%MT_Sampling
        # Actuator - Torquer
        MT_X_V = int(random.randrange(MT_V[0], MT_V[1]+1))
        MT_Y_V = int(random.randrange(MT_V[0], MT_V[1]+1))
        MT_Z_V = int(random.randrange(MT_V[0], MT_V[1]+1))
        

        if ((tnum%(MT_Sampling*sec2mili)==0) and (mt_mode==1)):            
            RW_reduce_rate = int(random.randrange(100,201)) # number of rpm reduce per second
            MT_X_I = -np.sign(X_speed)*int(random.randrange(MT_I[1,0], MT_I[1,1]+1))
            MT_Y_I = -np.sign(Y_speed)*int(random.randrange(MT_I[1,0], MT_I[1,1]+1))
            MT_Z_I = -np.sign(Z_speed)*int(random.randrange(MT_I[1,0], MT_I[1,1]+1))
            
            speed_reduction = RW_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
            
            X_speed = np.sign(X_speed) * max(abs(X_speed) - speed_reduction, min_rw_speed)
            Y_speed = np.sign(Y_speed) * max(abs(Y_speed) - speed_reduction, min_rw_speed)
            Z_speed = np.sign(Z_speed) * max(abs(Z_speed) - speed_reduction, min_rw_speed)
            
            X_set = X_speed + random.choice((-1, 1))*random.randrange(0,6) 
            Y_set = Y_speed + random.choice((-1, 1))*random.randrange(0,6) 
            Z_set = Z_speed + random.choice((-1, 1))*random.randrange(0,6) 
            
        else:
            mt_mode = 3
            MT_X_I = int(random.randrange(MT_I[0,0], MT_I[0,1]+1))
            MT_Y_I = int(random.randrange(MT_I[0,0], MT_I[0,1]+1))
            MT_Z_I = int(random.randrange(MT_I[0,0], MT_I[0,1]+1))        
        
    else:
        # MODE
        adcs_mode = 2 # 1 = detumbling, 2 = eclipse, 3 =  sunpointing
        rw_mode = 9 # 1 = sunpointing, 9 = momentum hold, 10 = idle
        mt_mode = 3 # 1 = momentum dumping, 2 = detumbling, 3 = idle
        TO_DO_Nadir = 0
        # sun sensor
        sunz = 0 + np.random.normal(0,SS_noise,1)[0]
        sunx = 0 + np.random.normal(0,SS_noise,1)[0]
        suny = 0 + np.random.normal(0,SS_noise,1)[0]
        
        # Actuator - Reaction Wheel
        X_speed = x_speed_temp + np.random.normal(0,RW_noise,1)[0]
        Y_speed = y_speed_temp + np.random.normal(0,RW_noise,1)[0]
        Z_speed = z_speed_temp + np.random.normal(0,RW_noise,1)[0]
        RW_X_V = int(random.randrange(RW_V[0], RW_V[1]+1))
        RW_Y_V = int(random.randrange(RW_V[0], RW_V[1]+1))
        RW_Z_V = int(random.randrange(RW_V[0], RW_V[1]+1))
        RW_X_I = int(random.randrange(RW_I[0,0], RW_I[0,1]+1))
        RW_Y_I = int(random.randrange(RW_I[0,0], RW_I[0,1]+1))
        RW_Z_I = int(random.randrange(RW_I[0,0], RW_I[0,1]+1))

        # Actuator - Torquer
        MT_X_V = int(random.randrange(MT_V[0], MT_V[1]+1))
        MT_Y_V = int(random.randrange(MT_V[0], MT_V[1]+1))
        MT_Z_V = int(random.randrange(MT_V[0], MT_V[1]+1))
        # during eclipse MT do  nothing     
        MT_X_I = int(random.randrange(MT_I[0,0], MT_I[0,1]+1))
        MT_Y_I = int(random.randrange(MT_I[0,0], MT_I[0,1]+1))
        MT_Z_I = int(random.randrange(MT_I[0,0], MT_I[0,1]+1))

        # # simulate momentum hold        
        # gyro_x = gyro_x +  np.random.normal(0,GYRO_noise,1)[0]
        # gyro_y = gyro_y +  np.random.normal(0,GYRO_noise,1)[0]
        # gyro_z = gyro_z +  np.random.normal(0,GYRO_noise,1)[0]
    

    # convert B field from ECI to body frame
    magv = attitude.quaatt(satq)@B_ECI
   
   
    mag_multiplier = random.randrange(125,161)/100
    # Reflect impact of torquers
    if (MT_X_I > 100):
        magv[0] = mag_multiplier*magv[0]
    if (MT_Y_I > 100):
        magv[1] = mag_multiplier*magv[1]
    if (MT_Z_I > 100):
        magv[2] = mag_multiplier*magv[2]

        
    dflist['IMU.A_Magnetometer X'].append(magv[0])
    dflist['IMU.A_Magnetometer Y'].append(magv[1])
    dflist['IMU.A_Magnetometer Z'].append(magv[2])

    dflist['ADCS MODE'].append(int(adcs_mode))
    dflist['RW MODE'].append(int(rw_mode))
    dflist['MT MODE'].append(int(mt_mode))
    
    dflist['ADCS_Quaternion[0]'].append(satq[0])
    dflist['ADCS_Quaternion[1]'].append(satq[1])
    dflist['ADCS_Quaternion[2]'].append(satq[2])
    dflist['ADCS_Quaternion[3]'].append(satq[3])
    
    w_true = np.array([gyro_x,gyro_y,gyro_z]).ravel()
    
    ADIS_gyro = gyromodel(w_true,Config.ADIS_Gyro_Noise,np.zeros((3,1)))
    EPSON_gyro = gyromodel(w_true,Config.EPSON_Gyro_Noise,np.zeros((3,1)))
    dflist['IMU.A_Temperature'].append(int(IMUA_Temp))
    dflist['ADC_IMUA Voltage'].append(int(random.randrange(IMUA_V[0],IMUA_V[1]+1)))
    dflist['ADC_IMUA Current'].append(int(random.randrange(IMUA_I[0],IMUA_I[1]+1)))
    dflist['IMU.A_Gyroscope X'].append(ADIS_gyro.ravel()[0])
    dflist['IMU.A_Gyroscope Y'].append(ADIS_gyro.ravel()[1])
    dflist['IMU.A_Gyroscope Z'].append(ADIS_gyro.ravel()[2])


    dflist['FSS.NZ Sun Vector X'].append(sunx)
    dflist['FSS.NZ Sun Vector Y'].append(suny)
    dflist['FSS.NZ Sun Vector Z'].append(sunz)
        
    dflist['RW.X Set Speed'].append(int(X_speed))
    dflist['RW.X Current Speed'].append(int(X_set))
    dflist['RW.Y Set Speed'].append(int(Y_speed))
    dflist['RW.Y Current Speed'].append(int(Y_set))
    dflist['RW.Z Set Speed'].append(int(Z_set))
    dflist['RW.Z Current Speed'].append(int(Z_speed))
    dflist['ADC_RW X Voltage'].append(RW_X_V)
    dflist['ADC_RW Y Voltage'].append(RW_Y_V)
    dflist['ADC_RW Z Voltage'].append(RW_Z_V)
    dflist['ADC_RW X Current'].append(RW_X_I)
    dflist['ADC_RW Y Current'].append(RW_Y_I)
    dflist['ADC_RW Z Current'].append(RW_Z_I)

    dflist['ADCS_ADC_MT.voltage[0]'].append(MT_X_V)
    dflist['ADCS_ADC_MT.voltage[1]'].append(MT_Y_V)
    dflist['ADCS_ADC_MT.voltage[2]'].append(MT_Z_V)
    dflist['ADCS_ADC_MT.current[0]'].append(MT_X_I)
    dflist['ADCS_ADC_MT.current[1]'].append(MT_Y_I)
    dflist['ADCS_ADC_MT.current[2]'].append(MT_Z_I)

    dflist['pSun[1]'].append(pSun[0])
    dflist['pSun[2]'].append(pSun[1])
    dflist['pSun[3]'].append(pSun[2])
    dflist['SunOccult'].append(int(SunOccult))
    dflist['B_ECEF[1]'].append(B_ECEF[0])
    dflist['B_ECEF[2]'].append(B_ECEF[1])
    dflist['B_ECEF[3]'].append(B_ECEF[2])
    
    dflist['GPS_LockFail'].append(False)
    dflist['IMU_A_OverHeat'].append(False)
    dflist['IMU_A_OverCurrent'].append(False)
    dflist['IMUA_GyroScope_CalibrationError'].append(False)
    dflist['MagnetoMeter_CalibrationError'].append(False)
    dflist['MagneticTorquerFail'].append(False)
    dflist['Reaction_Wheel_NoResponse'].append(False)
    dflist['Reaction_Wheel_Tripped'].append(False)
    dflist['Reaction_Wheel_Saturation'].append(False)
    dflist['ADS_TumblingError'].append(False)




# Inject Fault into Simulated Data
index_now = 0
for idx in range(0,len(error_index_sequence),1):
    if (idx > 0):
        if (int(error_index_sequence[idx]) != int(error_index_sequence[index_now])):
            index_now = idx

    if (int(error_index_sequence[idx]) < 99999):        
        ## GPS Lock Failure
        if (int(error_index_sequence[idx]) == 0):            
            dflist['GPS_LockFail'][idx] = True
            dflist['PARAMETER'][idx] = dflist['PARAMETER'][index_now]            
            dflist['YYYY-mm-ddTHH:MM:SS (Satellite)'][idx] = dflist['YYYY-mm-ddTHH:MM:SS (Satellite)'][index_now]
            dflist['GPS.GPSweek'][idx] = dflist['GPS.GPSweek'][index_now]
            dflist['GPS.GPSmsec'][idx] = dflist['GPS.GPSmsec'][index_now]
            dflist['GPS.rEF.Matrix[1]'][idx] = dflist['GPS.rEF.Matrix[1]'][index_now]
            dflist['GPS.rEF.Matrix[2]'][idx] = dflist['GPS.rEF.Matrix[2]'][index_now]
            dflist['GPS.rEF.Matrix[3]'][idx] = dflist['GPS.rEF.Matrix[3]'][index_now]

        ## IMU Overheat        
        Heat_up_rate = int(random.randrange(10,31))/10
        if (int(error_index_sequence[idx]) == 1):     
            if (idx == index_now):
                IMU_temp = dflist['IMU.A_Temperature'][index_now]       
            elif (IMU_temp <= Overheat_Threshold*1.5):                
                IMU_temp = IMU_temp + Heat_up_rate*dt/sec2mili
            if (IMU_temp > Overheat_Threshold):    
                dflist['IMU_A_OverHeat'][idx] = True
                if (IMU_temp > Overheat_Threshold*1.1):
                    dflist['ADC_IMUA Current'][idx] = int(random.randrange(0,6))
            dflist['IMU.A_Temperature'][idx] = int(IMU_temp)

        ## IMU_A_OverCurrent        
        if (int(error_index_sequence[idx]) == 2):            
            dflist['IMU_A_OverCurrent'][idx] = True
            if (idx == index_now):
                IMU_temp = dflist['IMU.A_Temperature'][index_now]  
            elif (IMU_temp < 70):
                IMU_temp = IMU_temp + Heat_up_rate*dt/sec2mili
            dflist['IMU.A_Temperature'][idx] = int(IMU_temp)
            dflist['ADC_IMUA Current'][idx] = int(random.randrange(250,351))

        ## Gyro Calibration Error
        if (int(error_index_sequence[idx]) == 3):
            if (index_now == idx):
                gyro_bias = np.zeros((3,))
                gyro_bias[0] = np.sign(random.randrange(-100,101))*np.deg2rad(random.randrange(50,201)/1000) # bias random between 0.05 to 0.2 deg/s
                gyro_bias[1] = np.sign(random.randrange(-100,101))*np.deg2rad(random.randrange(50,201)/1000) # bias random between 0.05 to 0.2 deg/s
                gyro_bias[2] = np.sign(random.randrange(-100,101))*np.deg2rad(random.randrange(50,201)/1000) # bias random between 0.05 to 0.2 deg/s  
                satq = np.array([dflist['ADCS_Quaternion[0]'][index_now-1],dflist['ADCS_Quaternion[1]'][index_now-1],dflist['ADCS_Quaternion[2]'][index_now-1],dflist['ADCS_Quaternion[3]'][index_now-1]])
                satq.reshape((4,1))
                w_rot = np.array([dflist['IMU.A_Gyroscope X'][index_now],dflist['IMU.A_Gyroscope Y'][index_now],dflist['IMU.A_Gyroscope Z'][index_now]]).ravel()
            
            pSun = np.array([dflist['pSun[1]'][idx],dflist['pSun[2]'][idx],dflist['pSun[3]'][idx]])
                                              
            if (abs(dflist['ADCS MODE'][idx]) == 3):
            # will only active if during sun pointing
                if (idx%(Control_Sampling*sec2mili)==0):                
                    w_rot = calculate_rotation(satq,pSun,suntgt,control_acc,maxslew,dt/sec2mili)                
                    w_rot = -w_rot
                
            elif (abs(dflist['ADCS MODE'][idx]) == 4):
                if (idx%(Control_Sampling*sec2mili)==0):     
                    w_rot = calculate_rotation(satq,pECI,nadirtgt,control_acc,maxslew,dt/sec2mili)                
                    w_rot = -w_rot
            # N_slice = 10  # into number of substeps        
            dt_slice = dt / N_slice / sec2mili
            q_temp = satq.ravel()
            for _ in range(N_slice):
                q_temp = attitude.omegafun((w_rot.ravel()+gyro_bias.ravel()), dt_slice) @ q_temp
                satq = q_temp
            gyronow = w_rot.ravel()+gyro_bias.ravel()
                
            pSun_n = pSun/np.linalg.norm(pSun)
            pSun_body = attitude.quaatt(satq)@pSun_n
            sunx = pSun_body[0]
            suny = pSun_body[1]
            sunz = pSun_body[2] 
            
            dflist['ADCS_Quaternion[0]'][idx] = satq[0]
            dflist['ADCS_Quaternion[1]'][idx] = satq[1]
            dflist['ADCS_Quaternion[2]'][idx] = satq[2]
            dflist['ADCS_Quaternion[3]'][idx] = satq[3]
            dflist['IMU.A_Gyroscope X'][idx] = gyronow[0]
            dflist['IMU.A_Gyroscope Y'][idx] = gyronow[1]
            dflist['IMU.A_Gyroscope Z'][idx] = gyronow[2]
            dflist['FSS.NZ Sun Vector X'][idx] = sunx
            dflist['FSS.NZ Sun Vector Y'][idx] = suny
            dflist['FSS.NZ Sun Vector Z'][idx] = sunz
            dflist['IMUA_GyroScope_CalibrationError'][idx] = True

        ## Magnetometer Calibration Error
        if (int(error_index_sequence[idx]) == 4):
            dflist['MagnetoMeter_CalibrationError'][idx] = True
            mag_multiplier = random.randrange(150,181)/100
            dflist['IMU.A_Magnetometer X'][idx] = dflist['IMU.A_Magnetometer X'][idx]*mag_multiplier
            dflist['IMU.A_Magnetometer Y'][idx] = dflist['IMU.A_Magnetometer Y'][idx]*mag_multiplier
            dflist['IMU.A_Magnetometer Z'][idx] = dflist['IMU.A_Magnetometer Z'][idx]*mag_multiplier

        ## Magnetic Torquer Failure
        if (int(error_index_sequence[idx]) == 5):
            dflist['MagneticTorquerFail'][idx] = True
            if (index_now == idx):
                Torquer_axis = random.randrange(0,3)
            
            # MT not working, supposedly momentum on RW cannot dump
            if (Torquer_axis == 0):                
                dflist['ADCS_ADC_MT.voltage[0]'][idx] = random.randrange(0,46)
                dflist['ADCS_ADC_MT.current[0]'][idx] = random.randrange(0,11)
                if (np.abs(dflist['RW.X Current Speed'][idx-1]) > np.abs(dflist['RW.X Current Speed'][idx])):
                    dflist['RW.X Current Speed'][idx] = dflist['RW.X Current Speed'][idx-1]
                
            elif (Torquer_axis == 1):                                
                dflist['ADCS_ADC_MT.voltage[1]'][idx] = random.randrange(0,46)
                dflist['ADCS_ADC_MT.current[1]'][idx] = random.randrange(0,11)
                if (np.abs(dflist['RW.Y Current Speed'][idx-1]) > np.abs(dflist['RW.Y Current Speed'][idx])):
                    dflist['RW.Y Current Speed'][idx] = dflist['RW.Y Current Speed'][idx-1]
            else:
                             
                dflist['ADCS_ADC_MT.voltage[2]'][idx] = random.randrange(0,46)
                dflist['ADCS_ADC_MT.current[2]'][idx] = random.randrange(0,11)
                if (np.abs(dflist['RW.Z Current Speed'][idx-1]) > np.abs(dflist['RW.Z Current Speed'][idx])):
                    dflist['RW.Z Current Speed'][idx] = dflist['RW.Z Current Speed'][idx-1]

        ## Reaction Wheel No Response
        if (int(error_index_sequence[idx])  == 6):      
            if (index_now == idx):      
                rw_axis = random.randrange(0,3)
            if (rw_axis == 0):
                if (index_now == idx):
                    rw_speed = dflist['RW.X Current Speed'][idx-1]
                dflist['RW.X Current Speed'][idx] = rw_speed + random.randrange(-5,6)                              
                dflist['Reaction_Wheel_NoResponse'][idx] = True
            
            if (rw_axis == 1):
                if (index_now == idx):
                    rw_speed = dflist['RW.Y Current Speed'][idx-1]                
                dflist['RW.Y Current Speed'][idx] = rw_speed + random.randrange(-5,6) 
                dflist['Reaction_Wheel_NoResponse'][idx] = True
            
            if (rw_axis == 2):
                if (index_now == idx):
                    rw_speed = dflist['RW.Z Current Speed'][idx-1]                 
                dflist['RW.Z Current Speed'][idx] = rw_speed + random.randrange(-5,6) 
                dflist['Reaction_Wheel_NoResponse'][idx] = True
            
        if (int(error_index_sequence[idx]) == 7):            
            rw_axis = random.randrange(0,3)
            if (rw_axis == 0):
                dflist['ADC_RW X Voltage'][idx] = random.randrange(0,45)
                dflist['ADC_RW X Current'][idx] = random.randrange(0,10)
                dflist['Reaction_Wheel_Tripped'][idx] = True
            if (rw_axis == 1):
                dflist['ADC_RW Y Voltage'][idx] = random.randrange(0,45)
                dflist['ADC_RW Y Current'][idx] = random.randrange(0,10)
                dflist['Reaction_Wheel_Tripped'][idx] = True
            if (rw_axis == 2):
                dflist['ADC_RW Z Voltage'][idx] = random.randrange(0,45)
                dflist['ADC_RW Z Current'][idx] = random.randrange(0,10)
                dflist['Reaction_Wheel_Tripped'][idx] = True        
        
        # RW saturation
        if (int(error_index_sequence[idx]) == 8):
            if (index_now == idx):
                rw_axis = random.randrange(0,3)
            
            if (rw_axis == 0):
                if (index_now == idx):
                    saturate_speed = dflist['RW.X Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    if (idx%(Control_Sampling*sec2mili) == 0):
                        dflist['RW.X Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                    else:
                        dflist['RW.X Set Speed'][idx] = dflist['RW.X Set Speed'][idx-1]
                else:
                    if (idx%(Control_Sampling*sec2mili) == 0):
                        dflist['RW.X Set Speed'][idx] = saturate_speed+random.randrange(-5,5)  
                    else:
                        dflist['RW.X Set Speed'][idx] = dflist['RW.X Set Speed'][idx-1]                                
                                
                dflist['RW.X Current Speed'][idx] =  saturate_speed                
                
            if (rw_axis == 1):
                if (index_now == idx):
                    saturate_speed = dflist['RW.Y Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    if (idx%(Control_Sampling*sec2mili) == 0):
                        dflist['RW.Y Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                    else:
                        dflist['RW.Y Set Speed'][idx] = dflist['RW.Y Set Speed'][idx-1]
                else:
                    if (idx%(Control_Sampling*sec2mili) == 0):
                        dflist['RW.Y Set Speed'][idx] = saturate_speed+random.randrange(-5,5)  
                    else:
                        dflist['RW.Y Set Speed'][idx] = dflist['RW.Y Set Speed'][idx-1]                                
                                
                dflist['RW.Y Current Speed'][idx] =  saturate_speed 
                
            if (rw_axis == 2):
                if (index_now == idx):
                    saturate_speed = dflist['RW.Z Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    if (idx%(Control_Sampling*sec2mili) == 0):
                        dflist['RW.Z Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                    else:
                        dflist['RW.Z Set Speed'][idx] = dflist['RW.Z Set Speed'][idx-1]
                else:
                    if (idx%(Control_Sampling*sec2mili) == 0):
                        dflist['RW.Z Set Speed'][idx] = saturate_speed+random.randrange(-5,5)  
                    else:
                        dflist['RW.Z Set Speed'][idx] = dflist['RW.Z Set Speed'][idx-1]                                  
                                
                dflist['RW.Z Current Speed'][idx] =  saturate_speed 
                
            if (dflist['Reaction_Wheel_Saturation'][idx] == True):
                mt_mode = 1
                mag_multiplier = random.randrange(125,160)/100    
                dflist['MT MODE'][idx] = int(mt_mode)
                # Torquer activated for momentum dumping
                # magnetometer corrupted due to torquer
                if (rw_axis == 0):
                    MT_X_I = int(random.randrange(MT_I[1,0], MT_I[1,1]))
                    dflist['ADCS_ADC_MT.current[0]'][idx] = MT_X_I                
                    dflist['IMU.A_Magnetometer X'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer X'][idx])
                elif (rw_axis == 1):
                    MT_Y_I = int(random.randrange(MT_I[1,0], MT_I[1,1]))
                    dflist['ADCS_ADC_MT.current[1]'][idx] =MT_Y_I
                    dflist['IMU.A_Magnetometer Y'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer Y'][idx])
                else:
                    MT_Z_I = int(random.randrange(MT_I[1,0], MT_I[1,1])) 
                    dflist['ADCS_ADC_MT.current[2]'][idx] =MT_Z_I
                    dflist['IMU.A_Magnetometer Z'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer Z'][idx])

        ## Satellite Tumbling
        if (int(error_index_sequence[idx]) == 9):
            if (index_now == idx):
                gyro = np.array([dflist['IMU.A_Gyroscope X'][idx-1],dflist['IMU.A_Gyroscope Y'][idx-1],dflist['IMU.A_Gyroscope Z'][idx-1]])
                gyro_rate =np.zeros((3,))
                gyro_rate[0] = np.sign(gyro.ravel()[0])*random.randrange(500,751)/1000
                gyro_rate[1] = np.sign(gyro.ravel()[1])*random.randrange(500,751)/1000
                gyro_rate[2] = np.sign(gyro.ravel()[2])*random.randrange(500,751)/1000
                adcs_mode = dflist['ADCS MODE'][idx]                   
            
            if (dflist['ADS_TumblingError'][idx] == False):
                gyro = gyro.ravel() + gyro_rate.ravel()*dt/sec2mili
            
            
            B_strength = np.linalg.norm(np.array([dflist['B_ECEF[1]'][idx],dflist['B_ECEF[2]'][idx],dflist['B_ECEF[3]'][idx]]))
            rw_speed = np.array([dflist['RW.X Current Speed'][idx],dflist['RW.Y Current Speed'][idx],dflist['RW.Z Current Speed'][idx]])
            rw_set_speed = np.array([dflist['RW.X Set Speed'][idx],dflist['RW.Y Set Speed'][idx],dflist['RW.Z Set Speed'][idx]])
            sunocc = dflist['SunOccult'][idx]
            gyro, rw_speed, rw_set_speed, adcs_mode, mt_mode, rw_mode, MT_X_I, MT_Y_I, MT_Z_I = detumbling_ornot(gyro, adcs_mode, rw_speed, rw_set_speed, Config,MT_I, dt, sec2mili, B_strength, min_rw_speed, sunocc)
            
            if (adcs_mode == 1):
                dflist['ADS_TumblingError'][idx] = True           
          
            dflist['ADCS MODE'][idx] = int(adcs_mode)
            dflist['RW MODE'][idx] = int(rw_mode)
            dflist['MT MODE'][idx] = int(mt_mode)
            dflist['IMU.A_Gyroscope X'][idx] = gyro[0]
            dflist['IMU.A_Gyroscope Y'][idx] = gyro[1]
            dflist['IMU.A_Gyroscope Z'][idx] = gyro[2]
            
            if (idx%(Control_Sampling*sec2mili)==0):
                dflist['RW.X Current Speed'][idx] = rw_speed[0]
                dflist['RW.Y Current Speed'][idx] = rw_speed[1]
                dflist['RW.Z Current Speed'][idx] = rw_speed[2]
                dflist['RW.X Set Speed'][idx] = rw_set_speed[0]
                dflist['RW.Y Set Speed'][idx] = rw_set_speed[1]
                dflist['RW.Z Set Speed'][idx] = rw_set_speed[2]
            else:
                dflist['RW.X Current Speed'][idx] = dflist['RW.X Current Speed'][idx-1]
                dflist['RW.Y Current Speed'][idx] = dflist['RW.Y Current Speed'][idx-1]
                dflist['RW.Z Current Speed'][idx] = dflist['RW.Z Current Speed'][idx-1]
                dflist['RW.X Set Speed'][idx] = dflist['RW.X Set Speed'][idx-1]
                dflist['RW.Y Set Speed'][idx] = dflist['RW.Y Set Speed'][idx-1]
                dflist['RW.Z Set Speed'][idx] = dflist['RW.Z Set Speed'][idx-1]
            # Torquer activated due to detumbling
            # magnetometer corrupted due to torquer
            mag_multiplier = random.randrange(125,160)/100   
            if (np.abs(MT_X_I) > 0):
                dflist['ADCS_ADC_MT.current[0]'][idx] = MT_X_I
                dflist['IMU.A_Magnetometer X'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer X'][idx])
            if (np.abs(MT_Y_I) > 0):
                dflist['ADCS_ADC_MT.current[1]'][idx] =MT_Y_I
                dflist['IMU.A_Magnetometer Y'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer Y'][idx])
            if (np.abs(MT_Z_I) > 0):
                dflist['ADCS_ADC_MT.current[2]'][idx] =MT_Z_I
                dflist['IMU.A_Magnetometer Z'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer Z'][idx])
             
            
            
           

        ## MagneticTorquerFail + Reaction_Wheel_Saturation
        if (int(error_index_sequence[idx]) == 78):
            dflist['MagneticTorquerFail'][idx] = True
            if (index_now == idx):
                Torquer_axis = random.randrange(0,3)
                rw_axis = random.randrange(0,3)
            
            # MT not working, supposedly momentum on RW cannot dump
            if (Torquer_axis == 0):                
                dflist['ADCS_ADC_MT.voltage[0]'][idx] = random.randrange(0,46)
                dflist['ADCS_ADC_MT.current[0]'][idx] = random.randrange(0,11)
                if (index_now == idx):
                    saturate_speed = dflist['RW.X Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    dflist['RW.X Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                else:
                    dflist['RW.X Set Speed'][idx] = saturate_speed+random.randrange(-5,5)                                  
                                
                dflist['RW.X Current Speed'][idx] =  saturate_speed                
                
            elif (Torquer_axis == 1):                                
                dflist['ADCS_ADC_MT.voltage[1]'][idx] = random.randrange(0,46)
                dflist['ADCS_ADC_MT.current[1]'][idx] = random.randrange(0,11)
                
                if (index_now == idx):
                    saturate_speed = dflist['RW.Y Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    dflist['RW.Y Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                else:
                    dflist['RW.Y Set Speed'][idx] = saturate_speed+random.randrange(-5,5)                                  
                                
                dflist['RW.Y Current Speed'][idx] =  saturate_speed 
            else:
                                
                dflist['ADCS_ADC_MT.voltage[2]'][idx] = random.randrange(0,46)
                dflist['ADCS_ADC_MT.current[2]'][idx] = random.randrange(0,11)
                if (index_now == idx):
                    saturate_speed = dflist['RW.Z Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    dflist['RW.Z Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                else:
                    dflist['RW.Z Set Speed'][idx] = saturate_speed+random.randrange(-5,5)                                  
                                
                dflist['RW.Z Current Speed'][idx] =  saturate_speed         
        
        
        ## Reaction_Wheel_Saturation + Satellite Tumbling
        if (int(error_index_sequence[idx]) == 89):
            # saturate first then tumbling                            
            if (index_now == idx):
                rw_axis = random.randrange(0,3)
                saturate_index = 0
                gyro = np.array([dflist['IMU.A_Gyroscope X'][idx-1],dflist['IMU.A_Gyroscope Y'][idx-1],dflist['IMU.A_Gyroscope Z'][idx-1]])
            if (rw_axis == 0):
                if (index_now == idx):
                    saturate_speed = dflist['RW.X Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    dflist['RW.X Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                else:
                    dflist['RW.X Set Speed'][idx] = saturate_speed+random.randrange(-5,5)                                  
                                
                dflist['RW.X Current Speed'][idx] =  saturate_speed                
                
            if (rw_axis == 1):
                if (index_now == idx):
                    adcs_mode = dflist['ADCS MODE'][idx] 
                    saturate_speed = dflist['RW.Y Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    dflist['RW.Y Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                else:
                    dflist['RW.Y Set Speed'][idx] = saturate_speed+random.randrange(-5,5)                                  
                                
                dflist['RW.Y Current Speed'][idx] =  saturate_speed 
                
            if (rw_axis == 2):
                if (index_now == idx):
                    saturate_speed = dflist['RW.Z Current Speed'][idx]
                    saturate_rate = np.sign(saturate_speed)*random.randrange(450,601)                
                saturate_speed = saturate_speed + saturate_rate*dt/sec2mili
                if (np.abs(saturate_speed) >= 9000):
                    rw_mode = 10
                    mt_mode = 3
                    saturate_speed = np.sign(saturate_speed)*9000
                    dflist['Reaction_Wheel_Saturation'][idx] = True
                    dflist['RW MODE'][idx] = int(rw_mode)
                    dflist['MT MODE'][idx] = int(mt_mode)
                    dflist['RW.Z Set Speed'][idx] = np.sign(saturate_speed)*random.randrange(0000,8900)    
                else:
                    dflist['RW.Z Set Speed'][idx] = saturate_speed+random.randrange(-5,5)                                  
                                
                dflist['RW.Z Current Speed'][idx] =  saturate_speed 
                
            if (dflist['Reaction_Wheel_Saturation'][idx] == True):
                mt_mode = 1
                mag_multiplier = random.randrange(125,160)/100    
                dflist['MT MODE'][idx] = int(mt_mode)
                # Torquer activated for momentum dumping
                # magnetometer corrupted due to torquer
                if (rw_axis == 0):
                    MT_X_I = int(random.randrange(MT_I[1,0], MT_I[1,1]))
                elif (rw_axis == 1):
                    MT_Y_I = int(random.randrange(MT_I[1,0], MT_I[1,1]))
                else:
                    MT_Z_I = int(random.randrange(MT_I[1,0], MT_I[1,1])) 
            
                
            if ((saturate_index == 0) and (rw_mode == 10)):
                saturate_index = idx                    
                gyro_rate =np.zeros((3,))
                # only the saturated rw axis will incrase spin
                axis_to_change = np.sign(gyro.ravel()[rw_axis])
                gyro_rate[rw_axis] = axis_to_change*random.randrange(500,751)/1000
            
            if (dflist['ADS_TumblingError'][idx] == False):
                gyro = gyro.ravel() + gyro_rate.ravel()*dt/sec2mili
            
            
            B_strength = np.linalg.norm(np.array([dflist['B_ECEF[1]'][idx],dflist['B_ECEF[2]'][idx],dflist['B_ECEF[3]'][idx]]))
            rw_speed = np.array([dflist['RW.X Current Speed'][idx],dflist['RW.Y Current Speed'][idx],dflist['RW.Z Current Speed'][idx]])
            rw_set_speed = np.array([dflist['RW.X Set Speed'][idx],dflist['RW.Y Set Speed'][idx],dflist['RW.Z Set Speed'][idx]])
            sunocc = dflist['SunOccult'][idx]
            gyro, rw_speed, rw_set_speed, adcs_mode, mt_mode, rw_mode, MT_X_Iw, MT_Y_Iw, MT_Z_Iw = detumbling_ornot(gyro, adcs_mode, rw_speed, rw_set_speed, Config,MT_I, dt, sec2mili, B_strength, min_rw_speed, sunocc)

            if (idx%(Control_Sampling*sec2mili)==0):
                dflist['RW.X Current Speed'][idx] = rw_speed[0]
                dflist['RW.Y Current Speed'][idx] = rw_speed[1]
                dflist['RW.Z Current Speed'][idx] = rw_speed[2]
                dflist['RW.X Set Speed'][idx] = rw_set_speed[0]
                dflist['RW.Y Set Speed'][idx] = rw_set_speed[1]
                dflist['RW.Z Set Speed'][idx] = rw_set_speed[2]
            else:
                dflist['RW.X Current Speed'][idx] = dflist['RW.X Current Speed'][idx-1]
                dflist['RW.Y Current Speed'][idx] = dflist['RW.Y Current Speed'][idx-1]
                dflist['RW.Z Current Speed'][idx] = dflist['RW.Z Current Speed'][idx-1]
                dflist['RW.X Set Speed'][idx] = dflist['RW.X Set Speed'][idx-1]
                dflist['RW.Y Set Speed'][idx] = dflist['RW.Y Set Speed'][idx-1]
                dflist['RW.Z Set Speed'][idx] = dflist['RW.Z Set Speed'][idx-1]

            
            if (np.abs(MT_X_Iw) > 0):
                MT_X_I = MT_X_Iw   
            if (np.abs(MT_Y_Iw) > 0):
                MT_Y_I = MT_Y_Iw
            if (np.abs(MT_Z_Iw) > 0):
                MT_Z_I = MT_Z_Iw  
            if (adcs_mode == 1):
                dflist['ADS_TumblingError'][idx] = True           
            
            dflist['ADCS MODE'][idx] = int(adcs_mode)            
            dflist['MT MODE'][idx] = int(mt_mode)
            dflist['IMU.A_Gyroscope X'][idx] = gyro[0]
            dflist['IMU.A_Gyroscope Y'][idx] = gyro[1]
            dflist['IMU.A_Gyroscope Z'][idx] = gyro[2]
            
                   
            # Torquer activated due to detumbling or desaturation
            # magnetometer corrupted due to torquer
            mag_multiplier = random.randrange(125,160)/100   
            if (np.abs(MT_X_I) > 0):
                dflist['ADCS_ADC_MT.current[0]'][idx] = MT_X_I
                dflist['IMU.A_Magnetometer X'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer X'][idx])
            if (np.abs(MT_Y_I) > 0):
                dflist['ADCS_ADC_MT.current[1]'][idx] =MT_Y_I
                dflist['IMU.A_Magnetometer Y'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer Y'][idx])
            if (np.abs(MT_Z_I) > 0):
                dflist['ADCS_ADC_MT.current[2]'][idx] =MT_Z_I
                dflist['IMU.A_Magnetometer Z'][idx] = mag_multiplier*(dflist['IMU.A_Magnetometer Z'][idx])
            
        # IMU_A_OverCurrent + GPS_Lockfail    
        if (int(error_index_sequence[idx]) == 20):       
            ## GPS Lock Failure            i          
            dflist['GPS_LockFail'][idx] = True
            dflist['PARAMETER'][idx] = dflist['PARAMETER'][index_now]            
            dflist['YYYY-mm-ddTHH:MM:SS (Satellite)'][idx] = dflist['YYYY-mm-ddTHH:MM:SS (Satellite)'][index_now]
            dflist['GPS.GPSweek'][idx] = dflist['GPS.GPSweek'][index_now]
            dflist['GPS.GPSmsec'][idx] = dflist['GPS.GPSmsec'][index_now]
            dflist['GPS.rEF.Matrix[1]'][idx] = dflist['GPS.rEF.Matrix[1]'][index_now]
            dflist['GPS.rEF.Matrix[2]'][idx] = dflist['GPS.rEF.Matrix[2]'][index_now]
            dflist['GPS.rEF.Matrix[3]'][idx] = dflist['GPS.rEF.Matrix[3]'][index_now]
            
            dflist['IMU_A_OverCurrent'][idx] = True
            if (idx == index_now):
                IMU_temp = dflist['IMU.A_Temperature'][index_now]  
            elif (IMU_temp < 70):
                IMU_temp = IMU_temp + Heat_up_rate*dt/sec2mili
            dflist['IMU.A_Temperature'][idx] = int(IMU_temp)
            dflist['ADC_IMUA Current'][idx] = int(random.randrange(250,351))
            
        # IMU_A_OverCurrent + Reaction Wheel No Response    
        if (int(error_index_sequence[idx]) == 26):     
            if (index_now == idx):      
                rw_axis = random.randrange(0,3) 
            dflist['IMU_A_OverCurrent'][idx] = True
            if (idx == index_now):
                IMU_temp = dflist['IMU.A_Temperature'][index_now]  
            elif (IMU_temp < 70):
                IMU_temp = IMU_temp + Heat_up_rate*dt/sec2mili
            dflist['IMU.A_Temperature'][idx] = int(IMU_temp)
            dflist['ADC_IMUA Current'][idx] = int(random.randrange(250,351))
            
            if (rw_axis == 0):
                if (index_now == idx):
                    rw_speed = dflist['RW.X Current Speed'][idx-1]
                dflist['RW.X Current Speed'][idx] = rw_speed + random.randrange(-5,6)                              
                dflist['Reaction_Wheel_NoResponse'][idx] = True
            
            if (rw_axis == 1):
                if (index_now == idx):
                    rw_speed = dflist['RW.Y Current Speed'][idx-1]                
                dflist['RW.Y Current Speed'][idx] = rw_speed + random.randrange(-5,6) 
                dflist['Reaction_Wheel_NoResponse'][idx] = True
            
            if (rw_axis == 2):
                if (index_now == idx):
                    rw_speed = dflist['RW.Z Current Speed'][idx-1]                 
                dflist['RW.Z Current Speed'][idx] = rw_speed + random.randrange(-5,6) 
                dflist['Reaction_Wheel_NoResponse'][idx] = True
            
filename = 'ADCS_'+str(dflist['PARAMETER'][0])+'.csv'

for key in ['pSun[1]', 'pSun[2]', 'pSun[3]', 'SunOccult','B_ECEF[1]','B_ECEF[2]','B_ECEF[3]']:
    dflist.pop(key, None)  # None prevents an error if the key doesn't exist
pd.DataFrame(dflist).to_csv(filename,index=False)
