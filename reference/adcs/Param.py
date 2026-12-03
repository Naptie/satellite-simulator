from datetime import datetime, timezone
import numpy as np
import math
class Param:


    # Attitude Parameters, q
    Q_INITIAL = np.array([[1,0,0,0]]).ravel()
    Q_TARGET = np.array([[1,0,0,0]]).ravel()
    # Rotation Rate, w
    Omega_INITIAL = np.array([[5,5,5]]).ravel()
    # Omega_INITIAL = np.array([[0.01,-0.01,0.01]]).ravel()
    # Momentum Initial, h
    Momentum_INITIAL = np.array([[0,0,0]]).ravel()
    # Dipole moment, m
    Dipole_INITIAL = np.array([[0,0,0]]).ravel()
    DipoleMax = 0.9
    # Controller
    #  MPC Properties
    # MPC Control Horizon
    MPCPrediction = 14 #Np
    # MPC Control Horizon
    MPCControl = 1 #Nc
    #  MPCtimestep =2;
    MPCtimestep =2

    #  Detumbling Properties
    DtumSwitch = 1 
    DtumLow = math.radians(3)
    DtumHi = math.radians(5)
    
    
    # Inertia of Flywheel
    RWInertia = 0.00001959 #kgm2 RW18 Flywheel 0.00001917 + motor J 0.00000042
    # Maximum Torque of RW  
    MaxRWTorque = 4.12344/1000 #Nm                   
    # RW PWM Resolution
    PWMResolution =16
    # Faulhaber RW Steady State Performance (RMS) in RPM
    RW_SS_Performance = 10/3
    # Max. RPM of Faulhaber RW
    RW_MaxRPM = 9000 
    # Maximum Angular Momentum of RW
    MaxAngularMomentum = RW_MaxRPM *math.pi/30 * RWInertia #Nms FF Faulhaber , hmax
    # MaxAngularMomentum = MaxAngularMomentum *0.9
    # Initial RW Angular Momentum
    # RWHInitial =-1*MaxAngularMomentum;
    RWHInitial = 0
    ResidualDipole = 0.1
    
    
    # STAR.MPC = Controller_MPC_Satellite(  );
    
    # Mechanical Hardware Properties
    # Lumelite 4
    # Inertia = np.array([[0.434512, 0.0045502146, -0.04197231], [0.0045502146, 0.380658, -0.0004171015], [-0.04197231, -0.0004171015, 0.433938]])
    # Lumelite 1
    Inertia = np.array([[0.24358, 0.15, 0.16],[0.25, 0.226234, -0.15],[ -0.2, -0.21, 0.29928]])