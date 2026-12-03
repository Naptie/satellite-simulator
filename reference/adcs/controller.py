import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from dataclasses import dataclass
from typing import Callable
import random
from attitude import principal_angle_to_q, quaatt, qerr_to_123error

FloatArray = NDArray[np.float64]

def gyromodel(w_true,sigma,bias):
    noise = np.deg2rad(np.random.randn(3, 1) * sigma)
    
    return w_true.reshape((3,1)) + noise.reshape((3,1)) + bias.reshape((3,1))


def magsensormodel( igrf_body, sigma_mag_noise):

    noise = np.random.randn(3) * sigma_mag_noise

    return np.asarray(igrf_body).reshape((3,1)) + noise.reshape((3,1))


def sun_sensor_model(sun_body: np.ndarray, sigma: float) -> np.ndarray:
    # Angular error (convert degrees to radians)
    error = np.deg2rad(np.random.randn() * sigma)

    # Random rotation axis
    v_axis = np.random.randn(3)
    v_axis /= np.linalg.norm(v_axis)

    # Quaternion from axis-angle
    q_sun_noise = principal_angle_to_q(angle=error, v_axis=v_axis, method=1)

    # Rotate the sun vector
    sun_error_body = quaatt(q_sun_noise, method=1)@sun_body.ravel()

    return sun_error_body

def c2dzoh(a, b, T):
    a = np.asarray(a, dtype=float)

    if b is None:
        b = np.zeros((a.shape[0], 1))
    else:
        b = np.asarray(b, dtype=float)

    ra, ca = a.shape

    if b.size == 0:
        b = np.zeros((ra, 1))

    rb, cb = b.shape

    if ra != rb:
        raise ValueError(
            "The number of rows in a must equal the number of rows in b."
        )

    if ra != ca:
        raise ValueError("a must be square.")

    upper = np.hstack((a * T, b * T))
    lower = np.zeros((cb, ra + cb))

    q = expm(np.vstack((upper, lower)))

    f = q[:ra, :ra]
    g = q[:ra, ra:ra + cb]

    return f, g

def predictions(A, B, C, N1, N2, Nu):   

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    C = np.asarray(C, dtype=float)

    controls = B.shape[1]

    # ------------------------
    # Phi
    # ------------------------
    Phi_rows = []

    for m in range(N1, N2 + 1):
        phi = C.copy()
        for _ in range(m):
            phi = phi @ A
        Phi_rows.append(phi)

    Phi = np.vstack(Phi_rows)

    # ------------------------
    # Gamma
    # ------------------------
    Gamma_rows = []
    gamma_sum = np.zeros((C.shape[0], controls))

    for m in range(1, N2 - N1 + 2):
        g = C @ np.linalg.matrix_power(A, m - 1) @ B
        gamma_sum = gamma_sum + g
        Gamma_rows.append(gamma_sum.copy())

    Gamma = np.vstack(Gamma_rows)

    # ------------------------
    # G
    # ------------------------
    G_rows = []

    for r in range(N1, N2 + 1):

        row_blocks = []

        for c in range(1, Nu + 1):

            if (r - c) >= 0:

                g = C.copy()

                for _ in range(r - c):
                    g = g @ A

                g = g @ B

            else:

                g = np.zeros((C.shape[0], controls)) # could be this one instead
                g = np.zeros((controls, controls))

            row_blocks.append(g)

        G_rows.append(np.hstack(row_blocks))

    G = np.vstack(G_rows)

    return Phi, Gamma, G

@dataclass
class MPCSatellite:
    X: FloatArray
    Y: FloatArray
    Phi: FloatArray
    G: FloatArray
    Receeding: FloatArray
    M: FloatArray
    H: FloatArray
    timestep: float
    Np: int
    Nc: int
    hmax: float | FloatArray
    bias: FloatArray
    
def controller_mpc_satellite(Inertia, SamplingTime, Np, Nc, hmax)->MPCSatellite:


    bias=np.zeros((3)) #assume no bias initially
    # Continuous-time state-space model
    #
    # A = [zeros(3,3), 0.5*eye(3);
    #      zeros(3,6)]
    A = np.block([[np.zeros((3, 3)), 0.5 * np.eye(3)],[np.zeros((3, 3)), np.zeros((3, 3))]])
    # B = [zeros(3,3);
    #      inv(Inertia)]
    #
    # np.linalg.solve is preferable to explicitly calculating the inverse.
    B = np.vstack([np.zeros((3, 3)), np.linalg.inv(Inertia)])

    # C = [eye(3), zeros(3,3)]
    C = np.hstack([np.eye(3), np.zeros((3, 3))])
   
    X, Y = c2dzoh(A,B,SamplingTime)

    Phi, _,G = predictions(A=X, B=Y, C=C, N1=1, N2=Np, Nu=Nc)
    Phi = np.asarray(Phi, dtype=float)
    G = np.asarray(G, dtype=float)

    # Number of control inputs
    controls = B.shape[1]

   
    receding = np.hstack([np.eye(controls),np.zeros((controls, controls * (Nc - 1)))])
    
    identity_constraint = np.vstack([-np.eye(3),np.eye(3)])
    zero_constraint = np.zeros((2 * 3, 3))

    M_rows = []

    for count_nc in range(1, Nc + 1):
        block_row = []

        for control_index in range(1, Nc + 1):
            if control_index <= count_nc:
                block_row.append(identity_constraint)
            else:
                block_row.append(zero_constraint)

        M_rows.append(np.hstack(block_row))

    M = np.vstack(M_rows)

    # MATLAB:
    # MPC.H = MPC.G' * MPC.G + eye(3*Nc)
    #
    # Use controls rather than hard-coding 3.
    H = G.T @ G + np.eye(3*Nc)

    return MPCSatellite(
        X=X,
        Y=Y,
        Phi=Phi,
        G=G,
        Receeding=receding,
        M=M,
        H=H,
        timestep=SamplingTime,
        Np=Np,
        Nc=Nc,
        hmax=hmax,
        bias=bias
    )

def Pointing_Error(q,sunVector):
    refVec = np.array([0,0,-1])

    dotp = np.dot(refVec.ravel(), sunVector.ravel())
    dotp = np.min([np.max([dotp,-1]),1])
    PointingError = np.arccos(dotp)

    roll,pitch,yaw = qerr_to_123error(q=q, method=1)

    return PointingError, roll, pitch, yaw

def multi_time_step(simulation_step, time_step, current_index, run_index):
    # if time_step % simulation_step == 0:
    steps = int(time_step / simulation_step)

    if run_index > steps:
        return False
    elif (current_index - 1) % steps == (run_index - 1):
        return True
    else:
        return False
    # else:
    #     return False


def Detumb_Conrol(B, Btrue, w, K,DipoleMax=1):

    B_norm_squared = np.dot(B.ravel(), B.ravel())
    dipole_temp = -K/(np.linalg.norm(B)**2)*np.cross(B.ravel(),w.ravel())
    dipole = np.zeros((3))
    
    for i in range(0,3):
        dipole[i] = np.sign(dipole_temp[i])*DipoleMax
   
    Actuation = np.cross(dipole,Btrue*1e-9)

    return Actuation, dipole
    

def MomentumDumpling_Control(B,Btrue,h,K,Hn=np.zeros((3)),DipoleMax=1):

    dH = h - Hn
    dipole_temp = -K/(np.linalg.norm(B)**2)*np.cross(B.ravel(),dH.ravel())
    dipole = np.zeros((3))

    for i in range(0,3):
        dipole[i] = np.sign(dipole_temp[i])*DipoleMax

    Actuation = np.cross(dipole,Btrue*1e-9)

    return Actuation, dipole

def QError_MPC(MPCSatellite, w, QTrackError, QTrackLinearization, bias, Control_Weightage, method=1):
    # method = 0 when q[3] is scalar
    # method = 1 when q[0] is scalar
    w = w.reshape((3,1))
    bias = bias.reshape((3,1))
    QTrackLinearization = QTrackLinearization.reshape((3,1))
    if (method == 0):
        Qtemp = QTrackError.copy()
        QTrackError[0] = Qtemp[-1]
        QTrackError[1:] = Qtemp[0:3]

    if (QTrackError[0] < 0):
        QTrackControl = -QTrackError[1:]
    else:
        QTrackControl = QTrackError[1:]

    Y = np.zeros((3 * MPCSatellite.Np, 1))
    
    QTrackGain =(MPCSatellite.Receeding@np.linalg.inv(MPCSatellite.G.T@MPCSatellite.G+ Control_Weightage*np.eye(3*MPCSatellite.Nc)) @MPCSatellite.G.T)@(-MPCSatellite.Phi)
    Actuator = QTrackGain@np.vstack((QTrackControl.reshape((3,1)),(w-bias-QTrackLinearization).reshape((3,1)))).ravel()

    return Actuator, QTrackGain, QTrackControl

    
def rw_model(Actuator_T, h, Param, MPCTimeStep):    
    # Reaction-wheel actuator model.
    # ---------------------------------------------------------
    # Apply reaction-wheel torque limit
    # ---------------------------------------------------------
    Actuator_T = np.clip(Actuator_T,-Param.MaxRWTorque,Param.MaxRWTorque)
    
    # ---------------------------------------------------------
    # Apply angular-momentum limit
    # ---------------------------------------------------------
    check_h = (h - Actuator_T * MPCTimeStep).ravel()
    

    for i in range(3):
        if abs(check_h[i]) > Param.MaxAngularMomentum:           
            Actuator_T[i] = (h[i] - np.sign(check_h[i])*Param.MaxAngularMomentum) / MPCTimeStep
    
    # ---------------------------------------------------------
    # Apply Faulhaber acceleration limit
    # ---------------------------------------------------------
    required_acceleration = Actuator_T/ Param.RWInertia  # rad/s²

    available_acceleration_revps2 = np.round(required_acceleration / (2.0 * np.pi) )
    available_acceleration = (available_acceleration_revps2 * 2.0 * np.pi)

    alpha = available_acceleration
    alpha_revps2 = available_acceleration_revps2

    # Recalculate achievable torque
    Actuator_T = alpha * Param.RWInertia
    
    # ---------------------------------------------------------
    # Add steady-state reaction-wheel disturbance
    # ---------------------------------------------------------
    Torque_ideal = Actuator_T.copy()

    ss_error_rpm = (Param.RW_SS_Performance*np.random.randn(3, 1) )

    # Convert rpm to rad/s
    ss_error_radps = ss_error_rpm * (2.0 * np.pi / 60.0)

    rw_disturbance_torque = (ss_error_radps/MPCTimeStep)*Param.RWInertia

    Actuator_T = Actuator_T.ravel()+ rw_disturbance_torque.ravel()

    return Actuator_T, Torque_ideal, alpha, alpha_revps2


import numpy as np


def verror(v1, v2):    

    v1 = np.asarray(v1, dtype=float).reshape(3)
    v2 = np.asarray(v2, dtype=float).reshape(3)

    # Normalize
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)

    # Dot product
    dotp = np.dot(v1.ravel(), v2.ravel())

    # Prevent numerical errors
    dotp = np.clip(dotp, -1.0, 1.0)

    # Angle in degrees
    error = np.degrees(np.arccos(dotp))

    return error


def calculate_rotation(satq,ptgt,tgt,control_acc,maxslew,dt):

    ptgt_n = ptgt/np.linalg.norm(ptgt)
    ptgt_body = quaatt(satq,method=0)@ptgt_n
    paxis = np.cross(ptgt_body,tgt)
    pangle = np.arccos(np.dot(ptgt_body,tgt))
    if (np.rad2deg(pangle) < control_acc): # no need to steer if within a control accuracy
        pangle = 0
                    
    if ((pangle/dt) > maxslew):
        w_rot = maxslew*paxis
    else:
        w_rot = pangle/dt*paxis           
    return w_rot

def detumbling_ornot(gyro, adcs_mode, rw_speed, rw_set_speed, Config,MT_I, dt, sec2mili, B_strength, min_rw_speed, sunoccult):
    gyro_x = gyro[0]
    gyro_y = gyro[1]
    gyro_z = gyro[2]
    
    X_speed = rw_speed[0]
    Y_speed = rw_speed[1]
    Z_speed = rw_speed[2]
    
    X_set = rw_set_speed[0]
    Y_set = rw_set_speed[1]
    Z_set = rw_set_speed[2]
    
    rw_mode = 9 if sunoccult else 1
    mt_mode = 1 if sunoccult else 3
    
    
    MT_X_I = 0
    MT_Y_I = 0
    MT_Z_I = 0
    if ((np.abs(gyro_x) < Config.DtumbExit) and (np.abs(gyro_y) < Config.DtumbExit) and (np.abs(gyro_z) < Config.DtumbExit)):
        adcs_mode = 3
    if ((np.abs(gyro_x) > Config.DtumbEntry) or (np.abs(gyro_y) > Config.DtumbEntry) or (np.abs(gyro_z) > Config.DtumbEntry)):
        adcs_mode = 1
    if ((np.abs(gyro_x) > Config.DtumbEntry) or (np.abs(gyro_y) > Config.DtumbEntry) or (np.abs(gyro_z) > Config.DtumbEntry)):
        adcs_mode = 1
        mt_mode = 2
        rw_mode = 10		
    if (adcs_mode == 1): # detumbling process
        if ((np.abs(gyro_x) < Config.DtumbExit) and (np.abs(gyro_y) < Config.DtumbExit) and (np.abs(gyro_z) < Config.DtumbExit)):
            adcs_mode = 3     
        if (np.abs(gyro_x) > Config.DtumbEntry):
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
                MT_Z_I = -np.sign(gyro_z)*int(random.randrange(MT_I[1,0], MT_I[1,1]+1))
                gyro_reduce_rate = np.deg2rad(int(random.randrange(180,226))/1000) # convert from deg/s to rad/s
                gyro_reduction = -np.sign(gyro_z)*gyro_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
                gyro_z = gyro_z + gyro_reduction           
        
                # it may also impact RW
                RW_reduce_rate = int(random.randrange(5,16)) # number of rpm reduce per second
                speed_reduction = RW_reduce_rate * dt / sec2mili * B_strength/Config.B_ref
                                    
                Z_speed = np.sign(Z_speed) * max(abs(Z_speed) - speed_reduction, min_rw_speed)
                Z_set = Z_speed + random.choice((-1, 1))*random.randrange(0,6) 
        
                
    gyro[0] = gyro_x
    gyro[1] = gyro_y
    gyro[2] = gyro_z
    rw_set_speed = np.array([X_set, Y_set, Z_set])
    rw_speed = np.array([X_speed, Y_speed, Z_speed])
    return gyro, rw_speed, rw_set_speed, adcs_mode, mt_mode, rw_mode, MT_X_I, MT_Y_I, MT_Z_I