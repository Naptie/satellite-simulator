import numpy as np


def cpm(x=np.zeros((3))):
    x = x.ravel()
    C = np.zeros((3,3))
    C[0,1] = -x[2]
    C[0,2] = x[1]
    C[1,0] = x[2]
    C[1,2] = -x[0]
    C[2,0] = -x[1]
    C[2,1] = x[0]

    return C

def QTPose(q,method=0):
    qpose = np.zeros((4))
    if method:
        qpose[0] = q[0]
        qpose[1:] = -q[1:]
    else:        
        qpose[:3] = -q[:3]
        qpose[-1] = q[-1]

    return qpose

def pv_to_lvlh(p,v):
    y = np.cross(v,p)
    y = y/np.linalg.norm(y)
    z = -p/np.linalg.norm(p)
    x = np.cross(y,z)
    x = x/np.linalg.norm(x)
    
    m = np.asarray(np.hstack((x, y, z)), dtype=float)
    
    return m




def quaatt(q,method=0):
    # method = 0 when q[3] is scalar
    # method = 1 when q[0] is scalar

    Phi = np.zeros((4,3))
    Psi = np.zeros((4,3))

    if method:
        qtemp = q.copy()
        q[-1] = qtemp[0]
        q[:3] = qtemp[1:]

    Phi[3,:] = -q[0:3].T
    Psi[3,:] = -q[0:3].T

    Cq = cpm(x=q[0:3])
    q4 = np.eye(3)*q[3]

    Phi[0:3,:] = q4 + Cq
    Psi[0:3,:] = q4 - Cq

    return Phi.T@Psi

def att2quat(Q,method=0):
    # method = 0 when q[3] is scalar
        # method = 1 when q[0] is scalar
    Q = np.asarray(Q, dtype=float)

    q4 = np.sqrt(1.0 + np.trace(Q)) / 2.0

    if abs(q4) > 0:

        q1 = (Q[1, 2] - Q[2, 1]) / (4.0 * q4)
        q2 = (Q[2, 0] - Q[0, 2]) / (4.0 * q4)
        q3 = (Q[0, 1] - Q[1, 0]) / (4.0 * q4)

        q = np.array([q1,q2,q3,q4])

    else:

        Q = Q.T

        vx = np.array([1.0, 0.0, 0.0])
        vy = np.array([0.0, 1.0, 0.0])

        ax1 = np.cross(vx, Q[:, 0])
        ax1 /= np.linalg.norm(ax1)

        ang = np.arccos(Q[0, 0])

        q1 = np.concatenate((
            ax1 * np.sin(ang / 2.0),
            [np.cos(ang / 2.0)]
        ))

        vyr = quaatt(q1.ravel()).T @ vy
        vyr /= np.linalg.norm(vyr)

        ang2 = np.arccos(np.dot(vyr.ravel(), Q[:, 1].ravel()))

        tvec = np.cross(vyr, Q[:, 1])
        tvec /= np.linalg.norm(tvec)

        tval = np.dot(tvec.ravel(), Q[:, 0].ravel()) / np.linalg.norm(Q[:, 0])

        q2 = np.concatenate((
            np.sign(tval)
            * np.array([1.0, 0.0, 0.0])
            * np.sin(ang2 / 2.0),
            [np.cos(ang2 / 2.0)]
        ))

        q2 /= np.linalg.norm(q2)

        q = np.hstack((psifun(q2), q2)) @ q1
		
    if method:
        qtemp = q.copy()
        q[0] = qtemp[-1]
        q[1:] = qtemp[:3]

    return q

def psifun(q, method=0):
    # method = 0 when q[3] is scalar
    # method = 1 when q[0] is scalar
    psi = np.zeros((4,3))

    if method:
        qtemp = q.copy()
        q[-1] = qtemp[0]
        q[:3] = qtemp[1:]

    Cq = cpm(x=q[0:3])
    q4 = np.eye(3)*q[3]

    psi[3,:] = -q[0:3].T
    psi[0:3,:] = q4 - Cq
    return psi


def omegafun(w,dt):
    omega = np.zeros((4,4))
    psi = np.zeros((3,1))

    if (np.linalg.norm(w) > 1e-10):
        psi = np.sin(0.5*np.linalg.norm(w)*dt)*w/np.linalg.norm(w)


    Cp = cpm(x=psi)
    omega[0:3,0:3] = np.cos(0.5*np.linalg.norm(w)*dt)*np.eye(3)-Cp
    omega[0:3,-1] = psi.ravel()
    omega[-1,0:3] = -psi.T
    omega[-1,-1] = np.cos(0.5*np.linalg.norm(w)*dt)

    return omega

def principal_angle_to_q(angle=0,v_axis=np.array([0,0,1]),method=0):
    # angle in radian
    # method = 0 when q[3] is scalar
    # method = 1 when q[0] is scalar

    c = np.cos(angle/2)
    s = np.sin(angle/2)    

    if method:
        q = np.array([c, s*v_axis[0], s*v_axis[1], s*v_axis[2]])        
    else:
        q = np.array([s*v_axis[0], s*v_axis[1], s*v_axis[2], c])

    return q

def qerr_to_123error(q=np.array([1,0,0,0]), method=0):
    # convert quaterion error into 123 rotation error
    # method = 0 when q[3] is scalar
    # method = 1 when q[0] is scalar

    C = quaatt(q=q,method=method)
    yaw = np.arctan2(C[0,1],C[0,0])
    roll = np.arctan2(C[1,2],C[2,2])
    pitch = np.arctan2(-C[0,2],np.sqrt(C[0,0]**2+C[0,1]**2))

    return roll, pitch, yaw


def Qrotate(now, tgt, method=0):
    # method = 0 when q[3] is scalar
    # method = 1 when q[0] is scalar
    q = np.zeros((4))

    src = now/np.linalg.norm(now)
    dst = tgt/np.linalg.norm(tgt)

    l_f_cross = np.cross(src,dst)
    l_f_dot = np.dot(src.ravel(),dst.ravel())

    if (l_f_dot != -1):
        l_f_s = np.sqrt( 2*(1+l_f_dot) )
        q[0:3] = l_f_cross/l_f_s 
        q[-1] = 0.5*l_f_s
        
    else:
        largest_index = np.argmax(np.abs(src))
        largest_value = np.abs(src[largest_index])

        s = dst[0] + dst[1] + dst[2]
        dot_value = -s / largest_value
        q[0:3] =  np.ones((3))
        q[-1] =0 
        q[largest_index] = 1+dot_value
        q = q/np.linalg.norm(q)

    if method:
        qtemp = q.copy()
        q[0] = qtemp[-1]
        q[1:] = qtemp[:3]

    return q

def DynamicModelwithTorque(q, w, h, Param, Actuator_T, MT_Actuator, timestep, method=1):
# timestep = timestep*RK_Time_Step
    Inertia = Param.Inertia
    if (method!=1):
        qtemp = q.copy()
        q[0] = qtemp[-1]
        q[1:] = qtemp[:3]

    x = np.vstack((q.reshape(4,1),w.reshape(3,1)))
    h = h - Actuator_T*timestep

    Actuator_Gyro = -np.cross(w,h)
    Actuator_T = Actuator_T.reshape(3,1)
    Actuator_Gyro = Actuator_Gyro.reshape(3,1)
    MT_Actuator = MT_Actuator.reshape(3,1)
    Actuator_Total = Actuator_T.ravel() + Actuator_Gyro.ravel() + MT_Actuator.ravel()
    # if (len(Actuator_Total)> 3):
    #     print('DM Act: ',Actuator_T.shape)
    #     print('DM MT: ', MT_Actuator.shape)
    #     print('DM Gyro: ', Actuator_Gyro.shape)
    #     print('DM Total: ', Actuator_Total.shape)
   

    # out = RK4(x, timestep*RK_timestep, Inertia, Actuator_Total)
    ho2 = 0.5*timestep
    x = np.vstack((q.reshape(4,1),w.reshape(3,1)))
    k1 = FRB(x,Inertia,np.linalg.inv(Inertia),Actuator_Total)
    k2 = FRB(x + ho2*k1.reshape(x.shape[0],x.shape[1]),Inertia,np.linalg.inv(Inertia),Actuator_Total)
    k3 = FRB(x + ho2*k2.reshape(x.shape[0],x.shape[1]),Inertia,np.linalg.inv(Inertia),Actuator_Total)
    k4 = FRB(x + timestep*k3.reshape(x.shape[0],x.shape[1]),Inertia,np.linalg.inv(Inertia),Actuator_Total)
    out   = x + timestep*(k1.reshape(x.shape[0],x.shape[1]) + 2*(k2.reshape(x.shape[0],x.shape[1])+k3.reshape(x.shape[0],x.shape[1])) + k4.reshape(x.shape[0],x.shape[1]))/6
    q = out[:4].ravel()
    q = q/np.linalg.norm(q)
    w = out[4:].ravel()
    rwradps = h/Param.RWInertia
    rwRPM = rwradps*60/(2 * np.pi) # convert from rad/s to rpm

    return q, w, h, rwRPM, rwradps, Actuator_Total, Actuator_Gyro


def FRB(x,inr,invInr,tExt):
    # inr = Inertia, J
    # invInr = inverse of Inertia, inv(J)
    # tExt = external torque
    # print('FRB J: ',inr.shape)
    q = x[:4].ravel()
    w = x[4:].ravel()    
    xDot = np.zeros((7))
    UpMat = QIToBDot(q, w)    
    LowMat = RBModel(inr,w,tExt,invInr)
    xDot[:4] = UpMat
    xDot[4:] = LowMat
    return xDot

def QIToBDot(q, w):
    qD = np.zeros((4,4))
    qD[0,1:] = -w.reshape(1,3)
    qD[1:,0] = w.ravel()
    qD[1:,1:] = -cpm(w)
    
    return 0.5*qD@q.ravel()

def RBModel(inr,w,tExt,invInr):
    # inr = Inertia, J
    # invInr = inverse of Inertia, inv(J)
    # tExt = external torque
    inr = np.asarray(inr, dtype=float)
    invInr = np.asarray(invInr, dtype=float)
    w = np.asarray(w, dtype=float).reshape(-1)
    tExt = np.asarray(tExt, dtype=float).reshape(-1)
    h = inr@w.ravel() 
    
    tT = tExt.ravel() - np.cross(w,h).ravel()    

    return invInr@tT.ravel()

def QNadir(p, v, method=0):
    C = pv_to_lvlh(p,v)
    return att2quat(C,method=method)
    
    