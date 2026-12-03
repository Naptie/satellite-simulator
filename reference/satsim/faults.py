"""Faithful port of FaultGenerator.ipynb: 23 fault injectors + randomized
injection sequence driver.

Provenance: mirrors notebook cells; deviations are tagged [ENV-FIX] / [BUG-FIX]
(see BUGS.md). With all `fixes` disabled the behaviour matches the notebook
exactly, including its bugs.

The notebook operated on a module-global `satstate` DataFrame; here the
DataFrame is passed explicitly (same .loc write semantics, same RNG call order).
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- cell 0 ----
def soc_voltage_interpolation(soc_now=0, soc_array=100, voltage_array=0):
    batt_v = 0
    flag = 1
    for i in range(1, len(soc_array)):
        if ((soc_now >= soc_array[i]) and flag):
            batt_v = (voltage_array[i - 1] - voltage_array[i]) * (soc_now - soc_array[i]) / (soc_array[i - 1] - soc_array[i]) + voltage_array[i]
            flag = 0
    return batt_v


# ---------------------------------------------------------------- cell 1 ----
def reduce_charge_simulator(dt, iseclipse, Pout, Pgen, Batt_v_now, Batt_I_now, Batt_num,
                            max_cap, charge_status, balance_threshold, balance_status,
                            soc_array, voltage_array, Isc_array, Voc_array, Vmp_array,
                            Imp_array, PV_parallel, PV_series):
    import random
    import math

    chargedis_thres = 100
    tempup_gradient = 0.0025 / 60
    tempdown_gradient = -0.35 / 60

    Batt_I = np.zeros((Batt_num))
    balance_I = np.zeros((Batt_num))
    Batt_V = np.zeros((Batt_num))
    Batt_soc = np.zeros((Batt_num))
    Batt_dtemp = np.zeros((Batt_num))
    total_number = np.sum(PV_parallel * PV_series)
    Isc = np.mean(Isc_array)
    Voc = np.mean(Voc_array)
    Imp = np.mean(Imp_array)
    Vmp = np.mean(Vmp_array)
    Vload = 0
    Iload = 0
    Pused = Pout - Pgen
    isresult = 0
    if (Pgen > 0):
        Vload = Pgen / (total_number * Isc)
        if ((Vload <= Vmp) and (Vload > 0)):
            Iload = Isc
            isresult = 1
        else:
            for Vstep in range(int(Vmp * 1000), int(Voc * 1000), 1):
                Vload = Vstep / 1000
                Iload = Pgen / (total_number * Vload)
                if (Iload < Imp):
                    isresult = 1
                    break

    PV_V = 0
    PV_I = 0
    if (isresult):
        PV_V = Vload
        PV_I = Iload

    isbalance = 0
    minIdx = 0
    if (np.sum(balance_status) > 0):
        isbalance = 1
        if ((np.max(Batt_v_now) - np.min(Batt_v_now)) < balance_threshold[1]):
            balance_status = np.zeros((Batt_num))
            isbalance = 0
    elif ((np.max(Batt_v_now) - np.min(Batt_v_now)) >= balance_threshold[0]):
        minIdx = np.argmin(Batt_v_now)
        balance_status[minIdx] = 1
        isbalance = 1

    if (isbalance):
        for i in range(0, Batt_num):
            if (i != Batt_num):   # notebook semantics kept here (BUG-05 fix only
                minIdx = np.argmin(Batt_v_now)  # applies to the generator path)
                dV = Batt_v_now[i] - Batt_v_now[minIdx]
                if (dV >= balance_threshold[1]):
                    balance_I[i] = np.min(np.array([balance_threshold[3], dV / balance_threshold[0] * (balance_threshold[3] - balance_threshold[2]) + balance_threshold[2]]))
                else:
                    balance_I[i] = 0

    Pbatt = Pused / Batt_num
    for i in range(0, Batt_num):
        b = random.randint(0, 25)
        k = random.randint(0, 1000) / 1000
        sigma = 0.25
        f = 1 / (sigma ** 2) * math.exp(-k * k / (2 * sigma ** 2))
        if (f <= 0.5):
            extra_I = b
        else:
            extra_I = 0
        Batt_I[i] = Batt_I_now[i] - extra_I * dt / 3600 - Pbatt / Batt_v_now[i] * dt / 3600 - balance_I[i] * dt / 3600

        Batt_dI = np.abs(extra_I + Pbatt / Batt_v_now[i] + balance_I[i])
        if (Batt_dI >= chargedis_thres):
            Batt_dtemp[i] = (np.abs(Batt_dI) - chargedis_thres) * tempup_gradient * dt / 3600
        else:
            Batt_dtemp[i] = tempdown_gradient

        if (Batt_I[i] >= max_cap):
            Batt_I[i] = max_cap
            charge_status[i] = 1
        elif (Batt_I[i] <= 0):
            Batt_I[i] = 0
        else:
            charge_status[i] = 0
        Batt_soc[i] = Batt_I[i] / max_cap * 100

        Batt_V[i] = soc_voltage_interpolation(Batt_soc[i], soc_array, voltage_array)

    PBatt_I = Pused / np.sum(Batt_V)
    PBatt_V = np.sum(Batt_V)
    return Batt_I, Batt_V, PBatt_I, PBatt_V, Batt_soc, Batt_dtemp, charge_status, balance_status, PV_V, PV_I


# ---------------------------------------------------------------- cell 2 ----
def GPSlockfail(satstate, idx_array):
    for idx in idx_array:
        satstate.loc[idx, 'GPS_LockFail'] = True
        satstate.loc[idx, 'PARAMETER'] = satstate['PARAMETER'][int(idx_array[0])]
        satstate.loc[idx, 'YYYY-mm-ddTHH:MM:SS (Satellite)'] = satstate['YYYY-mm-ddTHH:MM:SS (Satellite)'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_GPSweek'] = satstate['GPS_GPSweek'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_GPSmsec'] = satstate['GPS_GPSmsec'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[1]'] = satstate['GPS_rEF_Matrix[1]'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[2]'] = satstate['GPS_rEF_Matrix[2]'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[3]'] = satstate['GPS_rEF_Matrix[3]'][int(idx_array[0])]


# ---------------------------------------------------------------- cell 3 ----
def GPSANTfail(satstate, idx_array):
    import random
    off_state = random.randint(0, 50)
    for idx in idx_array:
        satstate.loc[idx, 'GPS_ANTFail'] = True
        satstate.loc[idx, 'OBC_VPS_5V_GNSS_ANT'] = int(off_state)
        satstate.loc[idx, 'GPS_GPSweek'] = satstate['GPS_GPSweek'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_GPSmsec'] = satstate['GPS_GPSmsec'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[1]'] = satstate['GPS_rEF_Matrix[1]'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[2]'] = satstate['GPS_rEF_Matrix[2]'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[3]'] = satstate['GPS_rEF_Matrix[3]'][int(idx_array[0])]


# ---------------------------------------------------------------- cell 5 ----
def GPSRcvRfail(satstate, idx_array):
    import random
    off_state_5V = random.randint(0, 50)
    off_state_3v3_V = random.randint(0, 50)
    off_state_3v3_I = random.randint(0, 15)
    for idx in idx_array:
        satstate.loc[idx, 'GPS_Receiverfail'] = True
        satstate.loc[idx, 'OBC_VPS_5V_GNSS_ANT'] = int(off_state_5V)
        satstate.loc[idx, 'OBC_VPS_3V3_GNSS'] = int(off_state_3v3_V)
        satstate.loc[idx, 'OBC_IPS_3V3_GNSS'] = int(off_state_3v3_I)
        satstate.loc[idx, 'GPS_GPSweek'] = satstate['GPS_GPSweek'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_GPSmsec'] = satstate['GPS_GPSmsec'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[1]'] = satstate['GPS_rEF_Matrix[1]'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[2]'] = satstate['GPS_rEF_Matrix[2]'][int(idx_array[0])]
        satstate.loc[idx, 'GPS_rEF_Matrix[3]'] = satstate['GPS_rEF_Matrix[3]'][int(idx_array[0])]


# ---------------------------------------------------------------- cell 6 ----
def UHFfail(satstate, idx_array):
    import random
    off_state_12V_V = random.randint(0, 80)
    off_state_12V_I = random.randint(0, 15)
    for idx in idx_array:
        satstate.loc[idx, 'CIM_UHFfail'] = True
        satstate.loc[idx, 'CIM_ADC_I-PS-3V3-AX100'] = satstate['CIM_ADC_I-PS-3V3-AX100'][int(idx_array[0])]
        satstate.loc[idx, 'CIM_ADC_V-PS-3V3-AX100'] = satstate['CIM_ADC_V-PS-3V3-AX100'][int(idx_array[0])]
        satstate.loc[idx, 'EPS_PCDM_I-PS-12V-UHF'] = int(off_state_12V_I)
        satstate.loc[idx, 'EPS_PCDM_V-PS-12V-UHF'] = int(off_state_12V_V)


# ---------------------------------------------------------------- cell 7 ----
def Sbandfail(satstate, idx_array):
    import random
    off_state_12V_V = random.randint(0, 80)
    off_state_12V_I = random.randint(0, 15)
    for idx in idx_array:
        satstate.loc[idx, 'CIM_SBANDfail'] = True
        satstate.loc[idx, 'CIM_ADC_I-PS-12V-SXCVR'] = satstate['CIM_ADC_I-PS-12V-SXCVR'][int(idx_array[0])]
        satstate.loc[idx, 'CIM_ADC_V-PS-12V-SXCVR'] = satstate['CIM_ADC_V-PS-12V-SXCVR'][int(idx_array[0])]
        satstate.loc[idx, 'EPS_PCDM_I-PS-12V-S-BAND'] = int(off_state_12V_I)
        satstate.loc[idx, 'EPS_PCDM_V-PS-12V-S-BAND'] = int(off_state_12V_V)


# ---------------------------------------------------------------- cell 8 ----
def SbandHeat(satstate, idx_array, iselect):
    import random
    temp_threshold = 55
    temp_minthreshold = 50
    dtemp = 1.5
    isreset = 0
    off_state_12V_V = random.randint(0, 80)
    off_state_12V_I = random.randint(0, 15)
    if (iselect):
        sband = 'CIM_SBAND_PABTemp'
    else:
        sband = 'CIM_SBAND_BBTemp'

    temp_now = satstate.loc[idx_array[0], sband]
    offcount = 0
    for idx in idx_array:
        if (isreset):
            if (temp_now > satstate.loc[idx, sband]):
                temp_now = temp_now - dtemp
            else:
                temp_now = satstate.loc[idx, sband]
        else:
            temp_now = temp_now + dtemp * 1.25

        if (offcount < 3):
            if (offcount > 0):
                offcount = offcount + 1
            if (temp_now > temp_threshold):
                satstate.loc[idx, 'CIM_ADC_I-PS-12V-SXCVR'] = int(off_state_12V_I)
                satstate.loc[idx, 'CIM_ADC_V-PS-12V-SXCVR'] = int(off_state_12V_V)
                satstate.loc[idx, 'EPS_PCDM_I-PS-12V-S-BAND'] = int(off_state_12V_I)
                satstate.loc[idx, 'EPS_PCDM_V-PS-12V-S-BAND'] = int(off_state_12V_V)
                if (offcount == 0):
                    offcount = offcount + 1

        if ((temp_now >= temp_minthreshold) or ((offcount > 0) and (offcount < 3))):
            satstate.loc[idx, 'CIM_SBANDOverHeat'] = True

        satstate.loc[idx, sband] = int(temp_now)


# ---------------------------------------------------------------- cell 9 ----
def CIMReset(satstate, idx_array, dt):
    import random
    total_len = len(satstate['CIM_RESET-COUNT'])
    reset_count = int(satstate['CIM_RESET-COUNT'][int(idx_array[0])] + 1)
    uptime = random.randint(0, 5)
    for idx in range(idx_array[0], total_len):
        if (idx <= idx_array[-1]):
            satstate.loc[idx, 'CIM_Reset'] = True
        satstate.loc[idx, 'CIM_RESET-COUNT'] = reset_count
        satstate.loc[idx, 'CIM_session_uptime'] = uptime
        uptime = uptime + dt


# --------------------------------------------------------------- cell 10 ----
def BMMReset(satstate, idx_array, dt):
    import random
    total_len = len(satstate['EPS_BMM_MCU-RESET-COUNT'])
    reset_count = int(satstate['EPS_BMM_MCU-RESET-COUNT'][int(idx_array[0])] + 1)
    uptime = random.randint(0, 5)
    for idx in range(idx_array[0], total_len):
        if (idx <= idx_array[-1]):
            satstate.loc[idx, 'BMM_Reset'] = True
        satstate.loc[idx, 'EPS_BMM_MCU-RESET-COUNT'] = reset_count
        satstate.loc[idx, 'EPS_BMM_SESSION-UPTIME'] = uptime
        uptime = uptime + dt


# --------------------------------------------------------------- cell 11 ----
def IMUAOverCurrent(satstate, idx_array, maxcount=5, dtemp=2):
    import random
    Temp_threshold = 80
    IMU_Temp = satstate['IMUA Temperature'][idx_array[0]]
    idxreset = 0
    isreset = 0
    count = 0
    for idx in idx_array:
        if (isreset == 0):
            IMU_Temp = IMU_Temp + dtemp
            satstate.loc[idx, 'IMUA_OverCurrent'] = True
            satstate.loc[idx, 'IMUA Temperature'] = int(IMU_Temp)
            if (IMU_Temp >= Temp_threshold):
                satstate.loc[idx, 'IMUA_OverHeat'] = True
                if (count == 0):
                    idxreset = idx
                count = count + 1
            satstate.loc[idx, 'ADC_IMUA Current'] = int(random.randrange(250, 350))

        if ((count >= 3) and (count <= maxcount)):
            isreset = 1
            satstate.loc[idx, 'ADC_IMUA Voltage'] = random.randint(2, 10)
            satstate.loc[idx, 'ADC_IMUA Current'] = random.randint(2, 10)
            satstate.loc[idx, 'IMUA Gyroscope X'] = satstate['IMUA Gyroscope X'][idxreset]
            satstate.loc[idx, 'IMUA Gyroscope Y'] = satstate['IMUA Gyroscope Y'][idxreset]
            satstate.loc[idx, 'IMUA Gyroscope Z'] = satstate['IMUA Gyroscope Z'][idxreset]
            satstate.loc[idx, 'IMUA Magnetometer X'] = satstate['IMUA Magnetometer X'][idxreset]
            satstate.loc[idx, 'IMUA Magnetometer Y'] = satstate['IMUA Magnetometer Y'][idxreset]
            satstate.loc[idx, 'IMUA Magnetometer Z'] = satstate['IMUA Magnetometer Z'][idxreset]

        if (isreset):
            if (IMU_Temp > satstate['IMUA Temperature'][idx]):
                IMU_Temp = IMU_Temp - dtemp
                satstate.loc[idx, 'IMUA Temperature'] = IMU_Temp


# --------------------------------------------------------------- cell 12 ----
def IMUBOverHeat(satstate, idx_array, dtemp=2):
    import random
    Temp_threshold = 80
    IMU_Temp = satstate['IMUB Temperature'][idx_array[0]]
    idxreset = 0
    isreset = 0
    count = 0
    for idx in idx_array:
        if (isreset == 0):
            IMU_Temp = IMU_Temp + dtemp
            satstate.loc[idx, 'IMUB Temperature'] = int(IMU_Temp)
            if (IMU_Temp >= Temp_threshold):
                satstate.loc[idx, 'IMUB_OverHeat'] = True
                if (count == 0):
                    idxreset = idx
                count = count + 1

        if ((count >= 10) and (count <= 15)):
            isreset = 1
            satstate.loc[idx, 'ADC_IMUB Voltage'] = random.randint(2, 10)
            satstate.loc[idx, 'IMUB Gyroscope X'] = satstate['IMUA Gyroscope X'][idxreset]
            satstate.loc[idx, 'IMUB Gyroscope Y'] = satstate['IMUA Gyroscope Y'][idxreset]
            satstate.loc[idx, 'IMUB Gyroscope Z'] = satstate['IMUA Gyroscope Z'][idxreset]
        if (isreset):
            if (IMU_Temp > satstate['IMUB Temperature'][idx]):
                IMU_Temp = IMU_Temp - dtemp
                satstate.loc[idx, 'IMUB Temperature'] = int(IMU_Temp)


# --------------------------------------------------------------- cell 13 ----
def IMUAOverHeat(satstate, idx_array, dtemp=2):
    import random
    Temp_threshold = 80
    IMU_Temp = satstate['IMUA Temperature'][idx_array[0]]
    idxreset = 0
    isreset = 0
    count = 0
    for idx in idx_array:
        if (isreset == 0):
            IMU_Temp = IMU_Temp + dtemp
            satstate.loc[idx, 'IMUA Temperature'] = int(IMU_Temp)
            if (IMU_Temp >= Temp_threshold):
                satstate.loc[idx, 'IMUA_OverHeat'] = True
                if (count == 0):
                    idxreset = idx
                count = count + 1

        if ((count >= 10) and (count <= 15)):
            isreset = 1
            satstate.loc[idx, 'ADC_IMUA Voltage'] = random.randint(2, 10)
            satstate.loc[idx, 'ADC_IMUA Current'] = random.randint(2, 10)
            satstate.loc[idx, 'IMUA Gyroscope X'] = satstate['IMUA Gyroscope X'][idxreset]
            satstate.loc[idx, 'IMUA Gyroscope Y'] = satstate['IMUA Gyroscope Y'][idxreset]
            satstate.loc[idx, 'IMUA Gyroscope Z'] = satstate['IMUA Gyroscope Z'][idxreset]
            satstate.loc[idx, 'IMUA Magnetometer X'] = satstate['IMUA Magnetometer X'][idxreset]
            satstate.loc[idx, 'IMUA Magnetometer Y'] = satstate['IMUA Magnetometer Y'][idxreset]
            satstate.loc[idx, 'IMUA Magnetometer Z'] = satstate['IMUA Magnetometer Z'][idxreset]

        if (isreset):
            if (IMU_Temp > satstate['IMUA Temperature'][idx]):
                IMU_Temp = IMU_Temp - dtemp
                satstate.loc[idx, 'IMUA Temperature'] = int(IMU_Temp)


# --------------------------------------------------------------- cell 14 ----
def GyroACalibration(satstate, idx_array):
    import random
    import math
    point_error = random.randrange(300, 500) / 100 * math.pi / 180
    rotXmat = np.array([[1, 0, 0], [0, math.cos(point_error), math.sin(point_error)], [0, -math.sin(point_error), math.cos(point_error)]])
    rotYmat = np.array([[math.cos(point_error), 0, -math.sin(point_error)], [0, 1, 0], [math.sin(point_error), 0, math.cos(point_error)]])

    sunVec = np.zeros((3))
    for idx in idx_array:
        if (abs(satstate['ADCS MODE'][idx]) == 3):
            sunVec[0] = satstate['FSSNZ Sun Vector X'][idx]
            sunVec[1] = satstate['FSSNZ Sun Vector Y'][idx]
            sunVec[2] = satstate['FSSNZ Sun Vector Z'][idx]
            sunDirection = rotYmat @ rotXmat @ sunVec
            satstate.loc[idx, 'FSSNZ Sun Vector X'] = sunDirection[0]
            satstate.loc[idx, 'FSSNZ Sun Vector Y'] = sunDirection[1]
            satstate.loc[idx, 'FSSNZ Sun Vector Z'] = sunDirection[2]
            satstate.loc[idx, 'IMUA_GyroScope_CalibrationError'] = True


# --------------------------------------------------------------- cell 15 ----
def MagCalibration(satstate, idx_array, iselect=0, fixes=None):
    import random
    fixes = fixes or {}
    offsetx = random.randint(1000, 3000)
    offsety = random.randint(1000, 3000)
    offsetz = random.randint(1000, 3000)
    multiply = random.randint(15, 30) / 10

    for idx in idx_array:
        if (iselect == 0):
            mx = multiply * satstate['IMUA Magnetometer X'][idx] + offsetx
            my = multiply * satstate['IMUA Magnetometer Y'][idx] + offsety
            mz = multiply * satstate['IMUA Magnetometer Z'][idx] + offsetz
            satstate.loc[idx, 'IMUA Magnetometer X'] = mx
            satstate.loc[idx, 'IMUA Magnetometer Y'] = my
            satstate.loc[idx, 'IMUA Magnetometer Z'] = mz
        else:
            # [BUG-FIX BUG-03] notebook used `offsetx` for all three axes here
            if fixes.get('magcal_offsets', False):
                oy, oz = offsety, offsetz
            else:
                oy = oz = offsetx
            satstate.loc[idx, 'MGMA Magnetometer X'] = multiply * satstate['MGMA Magnetometer X'][idx] + offsetx
            satstate.loc[idx, 'MGMA Magnetometer Y'] = multiply * satstate['MGMA Magnetometer Y'][idx] + oy
            satstate.loc[idx, 'MGMA Magnetometer Z'] = multiply * satstate['MGMA Magnetometer Z'][idx] + oz

        satstate.loc[idx, 'Magnetometer_CalibrationError'] = True


# --------------------------------------------------------------- cell 17 ----
def RWTrip(satstate, idx_array, countlimit=7, fixes=None):
    import random
    fixes = fixes or {}
    isTripped = 0
    current_limit = 400
    low_current_limit = 360
    dcurrent = 25
    offcounter = 0
    rw_axis = random.randint(0, 2)

    # [BUG-FIX BUG-01a] notebook held/compared RWX Current Speed for axes 1 and 2
    speed_col = ['RWX Current Speed', 'RWY Current Speed', 'RWZ Current Speed'][rw_axis]
    cur_col = ['ADC_RW X Current', 'ADC_RW Y Current', 'ADC_RW Z Current'][rw_axis]
    vol_col = ['ADC_RW X Voltage', 'ADC_RW Y Voltage', 'ADC_RW Z Voltage'][rw_axis]
    if not fixes.get('rw_axis_mismatch', False):
        speed_col = 'RWX Current Speed'   # notebook behaviour: always RWX

    current_now = satstate[cur_col][idx_array[0]]

    for idx in idx_array:
        if ((current_now >= low_current_limit) or (isTripped)):
            satstate.loc[idx, 'Reaction_Wheel_Tripped'] = True

        satstate.loc[idx, cur_col] = current_now
        satstate.loc[idx, speed_col] = satstate[speed_col][idx_array[0]]
        if (isTripped):
            satstate.loc[idx, vol_col] = random.randint(0, 20)

        if (isTripped):
            offcounter = offcounter + 1
        if (current_now > current_limit):
            current_now = 0
            isTripped = 1
        if (isTripped == 0):
            current_now = current_now + dcurrent
        if (offcounter > countlimit):
            break


# --------------------------------------------------------------- cell 18 ----
def RWSaturation(satstate, idx_array, fixes=None):
    import random
    fixes = fixes or {}
    speedlimit = 9000
    speedincrement = 500  # original is 250
    issaturate = 0
    rw_axis = random.randint(0, 2)
    # [BUG-FIX BUG-01a] axis 2 read 'RWY Current Speed' with RWZ sign
    if fixes.get('rw_axis_mismatch', False) or rw_axis != 2:
        speed_col = ['RWX Current Speed', 'RWY Current Speed', 'RWZ Current Speed'][rw_axis]
        sign_col = speed_col
    else:
        speed_col = 'RWY Current Speed'   # notebook behaviour for axis 2
        sign_col = 'RWZ Current Speed'

    current_speed = satstate[speed_col][idx_array[0]]
    sign = np.sign(satstate[sign_col][idx_array[0]])

    for idx in idx_array:
        if (current_speed >= (speedlimit * .95)):
            issaturate = 1

        if (current_speed >= speedlimit * .6):
            mt_mode = 1
            if (satstate['FSSNZ Sun Vector Z'][idx] < 0):
                satstate.loc[idx, 'MT MODE'] = int(mt_mode)

        if (issaturate):
            satstate.loc[idx, 'Reaction_Wheel_Saturation'] = True

        satstate.loc[idx, speed_col] = current_speed

        current_speed = np.min(np.array([current_speed + sign * speedincrement, speedlimit]))


# --------------------------------------------------------------- cell 19 ----
def RWNotResponsive(satstate, idx_array, fixes=None):
    import random
    fixes = fixes or {}
    speedlimit = 9000
    issaturate = 0
    rw_axis = random.randint(0, 2)
    set_col = ['RWX Set Speed', 'RWY Set Speed', 'RWZ Set Speed'][rw_axis]
    cur_col = ['RWX Current Speed', 'RWY Current Speed', 'RWZ Current Speed'][rw_axis]
    if not fixes.get('rw_axis_mismatch', False) and rw_axis == 2:
        cur_col = 'RWY Current Speed'   # notebook behaviour for axis 2
        sign_col = 'RWZ Current Speed'
    else:
        sign_col = cur_col

    current_speed = satstate[cur_col][idx_array[0]]
    sign = np.sign(satstate[sign_col][idx_array[0]])

    for idx in idx_array:
        satstate.loc[idx, 'Reaction_Wheel_NoResponse'] = True
        setspeed = random.randint(500, 8000)
        satstate.loc[idx, set_col] = current_speed - sign * setspeed

        current_speed = satstate[cur_col][idx]
        sign = np.sign(satstate[sign_col][idx])


# --------------------------------------------------------------- cell 20 ----
def TorquerFail(satstate, idx_array, rw_change, fixes=None):
    import random
    fixes = fixes or {}
    speedlimit = 9000

    mt_axis = random.randint(0, 2)
    cur_col = ['RWX Current Speed', 'RWY Current Speed', 'RWZ Current Speed'][mt_axis]
    current_speed = satstate[cur_col][idx_array[0]]
    sign = np.sign(satstate[cur_col][idx_array[0]])

    for idx in idx_array:
        satstate.loc[idx, 'MagneticTorquerFail'] = True
        if (mt_axis == 0):
            satstate.loc[idx, 'ADC_MT X Voltage'] = random.randrange(0, 45)
            satstate.loc[idx, 'ADC_MT X Current'] = random.randrange(0, 10)
            set_col = 'RWX Set Speed'   # notebook wrote RWX here too (correct for axis 0)
        elif (mt_axis == 1):
            satstate.loc[idx, 'ADC_MT Y Voltage'] = random.randrange(0, 45)
            satstate.loc[idx, 'ADC_MT Y Current'] = random.randrange(0, 10)
            set_col = 'RWX Set Speed' if not fixes.get('torquerfail_rwx', False) else 'RWY Set Speed'
        elif (mt_axis == 2):
            satstate.loc[idx, 'ADC_MT Z Voltage'] = random.randrange(0, 45)
            satstate.loc[idx, 'ADC_MT Z Current'] = random.randrange(0, 10)
            set_col = 'RWX Set Speed' if not fixes.get('torquerfail_rwx', False) else 'RWZ Set Speed'
        satstate.loc[idx, set_col] = current_speed

        if (current_speed >= speedlimit * .6):
            mt_mode = 1
            if (satstate['FSSNZ Sun Vector Z'][idx] < 0):
                satstate.loc[idx, 'MT MODE'] = int(mt_mode)

        if (current_speed >= (speedlimit * .95)):
            satstate.loc[idx, 'Reaction_Wheel_Saturation'] = True

        if fixes.get('torquerfail_fabs', False):
            # [BUG-FIX BUG-01c] drop np.fabs so a negative-sign wheel keeps its sign
            # (consistent with RWSaturation)
            current_speed = np.min(np.array([current_speed + sign * rw_change, speedlimit]))
        else:
            current_speed = np.min(np.array([np.fabs(current_speed + sign * rw_change), speedlimit]))


# --------------------------------------------------------------- cell 21 ----
def ADSDetumbling(satstate, idx_array):
    detumble_thres = 3  # 3 degree per seconds
    import random
    rate_increment = random.randint(30, 45) / 100

    angular_rate_A = np.zeros((3))
    angular_rate_B = np.zeros((3))

    angular_rate_A[0] = satstate['IMUA Gyroscope X'][idx_array[0]]
    angular_rate_A[1] = satstate['IMUA Gyroscope Y'][idx_array[0]]
    angular_rate_A[2] = satstate['IMUA Gyroscope Z'][idx_array[0]]
    angular_rate_B[0] = satstate['IMUB Gyroscope X'][idx_array[0]]
    angular_rate_B[1] = satstate['IMUB Gyroscope Y'][idx_array[0]]
    angular_rate_B[2] = satstate['IMUB Gyroscope Z'][idx_array[0]]

    for idx in idx_array:
        satstate.loc[idx, 'IMUA Gyroscope X'] = angular_rate_A[0]
        satstate.loc[idx, 'IMUA Gyroscope Y'] = angular_rate_A[1]
        satstate.loc[idx, 'IMUA Gyroscope Z'] = angular_rate_A[2]
        satstate.loc[idx, 'IMUB Gyroscope X'] = angular_rate_B[0]
        satstate.loc[idx, 'IMUB Gyroscope Y'] = angular_rate_B[1]
        satstate.loc[idx, 'IMUB Gyroscope Z'] = angular_rate_B[2]

        if ((np.linalg.norm(angular_rate_A) >= detumble_thres) or (np.linalg.norm(angular_rate_B) >= detumble_thres)):
            satstate.loc[idx, 'ADCS_Detumble'] = True
        angular_rate_A = angular_rate_A / np.linalg.norm(angular_rate_A) * rate_increment + angular_rate_A
        angular_rate_B = angular_rate_B / np.linalg.norm(angular_rate_B) * rate_increment + angular_rate_B


# --------------------------------------------------------------- cell 22 ----
def NoSolarPower(satstate, idx_array, loweff):
    import random
    PV_parallel = np.array([4, 4, 4, 4, 3])
    PV_series = np.array([4, 4, 4, 4, 4])
    SP_multiplier = 1.7
    SP_T = np.zeros((len(PV_parallel)))
    Voc = 0.5 * (2700 + 2616)
    Isc = 0.5 * (457 + 455.5)
    Vmp = 0.5 * (2411 + 2345)
    Imp = 0.5 * (442.8 + 442.1)
    voc_dt = -6.35
    isc_dt = 0.305
    vmp_dt = -6.75
    imp_dt = 0.195
    Tref_sp = 298.15
    c2k = 273.15
    mppt_eff = 0.98
    dt = 60
    cell_balance_threshold = np.array([50, 20, 50, 100])
    Batt_num = 4
    batt_soc_array = np.array([100, 85, 20, 0])
    batt_v_array = np.array([4150, 3900, 3450, 2500])
    batt_cap = 6800
    Batt_V_now = np.zeros((Batt_num))
    Batt_I_now = np.zeros((Batt_num))
    cell_charge_status = np.zeros((Batt_num))
    cell_balance_status = np.zeros((Batt_num))
    Heater_On_Thres = 0
    Heater_Off_Thres = 12
    Heat_Rate = 0.4 / 60
    Cool_Rate = 0.2 / 60
    isHeat = 0

    Batt_V_now[0] = satstate['EPS_BMM_Cell_1_V'][idx_array[0]]
    Batt_V_now[1] = satstate['EPS_BMM_Cell_2_V'][idx_array[0]]
    Batt_V_now[2] = satstate['EPS_BMM_Cell_3_V'][idx_array[0]]
    Batt_V_now[3] = satstate['EPS_BMM_Cell_4_V'][idx_array[0]]
    Batt_I_now[0] = satstate['EPS_BMM_Cell_1_I(DoNotUse)'][idx_array[0]]
    Batt_I_now[1] = satstate['EPS_BMM_Cell_2_I(DoNotUse)'][idx_array[0]]
    Batt_I_now[2] = satstate['EPS_BMM_Cell_3_I(DoNotUse)'][idx_array[0]]
    Batt_I_now[3] = satstate['EPS_BMM_Cell_4_I(DoNotUse)'][idx_array[0]]
    Cell_Temp = (satstate['EPS_BMM_Avg_Cell_Temp'][idx_array[0]])

    for idx in idx_array:
        SP_T[0] = 0.5 * (satstate['EPS_AOM_SP_T1'][idx] + satstate['EPS_AOM_SP_T2'][idx])
        SP_T[1] = 0.5 * (satstate['EPS_AOM_SP_T3'][idx] + satstate['EPS_AOM_SP_T4'][idx])
        SP_T[2] = 0.5 * (satstate['EPS_AOM_SP_T5'][idx] + satstate['EPS_AOM_SP_T6'][idx])
        SP_T[3] = 0.5 * (satstate['EPS_AOM_SP_T7'][idx] + satstate['EPS_AOM_SP_T8'][idx])
        SP_T[4] = 0.5 * (satstate['EPS_AOM_SP_T9'][idx] + satstate['EPS_AOM_SP_T10'][idx])
        SP_dTemp = SP_T + (c2k - Tref_sp) * np.ones((len(SP_T)))

        Vmp_v = SP_dTemp * vmp_dt + Vmp * np.ones((len(SP_T)))
        Imp_v = SP_dTemp * imp_dt + Imp * np.ones((len(SP_T)))
        Voc_v = SP_dTemp * voc_dt + Voc * np.ones((len(SP_T)))
        Isc_v = SP_dTemp * isc_dt + Isc * np.ones((len(SP_T)))
        Vmp_v = PV_series * Vmp_v
        Voc_v = PV_series * Voc_v
        Imp_v = PV_parallel * Imp_v
        Isc_v = PV_parallel * Isc_v
        Pmp = ((Vmp_v) * (Imp_v))

        point_accuracy = np.fabs(satstate['FSSNZ Sun Vector Z'][idx])
        if (point_accuracy <= 0.5):
            point_accuracy = 0
        Power_Gen = loweff * point_accuracy * mppt_eff * (np.sum(Pmp))

        Total_Power = satstate['EPS_PCDM_V-UNREG-IN'][idx] * satstate['EPS_PCDM_I-UNREG-IN'][idx]
        iseclipse = satstate['iseclipse(DoNotUse)'][idx]

        Batt_I_now, Batt_V_now, PBatt_I, PBatt_V, Batt_soc, Batt_dtemp, cell_charge_status, cell_balance_status, PV_V, PV_I = reduce_charge_simulator(
            dt, iseclipse, Total_Power, Power_Gen, Batt_V_now, Batt_I_now, Batt_num, batt_cap, cell_charge_status,
            cell_balance_threshold, cell_balance_status, batt_soc_array, batt_v_array, Isc_v, Voc_v, Vmp_v, Imp_v,
            PV_parallel, PV_series)
        satstate.loc[idx, 'EPS_BMM_I_PS_BATT'] = (int(PBatt_I))
        satstate.loc[idx, 'EPS_BMM_Pack_V'] = (int(PBatt_V))
        if (iseclipse):
            SP_I = np.zeros((len(SP_T)))
            SP_V = np.zeros((len(SP_T)))
        else:
            SP_I = PV_I * np.ones((len(SP_T)))
            SP_V = PV_V * np.ones((len(SP_T)))

        satstate.loc[idx, 'PV_LowEfficiency'] = True

        satstate.loc[idx, 'EPS_AOM_V-PV-CH1'] = (int(SP_V[0] * SP_multiplier))
        satstate.loc[idx, 'EPS_AOM_V-PV-CH2'] = (int(SP_V[1] * SP_multiplier))
        satstate.loc[idx, 'EPS_AOM_V-PV-CH3'] = (int(SP_V[2] * SP_multiplier))
        satstate.loc[idx, 'EPS_AOM_V-PV-CH4'] = (int(SP_V[3] * SP_multiplier))
        satstate.loc[idx, 'EPS_AOM_V-PV-CH5'] = (int(SP_V[4] * SP_multiplier))
        satstate.loc[idx, 'EPS_AOM_I-PV-CH1'] = (int(SP_I[0]))
        satstate.loc[idx, 'EPS_AOM_I-PV-CH2'] = (int(SP_I[1]))
        satstate.loc[idx, 'EPS_AOM_I-PV-CH3'] = (int(SP_I[2]))
        satstate.loc[idx, 'EPS_AOM_I-PV-CH4'] = (int(SP_I[3]))
        satstate.loc[idx, 'EPS_AOM_I-PV-CH5'] = (int(SP_I[4]))
        AOM_V_PS_Unreg = np.mean(SP_V) * SP_multiplier + random.randint(5, 100)
        satstate.loc[idx, 'EPS_AOM_V-PS-UNREG'] = (int(AOM_V_PS_Unreg))

        if (Cell_Temp <= Heater_On_Thres):
            isHeat = 1
        elif (isHeat and (Cell_Temp >= Heater_Off_Thres)):
            isHeat = 0

        Cell_Temp = Cell_Temp + np.mean(Batt_dtemp) * dt + isHeat * Heat_Rate * dt
        satstate.loc[idx, 'EPS_BMM_Cell_Temp_1'] = (Cell_Temp + random.randint(-100, 100) / 100)
        satstate.loc[idx, 'EPS_BMM_Cell_Temp_2'] = (Cell_Temp + random.randint(-100, 100) / 100)
        satstate.loc[idx, 'EPS_BMM_Cell_Temp_3'] = (Cell_Temp + random.randint(-100, 100) / 100)
        satstate.loc[idx, 'EPS_BMM_Cell_Temp_4'] = (Cell_Temp + random.randint(-100, 100) / 100)
        satstate.loc[idx, 'EPS_BMM_Avg_Cell_Temp'] = (Cell_Temp)

        satstate.loc[idx, 'EPS_BMM_Cell_1_V'] = (int(Batt_V_now[0]))
        satstate.loc[idx, 'EPS_BMM_Cell_2_V'] = (int(Batt_V_now[1]))
        satstate.loc[idx, 'EPS_BMM_Cell_3_V'] = (int(Batt_V_now[2]))
        satstate.loc[idx, 'EPS_BMM_Cell_4_V'] = (int(Batt_V_now[3]))
        satstate.loc[idx, 'EPS_BMM_Cell_1_I(DoNotUse)'] = (int(Batt_I_now[0]))
        satstate.loc[idx, 'EPS_BMM_Cell_2_I(DoNotUse)'] = (int(Batt_I_now[1]))
        satstate.loc[idx, 'EPS_BMM_Cell_3_I(DoNotUse)'] = (int(Batt_I_now[2]))
        satstate.loc[idx, 'EPS_BMM_Cell_4_I(DoNotUse)'] = (int(Batt_I_now[3]))
        satstate.loc[idx, 'EPS_BMM_V_PS_BATT_IN'] = (int(np.sum(Batt_V_now)))

        PS_BMM_Unreg = np.sum(Batt_V_now) - random.randint(5, 50)
        PS_SYS = PS_BMM_Unreg - random.randint(5, 50)
        satstate.loc[idx, 'EPS_BMM_V_PS_UNREG'] = (int(PS_BMM_Unreg))
        satstate.loc[idx, 'EPS_BMM_V_PS_SYS'] = (int(PS_SYS))
        PS_PCMD_Unreg = PS_BMM_Unreg - random.randint(50, 70)
        satstate.loc[idx, 'EPS_PCDM_V-UNREG-IN'] = (int(PS_PCMD_Unreg))
        satstate.loc[idx, 'EPS_PCDM_I-UNREG-IN'] = (int(Total_Power / PS_PCMD_Unreg))

        if (np.sum(cell_balance_status) > 0):
            satstate.loc[idx, 'EPS_BMM_Cell_Bal'] = (int(np.argmax(cell_balance_status) + 1))
        else:
            satstate.loc[idx, 'EPS_BMM_Cell_Bal'] = (0)


# --------------------------------------------------------------- cell 23 ----
def OBCMCUFail(satstate, idx_array, fixes=None):
    fixes = fixes or {}
    TMSI_12Vidlemax = 59
    TMSI_12Vidlemin = 22
    import random

    idx = idx_array[0]
    mcuselect = satstate['EPS_PCM_OBC-MCU-SEL'][idx]
    if (mcuselect == 1):
        mcuselect = 2
        mcureselect = 1
    else:
        mcuselect = 1
        mcureselect = 2

    count = 0
    for i in range(idx, len(satstate['EPS_PCM_OBC-MCU-SEL'])):
        if (count == 10):
            # [BUG-FIX BUG-04] notebook wrote loc[idx] (== first row) and never
            # incremented count, so the reselect branch could never trigger
            if fixes.get('mcufail_loc_idx', False):
                satstate.loc[i, 'EPS_PCM_OBC-MCU-SEL'] = mcureselect
            else:
                satstate.loc[idx, 'EPS_PCM_OBC-MCU-SEL'] = mcureselect
        else:
            if fixes.get('mcufail_loc_idx', False):
                satstate.loc[i, 'EPS_PCM_OBC-MCU-SEL'] = mcuselect
            else:
                satstate.loc[idx, 'EPS_PCM_OBC-MCU-SEL'] = mcuselect
        if fixes.get('mcufail_loc_idx', False):
            count = count + 1

    for idx in idx_array:
        satstate.loc[idx, 'OBC_DSP_Failure'] = True
        DSP = random.randint(TMSI_12Vidlemin, TMSI_12Vidlemax)
        new_current = satstate['EPS_PCDM_I-PS-12V-OBC'][idx]
        satstate.loc[idx, 'EPS_PCDM_I-PS-12V-OBC'] = new_current - DSP


# --------------------------------------------------------------- cell 24 ----
def OBCNoResponse(satstate, idx_array, fixes=None):
    fixes = fixes or {}
    for idx in idx_array:
        satstate.loc[idx, 'OBC_NoResponseToEPS'] = True
        satstate.loc[idx, 'EPS_PCM_OBC-MCU-SEL'] = int((idx % 2) + 1)
        satstate.loc[idx, 'YYYY-mm-ddTHH:MM:SS (Satellite)'] = satstate['YYYY-mm-ddTHH:MM:SS (Satellite)'][idx_array[0]]
        satstate.loc[idx, 'PARAMETER'] = satstate['PARAMETER'][idx_array[0]]
        satstate.loc[idx, 'OBC_Enter_LEOP'] = satstate['OBC_Enter_LEOP'][idx_array[0]]
        satstate.loc[idx, 'OBC_UTC_time'] = satstate['OBC_UTC_time'][idx_array[0]]
        satstate.loc[idx, 'OBC_VPS_3V3_SDC1'] = satstate['OBC_VPS_3V3_SDC1'][idx_array[0]]
        satstate.loc[idx, 'OBC_VPS_3V3_SDC2'] = satstate['OBC_VPS_3V3_SDC2'][idx_array[0]]
        satstate.loc[idx, 'OBC_VPS_3V3_FRTC'] = satstate['OBC_VPS_3V3_FRTC'][idx_array[0]]
        satstate.loc[idx, 'OBC_VPS_3V3_SPIFL'] = satstate['OBC_VPS_3V3_SPIFL'][idx_array[0]]
        satstate.loc[idx, 'OBC_VPS_3V3_GNSS'] = satstate['OBC_VPS_3V3_GNSS'][idx_array[0]]
        satstate.loc[idx, 'OBC_IPS_3V3_GNSS'] = satstate['OBC_IPS_3V3_GNSS'][idx_array[0]]
        satstate.loc[idx, 'OBC_VPS_5V_GNSS_ANT'] = satstate['OBC_VPS_5V_GNSS_ANT'][idx_array[0]]
        if fixes.get('obcnoresponse_gnss_pwr', False):
            # [BUG-FIX BUG-06] notebook copied the GNSS antenna VOLTAGE into
            # OBC_GNSS_PWR; intent is to freeze the PWR flag
            satstate.loc[idx, 'OBC_GNSS_PWR'] = satstate['OBC_GNSS_PWR'][idx_array[0]]
        else:
            satstate.loc[idx, 'OBC_GNSS_PWR'] = satstate['OBC_VPS_5V_GNSS_ANT'][idx_array[0]]
        satstate.loc[idx, 'OBC_GNSS_POS_VALID'] = satstate['OBC_GNSS_POS_VALID'][idx_array[0]]
        satstate.loc[idx, 'OBC_GPS_time'] = satstate['OBC_GPS_time'][idx_array[0]]


# --------------------------------------------------------------- cell 25 ----
def CIMNoResponse(satstate, idx_array):
    import random
    EPS_lineloss_min = 1
    EPS_lineloss_max = 5
    isgpass_init = satstate['CIM_groundpass_mode'][idx_array[0]]

    for idx in idx_array:
        satstate.loc[idx, 'CIM_NoResponseToEPS'] = True
        isgpass = satstate['CIM_groundpass_mode'][idx]
        satstate.loc[idx, 'CIM_groundpass_mode'] = isgpass_init

        satstate.loc[idx, 'CIM_RESET-COUNT'] = satstate['CIM_RESET-COUNT'][idx_array[0]]
        satstate.loc[idx, 'CIM_total_uptime'] = satstate['CIM_total_uptime'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_I-PS-3V3-AX100'] = satstate['CIM_ADC_I-PS-3V3-AX100'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_I-PS-12V-CM1'] = satstate['CIM_ADC_I-PS-12V-CM1'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_I-PS-12V-CM2'] = satstate['CIM_ADC_I-PS-12V-CM2'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_I-PS-12V-SXCVR'] = satstate['CIM_ADC_I-PS-12V-SXCVR'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_I-PS-3V3-FPGA'] = satstate['CIM_ADC_I-PS-3V3-FPGA'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-3V3-CM1'] = satstate['CIM_ADC_V-PS-3V3-CM1'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-3V3-CM2'] = satstate['CIM_ADC_V-PS-3V3-CM2'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-3V3-AX100'] = satstate['CIM_ADC_V-PS-3V3-AX100'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-12V-CM1'] = satstate['CIM_ADC_V-PS-12V-CM1'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-12V-CM2'] = satstate['CIM_ADC_V-PS-12V-CM2'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-12V-SXCVR'] = satstate['CIM_ADC_V-PS-12V-SXCVR'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-3V3-FPGA'] = satstate['CIM_ADC_V-PS-3V3-FPGA'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-3V3-SDC'] = satstate['CIM_ADC_V-PS-3V3-SDC'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-3V3-FRTC'] = satstate['CIM_ADC_V-PS-3V3-FRTC'][idx_array[0]]
        satstate.loc[idx, 'CIM_ADC_V-PS-3V3-SPIFL'] = satstate['CIM_ADC_V-PS-3V3-SPIFL'][idx_array[0]]
        satstate.loc[idx, 'CIM_session_uptime'] = satstate['CIM_session_uptime'][idx_array[0]]
        satstate.loc[idx, 'CIM_Freertos_uptime'] = satstate['CIM_Freertos_uptime'][idx_array[0]]
        satstate.loc[idx, 'CIM_CPU_Temp'] = satstate['CIM_CPU_Temp'][idx_array[0]]
        satstate.loc[idx, 'CIM_SBAND_PABTemp'] = satstate['CIM_SBAND_PABTemp'][idx_array[0]]
        satstate.loc[idx, 'CIM_SBAND_BBTemp'] = satstate['CIM_SBAND_BBTemp'][idx_array[0]]
        satstate.loc[idx, 'CIM_SBAND_Pwr_En_N'] = satstate['CIM_SBAND_Pwr_En_N'][idx_array[0]]
        satstate.loc[idx, 'CIM_UHF_PwrEN_N'] = satstate['CIM_UHF_PwrEN_N'][idx_array[0]]
        if (isgpass != isgpass_init):
            SBAND_lineloss = 1 - random.randint(EPS_lineloss_min, EPS_lineloss_max) / 100
            if (isgpass_init):
                satstate.loc[idx, 'EPS_PCDM_I-PS-12V-S-BAND'] = int(random.randint(800, 1000) / SBAND_lineloss)
                satstate.loc[idx, 'EPS_PCDM_I-PS-12V-UHF'] = random.randint(270, 330)
            else:
                satstate.loc[idx, 'EPS_PCDM_I-PS-12V-S-BAND'] = int(random.randint(0, 200) / SBAND_lineloss)
                satstate.loc[idx, 'EPS_PCDM_I-PS-12V-UHF'] = random.randint(0, 100)


# --------------------------------------------------------------- cell 26 ----
def ADCSMCUFail(satstate, idx_array, maxcount=0, fixes=None):
    fixes = fixes or {}
    TMSI_12Vidlemax = 59
    TMSI_12Vidlemin = 22
    import random

    idx = idx_array[0]
    mcuselect = satstate['EPS_PCM_ADCS-MCU-SEL'][idx]
    if (mcuselect == 1):
        mcuselect = 2
        mcureselect = 1
    else:
        mcuselect = 1
        mcureselect = 2

    count = 0
    for i in range(idx, len(satstate['EPS_PCM_ADCS-MCU-SEL'])):
        if (count == maxcount):
            if fixes.get('mcufail_loc_idx', False):
                satstate.loc[i, 'EPS_PCM_ADCS-MCU-SEL'] = mcureselect
            else:
                satstate.loc[idx, 'EPS_PCM_ADCS-MCU-SEL'] = mcureselect
        else:
            if fixes.get('mcufail_loc_idx', False):
                satstate.loc[i, 'EPS_PCM_ADCS-MCU-SEL'] = mcuselect
            else:
                satstate.loc[idx, 'EPS_PCM_ADCS-MCU-SEL'] = mcuselect
        if fixes.get('mcufail_loc_idx', False):
            count = count + 1

    for idx in idx_array:
        satstate.loc[idx, 'ADCS_DSP_Failure'] = True
        DSP = random.randint(TMSI_12Vidlemin, TMSI_12Vidlemax)
        new_current = satstate['EPS_PCDM_I-PS-12V-ADCS'][idx]
        satstate.loc[idx, 'EPS_PCDM_I-PS-12V-ADCS'] = new_current - DSP


# ------------------------------------------------------- cells 28 + 30 ------
ERROR_LABELS = ['GPS_LockFail', 'GPS_ANTFail', 'GPS_Receiverfail', 'OBC_DSP_Failure',
                'OBC_NoResponseToEPS', 'CIM_NoResponseToEPS', 'CIM_UHFfail', 'CIM_SBANDfail',
                'CIM_SBANDOverHeat', 'CIM_Reset', 'BMM_Reset', 'IMUA_OverCurrent',
                'IMUA_OverHeat', 'IMUB_OverHeat', 'IMUA_GyroScope_CalibrationError',
                'Reaction_Wheel_Tripped', 'Reaction_Wheel_Saturation', 'Reaction_Wheel_NoResponse',
                'MagneticTorquerFail', 'Magnetometer_CalibrationError', 'ADCS_Detumble',
                'ADCS_DSP_Failure', 'PV_LowEfficiency']

# group layout from notebook cell 28
ERROR_ARRAY = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 22], [11, 12, 13, 14, 19], [15, 16, 17, 18], [20, 21]]


def build_sequence(rng_cfg, num_of_seq):
    """Notebook cell 28: randomized error sequence and intervals."""
    import random
    num_of_err = 23
    tr_ranges = rng_cfg["tr_ranges"]
    tr_min = np.array([tr_ranges["g0_independent"][0], tr_ranges["g1_cim"][0], tr_ranges["g2_eps"][0],
                       tr_ranges["g3_imu"][0], tr_ranges["g4_rw_mt"][0], tr_ranges["g5_detumble_dsp"][0]])
    tr_max = np.array([tr_ranges["g0_independent"][1], tr_ranges["g1_cim"][1], tr_ranges["g2_eps"][1],
                       tr_ranges["g3_imu"][1], tr_ranges["g4_rw_mt"][1], tr_ranges["g5_detumble_dsp"][1]])

    err_seq = np.zeros((num_of_seq, num_of_err))
    for i in range(0, num_of_seq):
        err_seq[i, :] = np.arange(0, num_of_err)
        random.shuffle(err_seq[i, :])

    initial_index = random.randint(*rng_cfg["initial_index_range"])
    interval_index = np.zeros((num_of_seq * num_of_err))
    err_seq = err_seq.reshape(num_of_seq * num_of_err, -1)
    err_seq = err_seq.ravel()
    err_interval = np.zeros((len(err_seq)))
    for i in range(0, len(err_seq)):
        interval_index[i] = random.randint(*rng_cfg["interval_index_range"])
        for k in range(0, len(ERROR_ARRAY)):
            if err_seq[i] in ERROR_ARRAY[k]:
                err_interval[i] = int(random.randint(tr_min[k], tr_max[k]))
    return initial_index, err_seq, err_interval, interval_index


def inject(load_filename, error_filename, rng_cfg, fixes, dt=60):
    """Notebook cell 30 driver. Returns (satstate, stats dict)."""
    import random

    satstate = pd.read_csv(load_filename)
    datasize = satstate.shape[0]

    initial_index, err_seq, err_interval, interval_index = build_sequence(rng_cfg, rng_cfg["num_of_seq"])

    idx_start = initial_index
    n_applied = 0
    n_skipped = 0
    applied_by_type = {}
    for iseq in range(0, len(err_interval)):
        idx_end = idx_start + err_interval[iseq]
        if fixes.get('clip_fault_ranges', False) and idx_start >= datasize:
            n_skipped += 1
            idx_start = idx_end + interval_index[iseq]
            continue
        iend = min(idx_end, datasize) if fixes.get('clip_fault_ranges', False) else idx_end
        idx_array = range(int(idx_start), int(iend))
        if len(idx_array) == 0:
            n_skipped += 1
            idx_start = idx_end + interval_index[iseq]
            continue
        etype = int(err_seq[iseq])

        if (etype == 0):
            GPSlockfail(satstate, idx_array)
        elif (etype == 1):
            GPSANTfail(satstate, idx_array)
        elif (etype == 2):
            GPSRcvRfail(satstate, idx_array)
        elif (etype == 3):
            OBCMCUFail(satstate, idx_array, fixes=fixes)
        elif (etype == 4):
            OBCNoResponse(satstate, idx_array, fixes=fixes)
        elif (etype == 5):
            CIMNoResponse(satstate, idx_array)
        elif (etype == 6):
            CIMReset(satstate, idx_array, dt)
        elif (etype == 7):
            UHFfail(satstate, idx_array)
        elif (etype == 8):
            Sbandfail(satstate, idx_array)
        elif (etype == 9):
            selection = random.randint(0, 1)
            SbandHeat(satstate, idx_array, iselect=selection)
        elif (etype == 10):
            BMMReset(satstate, idx_array, dt)
        elif (etype == 11):
            maxcount = random.randint(5, 10)
            dtemp = random.randint(0, 1) / 10
            IMUAOverCurrent(satstate, idx_array, maxcount, dtemp)
        elif (etype == 12):
            dtemp = random.randint(10, 20) / 10
            IMUAOverHeat(satstate, idx_array, dtemp)
        elif (etype == 13):
            dtemp = random.randint(10, 20) / 10
            IMUBOverHeat(satstate, idx_array, dtemp)
        elif (etype == 14):
            GyroACalibration(satstate, idx_array)
        elif (etype == 15):
            RWTrip(satstate, idx_array, fixes=fixes)
        elif (etype == 16):
            RWSaturation(satstate, idx_array, fixes=fixes)
        elif (etype == 17):
            RWNotResponsive(satstate, idx_array, fixes=fixes)
        elif (etype == 18):
            rw_change = random.randint(5, 15)
            TorquerFail(satstate, idx_array, rw_change, fixes=fixes)
        elif (etype == 19):
            selectmgm = random.randint(0, 1)
            MagCalibration(satstate, idx_array, iselect=selectmgm, fixes=fixes)
        elif (etype == 20):
            ADSDetumbling(satstate, idx_array)
        elif (etype == 21):
            selectcount = random.randint(7, 15)
            ADCSMCUFail(satstate, idx_array, maxcount=selectcount, fixes=fixes)
        elif (etype == 22):
            loweff = np.floor(random.randint(0, 4000) / 10000)
            NoSolarPower(satstate, idx_array, loweff=loweff)

        n_applied += 1
        applied_by_type[ERROR_LABELS[etype]] = applied_by_type.get(ERROR_LABELS[etype], 0) + 1
        idx_start = idx_end + interval_index[iseq]

    satstate.to_csv(error_filename, header=True, index=False)
    stats = {"datasize": datasize, "initial_index": initial_index,
             "n_sequences_offered": len(err_interval), "n_applied": n_applied,
             "n_skipped": n_skipped, "by_type": applied_by_type}
    return satstate, stats
