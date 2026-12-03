"""Faithful port of FullSatDataGeneration.ipynb (and its NoReset twin, which is
cell-for-cell identical in generation logic).

Provenance: every function/loop mirrors a numbered notebook cell; deviations are
tagged [ENV-FIX] (python 3.12 / satkit 0.24 compatibility, no math change) and
[BUG-FIX] (flagged, see BUGS.md).

Maths is unchanged with respect to the notebook except where a [BUG-FIX] flag
is enabled in config (fixes.*).
"""
import datetime
import math
import os
import random

import numpy as np
import pandas as pd

import satkit as sk
import ppigrf


# ---------------------------------------------------------------- cell 0 ----
def check_occultation(rtarget, rref, threshold=100):
    import math
    import numpy as np
    d2r = math.pi / 180
    relative_angle = math.acos(np.dot(rtarget, rref) / np.linalg.norm(rtarget) / np.linalg.norm(rref)) / d2r
    earth_radius = 6378.145
    occult = 0
    if (relative_angle >= 178):
        occult = 1
    elif ((relative_angle >= 90)):
        R = np.linalg.norm(rtarget)
        h = R * math.cos((relative_angle - 90) * d2r)
        if (h < (earth_radius + threshold)):
            occult = 1
    return occult


# ---------------------------------------------------------------- cell 1 ----
def soc_voltage_interpolation(soc_now=0, soc_array=100, voltage_array=0):
    import numpy as np
    batt_v = 0
    flag = 1
    for i in range(1, len(soc_array)):
        if ((soc_now >= soc_array[i]) and flag):
            batt_v = (voltage_array[i - 1] - voltage_array[i]) * (soc_now - soc_array[i]) / (soc_array[i - 1] - soc_array[i]) + voltage_array[i]
            flag = 0
    return batt_v


# ---------------------------------------------------------------- cell 2 ----
def charge_simulator(dt, iseclipse, Pout, Pgen, Pgen_Error, Batt_v_now, Batt_I_now,
                     Batt_num, max_cap, charge_status, balance_threshold, balance_status,
                     soc_array, voltage_array, Isc_array, Voc_array, Vmp_array, Imp_array,
                     PV_parallel, PV_series, fix_cell_balance_guard=False):
    # to simulate charge condition
    # will provide battery temperature change condition too
    import numpy as np
    import random
    import math

    chargedis_thres = 100  # if charge rate above 100mAh, there is change of temperature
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
    Vload = Vmp
    Iload = Imp
    Pused = Pout - Pgen
    update_PV = 0
    if (sum(charge_status) >= 1):
        if (Pgen >= Pout):
            Pused = 0
            if ((Pgen - Pout) >= 1000000):
                # only change if more than 1W
                Vload = Pout / (total_number * Isc) / Pgen_Error
                if ((Vload <= Vmp) and (Vload > 0)):
                    Iload = Isc
                    update_PV = 1
                else:
                    for Vstep in range(Vmp * 1000, Voc * 1000, 1):
                        Vload = Vstep / 1000
                        Iload = Pout / (total_number * Vload) / Pgen_Error
                        if (Iload < Imp):
                            update_PV = 2
                            break

    if (iseclipse):
        PV_V = 0
        PV_I = 0
    else:
        PV_V = Vload
        PV_I = Iload

    # simulate cell balancing
    isbalance = 0
    minIdx = 0  # [ENV-FIX] define so the already-balancing branch always has a value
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
        if fix_cell_balance_guard:
            # [BUG-FIX BUG-05] notebook wrote `if (i!=Batt_num)` which is always
            # true; intent is to skip the cell that is being balanced. Also
            # recompute minIdx while balancing continues (matches
            # reduce_charge_simulator in FaultGenerator.ipynb).
            minIdx = np.argmin(Batt_v_now)
        for i in range(0, Batt_num):
            if (i != Batt_num) if not fix_cell_balance_guard else (i != minIdx):
                dV = Batt_v_now[i] - Batt_v_now[minIdx]
                if (dV >= balance_threshold[1]):
                    balance_I[i] = np.min(np.array([balance_threshold[3], dV / balance_threshold[0] * (balance_threshold[3] - balance_threshold[2]) + balance_threshold[2]]))
                else:
                    balance_I[i] = 0

    # udpate battery status for next time step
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
    return Batt_I, Batt_V, PBatt_I, PBatt_V, Batt_soc, Batt_dtemp, charge_status, balance_status, PV_V, PV_I, update_PV


def _vec3(x):
    """[ENV-FIX] satkit >=0.20 returns (1,3) arrays from sgp4() and quaternion
    products; notebooks were written for flat 3-vectors. Pure reshape."""
    return np.asarray(x, dtype=float).reshape(3)


def generate(cfg):
    """Run the full satellite telemetry generation; returns (satstate_df, out_csv_path)."""
    import time as _time

    # ------------------------------------------------------------- cell 3 ----
    try:
        sk.utils.update_datafiles()
    except Exception:
        print("Satkit datafiles will not update")

    seed = cfg["run"].get("seed")
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # ------------------------------------------------------------- cell 4 ----
    duration = int(cfg["run"]["duration_days"])
    datasize = duration * 86400
    starttime = datetime.datetime.fromisoformat(cfg["run"]["start_epoch"])
    endtime = datetime.datetime.fromtimestamp(int(starttime.timestamp() + datasize))

    # ------------------------------------------------------------- cell 6 ----
    tle = cfg["tle"]
    tle_lines = [tle["line0"], tle["line1"], tle["line2"]]

    d2r = math.pi / 180
    dt = cfg["run"]["dt"]
    sunfov = 60 * d2r if "sun_fov_deg" not in cfg["adcs"] else cfg["adcs"]["sun_fov_deg"] * d2r
    min_elevation = cfg["adcs"]["min_elevation_deg"]
    occultation_threshold = cfg["adcs"]["occultation_threshold_km"]
    adcs_point_error = cfg["adcs"]["pointing_error_deg"]

    Lsat = sk.TLE.from_lines(tle_lines)
    timenow = starttime
    pTEME, _vTEME = sk.sgp4(Lsat, timenow)
    pTEME = _vec3(pTEME)
    _vTEME = _vec3(_vTEME)

    # ------------------------------------------------------------- cell 7 ----
    datalabel_path = cfg["datalabel"]
    if not os.path.isabs(datalabel_path):
        datalabel_path = os.path.join(cfg["_cfg_dir"], datalabel_path)
    df = pd.read_csv(datalabel_path)
    satstate = {}
    for k in df['ITEM']:
        satstate.setdefault(k, [])

    # ------------------------------------------------------------- cell 8 ----
    obc_mcu_select = 1
    adcs_mcu_select = 1
    pcdm_primary_bus = 0
    mspV = 3000
    mspI = 1
    TMSV = 3300
    TMSI_opmax = 400
    TMSI_opmin = 245
    TMSI_idlemax = 215
    TMSI_idlemin = 80

    OBC_UTC_Delay = 0
    cim_reset_count = 0
    CIM_total_uptime = random.randint(-dt, dt)
    # [ENV-FIX] int(): python 3.12 removed float args for randint (old behaviour
    # identical: randint(0, 30.0) == randint(0, 30))
    CIM_sesion_uptime = random.randint(0, int(dt * 0.5))
    CIM_Freertos_uptime = random.randint(0, int(dt * 0.5))
    SBAND_PABTemp = int(df[df['ITEM'] == 'CIM_SBAND_PABTemp']['PARAM_3'].iloc[0])
    SBAND_BBTemp = int(df[df['ITEM'] == 'CIM_SBAND_BBTemp']['PARAM_3'].iloc[0])
    OBC_Other_Current = 60
    CIM_Other_Current = 60
    GNSS_ANT_Current = 25

    IMUB_Current = 16
    samplig_threshold = 100
    ADCS_Uptime_session = random.randint(0, int(dt * 0.25))
    ADCS_Uptime_total_MCU1 = random.randint(0, int(dt * 0.25))
    ADCS_MTX = 0
    ADCS_MTY = 0
    ADCS_MTZ = 0
    ADCS_RW_SpeedDiff = 10
    RW_set_ratio = 80
    IMUA_std_err = 0.5 * d2r
    IMUB_std_err = 0.2 * d2r
    random_rate = np.random.randn(3)
    z_rate = random.randint(-100, 100) / 100000
    rotation_rate = random.randint(0, 200) / 100
    random_rate_norm = random_rate / np.linalg.norm(random_rate) * rotation_rate
    random_rate_norm[2] = z_rate
    angular_rate_A = random_rate_norm + IMUA_std_err * np.random.randn(3)
    angular_rate_B = random_rate_norm + IMUB_std_err * np.random.randn(3)

    EPS_boost_min = 85
    EPS_boost_max = 93
    EPS_buck_min = 88
    EPS_buck_max = 95
    EPS_ChargeDis_min = 85
    EPS_ChargeDis_max = 91
    EPS_lineloss_min = 1
    EPS_lineloss_max = 5

    pcdm_reset = 0
    pcdm_reset_count = 0
    pcdm_total_uptime = random.randint(0, 2)
    pcdm_session_uptime = random.randint(0, 2)
    pcdm_freertos_session_uptime = random.randint(0, 2)
    PCDM_PCB_T_Now = 22

    BMM_PCB_T_Now = 20
    cell_balance_threshold = np.array([50, 20, 50, 100])
    batt_soc_array = np.array([100, 85, 20, 0])
    batt_v_array = np.array([4150, 3900, 3450, 2500])
    batt_max_volt = 4150
    batt_min_volt = 2500
    batt_soc = 90
    batt_cap = 6800
    batt_nominal_V = 3.65
    Batt_num = 4
    cell_balance_status = np.zeros((Batt_num))
    Batt_I_now = np.ones((Batt_num)) * batt_soc * batt_cap / 100
    Batt_V_now = np.zeros((Batt_num))
    Batt_soc = np.ones((Batt_num)) * batt_soc
    Cell_Temp = 10
    for i in range(0, Batt_num):
        Batt_V_now[i] = soc_voltage_interpolation(batt_soc, batt_soc_array, batt_v_array)

    cell_charge_status = np.zeros((Batt_num))
    bmm_mcu_reset = 0
    bmm_mcu_reset_count = 0
    bmm_force_reset = 0
    bmm_force_reset_count = 0
    bmm_session_uptime = random.randint(0, 2)
    bmm_freertos_session_uptime = random.randint(0, 2)
    bmm_mcu_total_uptime = random.randint(0, 2)

    ocp_value = 16660
    Heat_Rate = 0.4 / 60
    Cool_Rate = 0.2 / 60
    Heater_On_Thres = 0
    Heater_Off_Thres = 12
    Heater_rate = 0.2 / 60
    isHeat = 0

    aom_reset = 0
    aom_reset_count = 0
    aom_total_uptime = random.randint(0, 2)
    aom_session_uptime = random.randint(0, 2)
    aom_freertos_session_uptime = random.randint(0, 2)
    AOM_PCB_T_Now = 20
    AOM_SP_T_Now = 0
    SP_Heat_Rate = 4
    SP_Cool_Rate = 5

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

    isgpass = 0
    gdsn = cfg["ground_station"]
    gdsn_coord = sk.itrfcoord(latitude_deg=gdsn["latitude_deg"],
                              longitude_deg=gdsn["longitude_deg"],
                              altitude=gdsn["altitude_m"])
    gdsn_pos = _vec3(gdsn_coord.vector)
    gdsn_unit = gdsn_pos / np.linalg.norm(gdsn_pos)

    isTKactivate = 0
    isThruster = 0

    fix_balance = bool(cfg["faults"]["fixes"]["cell_balance_guard"])

    # ------------------------------------------------------------- cell 9 ----
    eclipsedata = []
    for tnum in range(0, int(endtime.timestamp() - starttime.timestamp()), dt):
        time_temp = datetime.datetime.fromtimestamp(int(starttime.timestamp() + tnum))
        timenow = time_temp
        satstate['PARAMETER'].append(int(time_temp.timestamp()))
        satstate['YYYY-mm-ddTHH:MM:SS (Satellite)'].append(time_temp.strftime('%Y-%m-%dT%H:%M:%S'))
        pTEME, _vTEME = sk.sgp4(Lsat, timenow)
        pTEME = _vec3(pTEME)
        _vTEME = _vec3(_vTEME)
        qrot = sk.frametransform.qteme2itrf(timenow)
        pITRF = _vec3(qrot * pTEME)

        sunpos = _vec3(sk.sun.pos_gcrf(timenow))
        iseclipse = check_occultation(pTEME / 1000, sunpos / 1000, occultation_threshold)
        satstate['iseclipse(DoNotUse)'].append(iseclipse)
        eclipsedata.append(iseclipse)
        g2sat = pITRF - gdsn_pos
        g2satu = g2sat / np.linalg.norm(g2sat)
        if (np.dot(gdsn_unit, g2satu) >= math.cos((90 - min_elevation) * d2r)):
            isgpass = 1
        else:
            isgpass = 0

        GPS_week = int(np.floor((timenow.timestamp() - datetime.datetime(1980, 1, 5, 23, 59, 42).timestamp()) / (7 * 86400)))
        GPS_msec = int((timenow.timestamp() - datetime.datetime(1980, 1, 5, 23, 59, 42).timestamp() - GPS_week * 7 * 86400) * 1000)
        satstate['GPS_GPSweek'].append(int(GPS_week))
        satstate['GPS_GPSmsec'].append(int(GPS_msec))
        satstate['GPS_rEF_Matrix[1]'].append(pITRF[0] / 1000)
        satstate['GPS_rEF_Matrix[2]'].append(pITRF[1] / 1000)
        satstate['GPS_rEF_Matrix[3]'].append(pITRF[2] / 1000)

        point_error = random.randrange(0, adcs_point_error * 100) / 100 * d2r
        rotXmat = np.array([[1, 0, 0], [0, math.cos(point_error), math.sin(point_error)], [0, -math.sin(point_error), math.cos(point_error)]])
        rotYmat = np.array([[math.cos(point_error), 0, -math.sin(point_error)], [0, 1, 0], [math.sin(point_error), 0, math.cos(point_error)]])
        rotZmat = np.array([[math.cos(point_error), math.sin(point_error), 0], [-math.sin(point_error), math.cos(point_error), 0], [0, 0, 1]])
        sat2sun = (pTEME - sunpos) / np.linalg.norm(pTEME - sunpos)
        sath = np.cross(sat2sun, _vTEME) / np.linalg.norm(np.cross(sat2sun, _vTEME))
        satx = np.cross(sath, sat2sun) / np.linalg.norm(np.cross(sath, sat2sun))

        adcs_time = datetime.datetime.fromtimestamp(int(starttime.timestamp() + tnum - random.randint(0, 5)))
        satstate['ADCS_EXT UTC Time'].append(adcs_time.strftime('%Y-%m-%dT%H:%M:%S'))
        ADCS_Uptime_total_MCU1 = ADCS_Uptime_total_MCU1 + dt
        satstate['ADCS Uptime total MCU1'].append(ADCS_Uptime_total_MCU1)
        ADCS_Uptime_session = ADCS_Uptime_session + dt
        satstate['ADCS Uptime session'].append(ADCS_Uptime_session)

        CMDT = 0
        Primary_Gyro = 0
        Primary_Magn = 0

        if (iseclipse):
            adcs_mode = 2
            rw_mode = 9
            mt_mode = 3
            sunVector_body = np.zeros((3))
        else:
            adcs_mode = 3
            rw_mode = 1
            mt_mode = 1

        satstate['CMDT'].append(int(CMDT))
        satstate['ADCS MODE'].append(int(adcs_mode))
        satstate['RW MODE'].append(int(rw_mode))
        satstate['MT MODE'].append(int(mt_mode))
        satstate['Primary Gyro'].append(int(Primary_Gyro))
        satstate['Primary Magn'].append(int(Primary_Magn))

        if (adcs_mode == 3):
            sunRot = np.vstack((np.vstack((satx, sath)), sat2sun))
            sunVector_body = -rotYmat @ rotXmat @ sunRot @ sat2sun / np.linalg.norm(sat2sun)
        else:
            sunVector_body = np.zeros((3))

        if ((-sunVector_body[2]) >= math.cos(sunfov)):
            satstate['FSSNZ Sun Vector X'].append(sunVector_body[0])
            satstate['FSSNZ Sun Vector Y'].append(sunVector_body[1])
            satstate['FSSNZ Sun Vector Z'].append(sunVector_body[2])
        else:
            satstate['FSSNZ Sun Vector X'].append(0)
            satstate['FSSNZ Sun Vector Y'].append(0)
            satstate['FSSNZ Sun Vector Z'].append(0)

        random_rate = np.random.randn(3)
        z_rate = random.randint(-100, 100) / 100000
        rotation_rate = random.randint(-100, 100) / 100
        random_rate_norm = random_rate / np.linalg.norm(random_rate) * rotation_rate
        random_rate_norm[2] = z_rate
        if (adcs_mode == 3):
            angular_rate_A = random_rate_norm + IMUA_std_err * np.random.randn(3)
            angular_rate_B = random_rate_norm + IMUB_std_err * np.random.randn(3)

        satstate['IMUA Gyroscope X'].append(angular_rate_A[0])
        satstate['IMUA Gyroscope Y'].append(angular_rate_A[1])
        satstate['IMUA Gyroscope Z'].append(angular_rate_A[2])
        satstate['IMUB Gyroscope X'].append(angular_rate_B[0])
        satstate['IMUB Gyroscope Y'].append(angular_rate_B[1])
        satstate['IMUB Gyroscope Z'].append(angular_rate_B[2])

        satstate['RWX max_speed_rpm'].append(int(9000))
        satstate['RWY max_speed_rpm'].append(int(9000))
        satstate['RWZ max_speed_rpm'].append(int(9000))

        RWX_set = random.randint(RW_set_ratio * int(df[df['ITEM'] == 'RWX Set Speed']['PARAM_1'].iloc[0]), RW_set_ratio * int(df[df['ITEM'] == 'RWX Set Speed']['PARAM_2'].iloc[0])) / 100
        RWX_Diff = random.randint(-ADCS_RW_SpeedDiff, ADCS_RW_SpeedDiff)
        RWY_set = random.randint(RW_set_ratio * int(df[df['ITEM'] == 'RWY Set Speed']['PARAM_1'].iloc[0]), RW_set_ratio * int(df[df['ITEM'] == 'RWY Set Speed']['PARAM_2'].iloc[0])) / 100
        RWY_Diff = random.randint(-ADCS_RW_SpeedDiff, ADCS_RW_SpeedDiff)
        RWZ_set = random.randint(RW_set_ratio * int(df[df['ITEM'] == 'RWZ Set Speed']['PARAM_1'].iloc[0]), RW_set_ratio * int(df[df['ITEM'] == 'RWZ Set Speed']['PARAM_2'].iloc[0])) / 100
        RWZ_Diff = random.randint(-ADCS_RW_SpeedDiff, ADCS_RW_SpeedDiff)

        satstate['RWX Set Speed'].append(int(RWX_set))
        satstate['RWX Current Speed'].append(int(RWX_set + RWX_Diff))
        satstate['RWY Set Speed'].append(int(RWY_set))
        satstate['RWY Current Speed'].append(int(RWY_set + RWY_Diff))
        satstate['RWZ Set Speed'].append(int(RWZ_set))
        satstate['RWZ Current Speed'].append(int(RWZ_set + RWZ_Diff))

        satstate['ADC_RW X Current'].append(random.randint(int(df[df['ITEM'] == 'ADC_RW X Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_RW X Current']['PARAM_4'].iloc[0])))
        satstate['ADC_RW Y Current'].append(random.randint(int(df[df['ITEM'] == 'ADC_RW Y Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_RW Y Current']['PARAM_4'].iloc[0])))
        satstate['ADC_RW Z Current'].append(random.randint(int(df[df['ITEM'] == 'ADC_RW Z Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_RW Z Current']['PARAM_4'].iloc[0])))

        satstate['RWX Temperature'].append(random.randint(int(df[df['ITEM'] == 'RWX Temperature']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'RWX Temperature']['PARAM_4'].iloc[0])))
        satstate['RWY Temperature'].append(random.randint(int(df[df['ITEM'] == 'RWY Temperature']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'RWY Temperature']['PARAM_4'].iloc[0])))
        satstate['RWZ Temperature'].append(random.randint(int(df[df['ITEM'] == 'RWZ Temperature']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'RWZ Temperature']['PARAM_4'].iloc[0])))

        MT_X_Current = random.randint(int(df[df['ITEM'] == 'ADC_MT X Current']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT X Current']['PARAM_2'].iloc[0]))
        MT_Y_Current = random.randint(int(df[df['ITEM'] == 'ADC_MT Y Current']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT Y Current']['PARAM_2'].iloc[0]))
        MT_Z_Current = random.randint(int(df[df['ITEM'] == 'ADC_MT Z Current']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT Z Current']['PARAM_2'].iloc[0]))
        ADCS_MTX_mag = 1
        ADCS_MTY_mag = 1
        ADCS_MTZ_mag = 1
        if ((mt_mode == 3) or (mt_mode == 2)):
            MTX_time_sample = random.randint(190, 210) * dt
            if (np.fabs(MTX_time_sample - np.floor(MTX_time_sample / (dt * 1000)) * (dt * 1000)) <= samplig_threshold):
                MT_X_Current = random.randint(int(df[df['ITEM'] == 'ADC_MT X Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT X Current']['PARAM_4'].iloc[0]))
                ADCS_MTX_mag = random.randint(105, 150) / 100
            MTY_time_sample = random.randint(19, 20) * dt
            if (np.fabs(MTY_time_sample - np.floor(MTY_time_sample / (dt * 1000)) * (dt * 1000)) <= samplig_threshold):
                MT_Y_Current = random.randint(int(df[df['ITEM'] == 'ADC_MT Y Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT Y Current']['PARAM_4'].iloc[0]))
                ADCS_MTY_mag = random.randint(105, 150) / 100
            MTZ_time_sample = random.randint(19, 20) * dt
            if (np.fabs(MTZ_time_sample - np.floor(MTZ_time_sample / (dt * 1000)) * (dt * 1000)) <= samplig_threshold):
                MT_Z_Current = random.randint(int(df[df['ITEM'] == 'ADC_MT Z Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT Z Current']['PARAM_4'].iloc[0]))
                ADCS_MTZ_mag = random.randint(105, 150) / 100

        satstate['ADC_MT X Current'].append(MT_X_Current)
        satstate['ADC_MT Y Current'].append(MT_Y_Current)
        satstate['ADC_MT Z Current'].append(MT_Z_Current)

        sat_coord = sk.itrfcoord(pITRF)
        Be, Bn, Bu = ppigrf.igrf(sat_coord.longitude_deg, sat_coord.latitude_deg, sat_coord.altitude / 1000, timenow)  # east, north, up
        magv = np.array([Bn, Be, -Bu])
        mgmav = magv
        mag_multiplier = random.randrange(125, 160) / 100
        if (MT_X_Current > 100):
            magv[0] = mag_multiplier * magv[0]
        if (MT_Y_Current > 100):
            magv[1] = mag_multiplier * magv[1]
        if (MT_Z_Current > 100):
            magv[2] = mag_multiplier * magv[2]
        satstate['IMUA Magnetometer X'].append(magv[0][0])
        satstate['IMUA Magnetometer Y'].append(magv[1][0])
        satstate['IMUA Magnetometer Z'].append(magv[2][0])

        mgm_multiplier = random.randrange(125, 200) / 100
        if (MT_X_Current > 100):
            mgmav[0] = mag_multiplier * mgmav[0]
        if (MT_Y_Current > 100):
            mgmav[1] = mag_multiplier * mgmav[1]
        if (MT_Z_Current > 100):
            mgmav[2] = mag_multiplier * mgmav[2]
        satstate['MGMA Magnetometer X'].append(mgmav[0][0])
        satstate['MGMA Magnetometer Y'].append(mgmav[1][0])
        satstate['MGMA Magnetometer Z'].append(mgmav[2][0])

        satstate['ADC_MT X Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_MT X Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT X Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_MT Y Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_MT Y Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT Y Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_MT Z Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_MT Z Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_MT Z Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_RW X Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_RW X Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_RW X Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_RW Y Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_RW Y Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_RW Y Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_RW Z Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_RW Z Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_RW Z Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_FSS PX Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_FSS PX Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_FSS PX Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_FSS NX Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_FSS NX Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_FSS NX Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_FSS NZ Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_FSS NZ Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_FSS NZ Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_MGMA Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_MGMA Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_MGMA Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_MGMA Current'].append(random.randint(int(df[df['ITEM'] == 'ADC_MGMA Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_MGMA Current']['PARAM_4'].iloc[0])))
        satstate['ADC_IMUA Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_IMUA Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_IMUA Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_IMUA Current'].append(random.randint(int(df[df['ITEM'] == 'ADC_IMUA Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_IMUA Current']['PARAM_4'].iloc[0])))
        satstate['IMUA Temperature'].append(random.randint(int(df[df['ITEM'] == 'IMUA Temperature']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'IMUA Temperature']['PARAM_4'].iloc[0])))
        satstate['ADC_IMUB Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_IMUB Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_IMUB Voltage']['PARAM_4'].iloc[0])))
        satstate['IMUB Temperature'].append(random.randint(int(df[df['ITEM'] == 'IMUB Temperature']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'IMUB Temperature']['PARAM_4'].iloc[0])))
        satstate['ADC_PS_SENSOR Voltage'].append(random.randint(int(df[df['ITEM'] == 'ADC_PS_SENSOR Voltage']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_PS_SENSOR Voltage']['PARAM_4'].iloc[0])))
        satstate['ADC_PS_SENSOR Current'].append(random.randint(int(df[df['ITEM'] == 'ADC_PS_SENSOR Current']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'ADC_PS_SENSOR Current']['PARAM_4'].iloc[0])))

        satstate['OBC_Enter_LEOP'].append(0)
        OBC_UTC_Delay = np.max(np.array([OBC_UTC_Delay, random.randint(0, 10)]))
        satstate['OBC_UTC_time'].append(int(time_temp.timestamp()) - OBC_UTC_Delay)
        satstate['OBC_VPS_3V3_SDC1'].append(random.randint(int(df[df['ITEM'] == 'OBC_VPS_3V3_SDC1']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'OBC_VPS_3V3_SDC1']['PARAM_4'].iloc[0])))
        satstate['OBC_VPS_3V3_SDC2'].append(random.randint(int(df[df['ITEM'] == 'OBC_VPS_3V3_SDC2']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'OBC_VPS_3V3_SDC2']['PARAM_4'].iloc[0])))
        satstate['OBC_VPS_3V3_FRTC'].append(random.randint(int(df[df['ITEM'] == 'OBC_VPS_3V3_FRTC']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'OBC_VPS_3V3_FRTC']['PARAM_4'].iloc[0])))
        satstate['OBC_VPS_3V3_SPIFL'].append(random.randint(int(df[df['ITEM'] == 'OBC_VPS_3V3_SPIFL']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'OBC_VPS_3V3_SPIFL']['PARAM_4'].iloc[0])))
        satstate['OBC_VPS_3V3_GNSS'].append(random.randint(int(df[df['ITEM'] == 'OBC_VPS_3V3_GNSS']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'OBC_VPS_3V3_GNSS']['PARAM_4'].iloc[0])))
        satstate['OBC_IPS_3V3_GNSS'].append(random.randint(int(df[df['ITEM'] == 'OBC_IPS_3V3_GNSS']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'OBC_IPS_3V3_GNSS']['PARAM_4'].iloc[0])))
        satstate['OBC_VPS_5V_GNSS_ANT'].append(random.randint(int(df[df['ITEM'] == 'OBC_VPS_5V_GNSS_ANT']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'OBC_VPS_5V_GNSS_ANT']['PARAM_4'].iloc[0])))
        satstate['OBC_GNSS_PWR'].append(1)
        satstate['OBC_GNSS_POS_VALID'].append(1)
        satstate['OBC_GPS_time'].append(int(time_temp.timestamp()))

        satstate['CIM_groundpass_mode'].append(isgpass)
        satstate['CIM_RESET-COUNT'].append(cim_reset_count)
        CIM_total_uptime = CIM_total_uptime + dt
        satstate['CIM_total_uptime'].append(CIM_total_uptime)
        CIM_sesion_uptime = CIM_sesion_uptime + dt
        satstate['CIM_session_uptime'].append(CIM_sesion_uptime)
        CIM_Freertos_uptime = CIM_Freertos_uptime + dt
        satstate['CIM_Freertos_uptime'].append(CIM_Freertos_uptime)

        satstate['CIM_ADC_I-PS-3V3-FPGA'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_I-PS-3V3-FPGA']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_I-PS-3V3-FPGA']['PARAM_4'].iloc[0])))
        satstate['CIM_ADC_V-PS-3V3-CM1'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-CM1']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-CM1']['PARAM_4'].iloc[0])))
        satstate['CIM_ADC_V-PS-3V3-CM2'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-CM2']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-CM2']['PARAM_4'].iloc[0])))
        satstate['CIM_ADC_V-PS-12V-CM1'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-12V-CM1']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-12V-CM1']['PARAM_4'].iloc[0])))
        satstate['CIM_ADC_V-PS-12V-CM2'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-12V-CM2']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-12V-CM2']['PARAM_4'].iloc[0])))
        satstate['CIM_ADC_I-PS-12V-CM1'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_I-PS-12V-CM1']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_I-PS-12V-CM1']['PARAM_2'].iloc[0])))
        satstate['CIM_ADC_I-PS-12V-CM2'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_I-PS-12V-CM2']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_I-PS-12V-CM2']['PARAM_2'].iloc[0])))
        satstate['CIM_ADC_V-PS-3V3-FPGA'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-FPGA']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-FPGA']['PARAM_4'].iloc[0])))
        satstate['CIM_ADC_V-PS-3V3-SDC'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-SDC']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-SDC']['PARAM_4'].iloc[0])))
        satstate['CIM_ADC_V-PS-3V3-FRTC'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-FRTC']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-FRTC']['PARAM_4'].iloc[0])))
        satstate['CIM_ADC_V-PS-3V3-SPIFL'].append(random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-SPIFL']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-SPIFL']['PARAM_4'].iloc[0])))
        satstate['CIM_CPU_Temp'].append(random.randint(int(df[df['ITEM'] == 'CIM_CPU_Temp']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_CPU_Temp']['PARAM_4'].iloc[0])))

        if isgpass:
            UHF_EN = 0
            SBAND_EN = 0
            AX100_V = random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-AX100']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-AX100']['PARAM_4'].iloc[0]))
            AX100_I = random.randint(int(df[df['ITEM'] == 'CIM_ADC_I-PS-3V3-AX100']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_I-PS-3V3-AX100']['PARAM_4'].iloc[0]))
            SBAND_V = random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-12V-SXCVR']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-12V-SXCVR']['PARAM_4'].iloc[0]))
            SBAND_I = random.randint(int(df[df['ITEM'] == 'CIM_ADC_I-PS-12V-SXCVR']['PARAM_5'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_I-PS-12V-SXCVR']['PARAM_6'].iloc[0]))
            SBAND_PABTemp = int(df[df['ITEM'] == 'CIM_SBAND_PABTemp']['PARAM_3'].iloc[0]) + round(random.uniform(0.0, 1.0))
            SBAND_PABTemp = np.min(np.array([SBAND_PABTemp, int(df[df['ITEM'] == 'CIM_SBAND_PABTemp']['PARAM_4'].iloc[0])]))
            SBAND_BBTemp = int(df[df['ITEM'] == 'CIM_SBAND_BBTemp']['PARAM_3'].iloc[0]) + round(random.uniform(0.0, 1.0))
            SBAND_BBTemp = np.min(np.array([SBAND_BBTemp, int(df[df['ITEM'] == 'CIM_SBAND_BBTemp']['PARAM_4'].iloc[0])]))
        else:
            UHF_EN = 1
            SBAND_EN = 1
            AX100_V = random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-AX100']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-3V3-AX100']['PARAM_2'].iloc[0]))
            AX100_I = random.randint(int(df[df['ITEM'] == 'CIM_ADC_I-PS-3V3-AX100']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_I-PS-3V3-AX100']['PARAM_2'].iloc[0]))
            SBAND_V = random.randint(int(df[df['ITEM'] == 'CIM_ADC_V-PS-12V-SXCVR']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_V-PS-12V-SXCVR']['PARAM_4'].iloc[0]))
            SBAND_I = random.randint(int(df[df['ITEM'] == 'CIM_ADC_I-PS-12V-SXCVR']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'CIM_ADC_I-PS-12V-SXCVR']['PARAM_4'].iloc[0]))
            SBAND_PABTemp = SBAND_PABTemp - round(random.uniform(0.0, 1.5))
            SBAND_PABTemp = np.max(np.array([SBAND_PABTemp, int(df[df['ITEM'] == 'CIM_SBAND_PABTemp']['PARAM_2'].iloc[0])]))
            SBAND_BBTemp = SBAND_BBTemp - round(random.uniform(0.0, 1.5))
            SBAND_BBTemp = np.max(np.array([SBAND_BBTemp, int(df[df['ITEM'] == 'CIM_SBAND_BBTemp']['PARAM_2'].iloc[0])]))

        satstate['CIM_UHF_PwrEN_N'].append(UHF_EN)
        satstate['CIM_ADC_I-PS-3V3-AX100'].append(AX100_I)
        satstate['CIM_ADC_V-PS-3V3-AX100'].append(AX100_V)

        satstate['CIM_ADC_I-PS-12V-SXCVR'].append(SBAND_I)
        satstate['CIM_ADC_V-PS-12V-SXCVR'].append(SBAND_V)
        satstate['CIM_SBAND_PABTemp'].append(SBAND_PABTemp)
        satstate['CIM_SBAND_BBTemp'].append(SBAND_BBTemp)
        satstate['CIM_SBAND_Pwr_En_N'].append(SBAND_EN)

        ADCS_5Vbuck = random.randint(EPS_buck_min, EPS_buck_max) / 100
        ADCS_3V3buck = random.randint(EPS_buck_min, EPS_buck_max) / 100
        ADCS_DSP1 = TMSV * random.randint(TMSI_opmin, TMSI_opmax)
        ADCS_DSP2 = TMSV * random.randint(TMSI_idlemin, TMSI_idlemax)
        ADCS_DSP_Power = ADCS_DSP1 + ADCS_DSP2
        IMU_Power = satstate['ADC_IMUA Voltage'][-1] * satstate['ADC_IMUA Current'][-1] + satstate['ADC_IMUB Voltage'][-1] * IMUB_Current
        MT_Power = satstate['ADC_MT X Voltage'][-1] * satstate['ADC_MT X Current'][-1] + satstate['ADC_MT Y Voltage'][-1] * satstate['ADC_MT Y Current'][-1] + satstate['ADC_MT Z Voltage'][-1] * satstate['ADC_MT Z Current'][-1]
        RW_Power = satstate['ADC_RW X Voltage'][-1] * satstate['ADC_RW X Current'][-1] + satstate['ADC_RW Y Voltage'][-1] * satstate['ADC_RW Y Current'][-1] + satstate['ADC_RW Z Voltage'][-1] * satstate['ADC_RW Z Current'][-1]
        MGM_Power = satstate['ADC_MGMA Voltage'][-1] * satstate['ADC_MGMA Current'][-1]
        ADCS_Power = ADCS_DSP_Power / ADCS_3V3buck + IMU_Power / ADCS_3V3buck + MT_Power / ADCS_5Vbuck + RW_Power + MGM_Power
        satstate['EPS_PCDM_V-PS-12V-ADCS'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-ADCS']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-ADCS']['PARAM_4'].iloc[0])))
        satstate['EPS_PCDM_I-PS-12V-ADCS'].append(int(ADCS_Power / satstate['EPS_PCDM_V-PS-12V-ADCS'][-1]))

        SBAND_lineloss = 1 - random.randint(EPS_lineloss_min, EPS_lineloss_max) / 100
        satstate['EPS_PCDM_V-PS-12V-S-BAND'].append(int(SBAND_V / SBAND_lineloss))
        satstate['EPS_PCDM_I-PS-12V-S-BAND'].append(int(SBAND_I / SBAND_lineloss))
        SBAND_Power = satstate['EPS_PCDM_V-PS-12V-S-BAND'][-1] * satstate['EPS_PCDM_I-PS-12V-S-BAND'][-1]
        UHF_3V3buck = random.randint(EPS_buck_min, EPS_buck_max) / 100
        UHF_Power = AX100_V * AX100_I / UHF_3V3buck
        satstate['EPS_PCDM_V-PS-12V-UHF'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-UHF']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-UHF']['PARAM_4'].iloc[0])))
        satstate['EPS_PCDM_I-PS-12V-UHF'].append(int(UHF_Power / satstate['EPS_PCDM_V-PS-12V-UHF'][-1]))
        CIM_3Vbuck = random.randint(EPS_buck_min, EPS_buck_max) / 100
        CIM_3V3buck = random.randint(EPS_buck_min, EPS_buck_max) / 100
        CM_Power = satstate['CIM_ADC_V-PS-12V-CM1'][-1] * satstate['CIM_ADC_I-PS-12V-CM1'][-1] + satstate['CIM_ADC_V-PS-12V-CM2'][-1] * satstate['CIM_ADC_I-PS-12V-CM2'][-1]
        CIM_Other_Power = (satstate['CIM_ADC_V-PS-3V3-FPGA'][-1] + satstate['CIM_ADC_V-PS-3V3-SDC'][-1] + satstate['CIM_ADC_V-PS-3V3-FRTC'][-1] + satstate['CIM_ADC_V-PS-3V3-SPIFL'][-1]) * CIM_Other_Current
        CIM_Power = mspV * mspI / CIM_3Vbuck + satstate['CIM_ADC_V-PS-3V3-FPGA'][-1] * satstate['CIM_ADC_I-PS-3V3-FPGA'][-1] / CIM_3V3buck + CM_Power / CIM_3V3buck + CIM_Other_Power / CIM_3V3buck
        satstate['EPS_PCDM_V-PS-12V-CIM'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-CIM']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-CIM']['PARAM_4'].iloc[0])))
        satstate['EPS_PCDM_I-PS-12V-CIM'].append(int(CIM_Power / satstate['EPS_PCDM_V-PS-12V-CIM'][-1]))

        GNSS_3V3buck = random.randint(EPS_buck_min, EPS_buck_max) / 100
        GNSS_5Vbuck = random.randint(EPS_buck_min, EPS_buck_max) / 100
        GNSS_Power = satstate['OBC_VPS_3V3_GNSS'][-1] * satstate['OBC_IPS_3V3_GNSS'][-1] / GNSS_3V3buck + satstate['OBC_VPS_5V_GNSS_ANT'][-1] * GNSS_ANT_Current / GNSS_5Vbuck

        OBC_3V3buck = random.randint(EPS_buck_min, EPS_buck_max) / 100
        OBC_DSP1 = TMSV * random.randint(TMSI_opmin, TMSI_opmax)
        OBC_DSP2 = TMSV * random.randint(TMSI_idlemin, TMSI_idlemax)
        OBC_DSP_Power = OBC_DSP1 + OBC_DSP2
        OBC_Other_Power = (satstate['OBC_VPS_3V3_SDC1'][-1] + satstate['OBC_VPS_3V3_SDC2'][-1] + satstate['OBC_VPS_3V3_FRTC'][-1] + satstate['OBC_VPS_3V3_SPIFL'][-1]) * OBC_Other_Current
        OBC_Power = GNSS_Power + OBC_Other_Power / OBC_3V3buck + OBC_DSP_Power / OBC_3V3buck
        satstate['EPS_PCDM_V-PS-12V-OBC'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-OBC']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-OBC']['PARAM_4'].iloc[0])))
        satstate['EPS_PCDM_I-PS-12V-OBC'].append(int(OBC_Power / satstate['EPS_PCDM_V-PS-12V-OBC'][-1]))

        satstate['EPS_PCDM_V-PS-5V-TK'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_V-PS-5V-TK']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_V-PS-5V-TK']['PARAM_4'].iloc[0])))
        if isTKactivate:
            satstate['EPS_PCDM_TK-ENABLE'].append(0)
            satstate['EPS_PCDM_I-PS-5V-TK'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_I-PS-5V-TK']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_I-PS-5V-TK']['PARAM_4'].iloc[0])))
        else:
            satstate['EPS_PCDM_TK-ENABLE'].append(3)
            satstate['EPS_PCDM_I-PS-5V-TK'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_I-PS-5V-TK']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_I-PS-5V-TK']['PARAM_2'].iloc[0])))
        satstate['EPS_PCDM_V-PS-12V-THR'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-THR']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_V-PS-12V-THR']['PARAM_4'].iloc[0])))
        if isThruster:
            satstate['EPS_PCDM_I-PS-12V-THR'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_I-PS-12V-THR']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_I-PS-12V-THR']['PARAM_4'].iloc[0])))
        else:
            satstate['EPS_PCDM_I-PS-12V-THR'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_I-PS-12V-THR']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_I-PS-12V-THR']['PARAM_2'].iloc[0])))
        TK_5Vbuck = random.randint(EPS_buck_min, EPS_buck_max)
        Payload_Power = isTKactivate * satstate['EPS_PCDM_I-PS-5V-TK'][-1] * satstate['EPS_PCDM_V-PS-5V-TK'][-1] / TK_5Vbuck + isThruster * satstate['EPS_PCDM_V-PS-12V-THR'][-1] * satstate['EPS_PCDM_I-PS-12V-THR'][-1]

        bmm_time = datetime.datetime.fromtimestamp(int(starttime.timestamp() + tnum - random.randint(0, 5)))
        satstate['EPS_BMM_utc-time-toset'].append(bmm_time.strftime('%Y-%m-%dT%H:%M:%S'))
        satstate['EPS_BMM_groundpass_mode'].append(isgpass)
        bmm_session_uptime = bmm_session_uptime + dt
        bmm_freertos_session_uptime = bmm_freertos_session_uptime + dt
        bmm_mcu_total_uptime = bmm_mcu_total_uptime + dt
        if (bmm_mcu_reset):
            bmm_mcu_reset_count = bmm_mcu_reset_count + 1
            bmm_session_uptime = 0
            bmm_freertos_session_uptime = 0
        if (bmm_force_reset):
            bmm_force_reset_count = bmm_force_reset_count + 1
            bmm_session_uptime = 0
            bmm_freertos_session_uptime = 0

        bmm_force_reset = 0
        bmm_mcu_reset = 0
        satstate['EPS_BMM_MCU-RESET-COUNT'].append(bmm_mcu_reset_count)
        satstate['EPS_BMM_MCU-TOTAL-UPTIME'].append(bmm_mcu_total_uptime)
        satstate['EPS_BMM_force-reset-count'].append(bmm_force_reset_count)
        satstate['EPS_BMM_SESSION-UPTIME'].append(bmm_session_uptime)
        satstate['EPS_BMM_FREERTOS-SESSION-TIME'].append(bmm_freertos_session_uptime)

        satstate['EPS_BMM_MCU-TEMP'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_MCU-TEMP']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_MCU-TEMP']['PARAM_4'].iloc[0])))
        BMM_PCB_T_Now = BMM_PCB_T_Now + random.randint(-1000, 1000) / 1000
        BMM_PCB_T_Now = np.max(np.array([BMM_PCB_T_Now, df[df['ITEM'] == 'EPS_BMM_PCB-T1']['PARAM_1'].iloc[0]]))
        BMM_PCB_T_Now = np.min(np.array([BMM_PCB_T_Now, df[df['ITEM'] == 'EPS_BMM_PCB-T1']['PARAM_4'].iloc[0]]))
        satstate['EPS_BMM_PCB-T1'].append(BMM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_PCB-T2'].append(BMM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_PCB-T3'].append(BMM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_PCB-T4'].append(BMM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_PCB-T5'].append(BMM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_PCB-T6'].append(BMM_PCB_T_Now + random.randint(-100, 100) / 100)

        satstate['EPS_BMM_I_PS_SDC_IN'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_I_PS_SDC_IN']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_I_PS_SDC_IN']['PARAM_4'].iloc[0])))
        satstate['EPS_BMM_I_PS_5V'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_I_PS_5V']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_I_PS_5V']['PARAM_4'].iloc[0])))
        satstate['EPS_BMM_I_PS_3V3'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_I_PS_3V3']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_I_PS_3V3']['PARAM_4'].iloc[0])))
        satstate['EPS_BMM_I_PS_MCU_3V3'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_I_PS_MCU_3V3']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_I_PS_MCU_3V3']['PARAM_4'].iloc[0])))
        satstate['EPS_BMM_V_PS_SDC_IN'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_V_PS_SDC_IN']['PARAM_2'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_V_PS_SDC_IN']['PARAM_3'].iloc[0])))
        satstate['EPS_BMM_V_PS_12V'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_V_PS_12V']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_V_PS_12V']['PARAM_3'].iloc[0])))
        satstate['EPS_BMM_V_PS_5V'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_V_PS_5V']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_V_PS_5V']['PARAM_2'].iloc[0])))
        satstate['EPS_BMM_V_PS_3V3'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_V_PS_3V3']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_V_PS_3V3']['PARAM_2'].iloc[0])))
        satstate['EPS_BMM_V_PS_MCU_3V3'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_V_PS_MCU_3V3']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_V_PS_MCU_3V3']['PARAM_2'].iloc[0])))

        satstate['EPS_BMM_V_PS_OCP'].append(ocp_value)

        if (Cell_Temp <= Heater_On_Thres):
            isHeat = 1
        elif (isHeat and (Cell_Temp >= Heater_Off_Thres)):
            isHeat = 0

        if isHeat:
            satstate['EPS_BMM_I_PS_12V_HEATER'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_I_PS_12V_HEATER']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_I_PS_12V_HEATER']['PARAM_4'].iloc[0])))
        else:
            satstate['EPS_BMM_I_PS_12V_HEATER'].append(random.randint(int(df[df['ITEM'] == 'EPS_BMM_I_PS_12V_HEATER']['PARAM_1'].iloc[0]), int(df[df['ITEM'] == 'EPS_BMM_I_PS_12V_HEATER']['PARAM_2'].iloc[0])))

        BMM_3V3buck = random.randint(EPS_buck_min, EPS_buck_max)
        BMM_5Vbuck = random.randint(EPS_buck_min, EPS_buck_max)
        BMM_Power = satstate['EPS_BMM_V_PS_12V'][-1] * satstate['EPS_BMM_I_PS_12V_HEATER'][-1] + satstate['EPS_BMM_V_PS_MCU_3V3'][-1] * satstate['EPS_BMM_I_PS_MCU_3V3'][-1] / BMM_3V3buck + satstate['EPS_BMM_V_PS_SDC_IN'][-1] * satstate['EPS_BMM_I_PS_SDC_IN'][-1] + satstate['EPS_BMM_V_PS_5V'][-1] * satstate['EPS_BMM_I_PS_5V'][-1] / BMM_5Vbuck + satstate['EPS_BMM_V_PS_3V3'][-1] * satstate['EPS_BMM_I_PS_3V3'][-1] / BMM_3V3buck

        satstate['EPS_AOM_MCU_TEMP'].append(random.randint(int(df[df['ITEM'] == 'EPS_AOM_MCU_TEMP']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_AOM_MCU_TEMP']['PARAM_4'].iloc[0])))
        aom_total_uptime = aom_total_uptime + dt
        aom_session_uptime = aom_session_uptime + dt
        aom_freertos_session_uptime = aom_freertos_session_uptime + dt
        if (aom_reset):
            aom_reset_count = aom_reset_count + 1
            aom_session_uptime = 0
            aom_freertos_session_uptime = 0
        aom_reset = 0
        satstate['EPS_AOM_RESET-COUNT'].append(aom_reset_count)
        satstate['EPS_AOM_TOTAL-UPTIME'].append(aom_total_uptime)
        satstate['EPS_AOM_SESSION-UPTIME'].append(aom_session_uptime)
        satstate['EPS_AOM_FREERTOS-SESSION-TIME'].append(aom_freertos_session_uptime)

        AOM_PCB_T_Now = AOM_PCB_T_Now + random.randint(-1000, 1000) / 1000
        AOM_PCB_T_Now = np.max(np.array([AOM_PCB_T_Now, df[df['ITEM'] == 'EPS_AOM_PCB_T1']['PARAM_1'].iloc[0]]))
        AOM_PCB_T_Now = np.min(np.array([AOM_PCB_T_Now, df[df['ITEM'] == 'EPS_AOM_PCB_T1']['PARAM_4'].iloc[0]]))
        satstate['EPS_AOM_PCB_T1'].append(AOM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_PCB_T2'].append(AOM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_PCB_T3'].append(AOM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_PCB_T4'].append(AOM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_PCB_T5'].append(AOM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_PCB_T6'].append(AOM_PCB_T_Now + random.randint(-100, 100) / 100)

        if (iseclipse or (adcs_mode != 3)):
            AOM_SP_T_Now = AOM_SP_T_Now - SP_Cool_Rate
            AOM_SP_T_Now = np.max(np.array([AOM_SP_T_Now, df[df['ITEM'] == 'EPS_AOM_SP_T1']['PARAM_1'].iloc[0]]))
        elif ((iseclipse == 0) and (adcs_mode == 3)):
            AOM_SP_T_Now = AOM_SP_T_Now + SP_Heat_Rate
            AOM_SP_T_Now = np.min(np.array([AOM_SP_T_Now, df[df['ITEM'] == 'EPS_AOM_SP_T1']['PARAM_2'].iloc[0]]))
        satstate['EPS_AOM_SP_T1'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T2'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T3'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T4'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T5'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T6'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T7'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T8'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T9'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T10'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T11'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_AOM_SP_T12'].append(AOM_SP_T_Now + random.randint(-100, 100) / 100)

        satstate['EPS_AOM_I-PS-3V3-MCU'].append(random.randint(int(df[df['ITEM'] == 'EPS_AOM_I-PS-3V3-MCU']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_AOM_I-PS-3V3-MCU']['PARAM_4'].iloc[0])))
        satstate['EPS_AOM_I-PS-5V'].append(random.randint(int(df[df['ITEM'] == 'EPS_AOM_I-PS-5V']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_AOM_I-PS-5V']['PARAM_4'].iloc[0])))
        satstate['EPS_AOM_I-PS-12V'].append(random.randint(int(df[df['ITEM'] == 'EPS_AOM_I-PS-12V']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_AOM_I-PS-12V']['PARAM_4'].iloc[0])))
        satstate['EPS_AOM_V-PS-3V3-MCU'].append(random.randint(int(df[df['ITEM'] == 'EPS_AOM_V-PS-3V3-MCU']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_AOM_V-PS-3V3-MCU']['PARAM_4'].iloc[0])))
        satstate['EPS_AOM_V-PS-5V'].append(random.randint(int(df[df['ITEM'] == 'EPS_AOM_V-PS-5V']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_AOM_V-PS-5V']['PARAM_4'].iloc[0])))
        satstate['EPS_AOM_V-PS-12V'].append(random.randint(int(df[df['ITEM'] == 'EPS_AOM_V-PS-12V']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_AOM_V-PS-12V']['PARAM_4'].iloc[0])))
        AOM_3V3buck = random.randint(EPS_buck_min, EPS_buck_max)
        AOM_5Vbuck = random.randint(EPS_buck_min, EPS_buck_max)

        AOM_Power = satstate['EPS_AOM_V-PS-3V3-MCU'][-1] * satstate['EPS_AOM_I-PS-3V3-MCU'][-1] / AOM_3V3buck + satstate['EPS_AOM_V-PS-5V'][-1] * satstate['EPS_AOM_I-PS-5V'][-1] / AOM_5Vbuck + satstate['EPS_AOM_V-PS-12V'][-1] * satstate['EPS_AOM_I-PS-12V'][-1]

        satstate['EPS_PCDM_MCU_TEMP'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_MCU_TEMP']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_MCU_TEMP']['PARAM_4'].iloc[0])))
        PCDM_PCB_T_Now = PCDM_PCB_T_Now + random.randint(-1000, 1000) / 1000
        PCDM_PCB_T_Now = np.max(np.array([PCDM_PCB_T_Now, df[df['ITEM'] == 'EPS_PCDM_PCB_T1']['PARAM_1'].iloc[0]]))
        PCDM_PCB_T_Now = np.min(np.array([PCDM_PCB_T_Now, df[df['ITEM'] == 'EPS_PCDM_PCB_T1']['PARAM_4'].iloc[0]]))
        satstate['EPS_PCDM_PCB_T1'].append(PCDM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_PCDM_PCB_T2'].append(PCDM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_PCDM_PCB_T3'].append(PCDM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_PCDM_PCB_T4'].append(PCDM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_PCDM_PCB_T5'].append(PCDM_PCB_T_Now + random.randint(-100, 100) / 100)
        satstate['EPS_PCDM_PCB_T6'].append(PCDM_PCB_T_Now + random.randint(-100, 100) / 100)

        pcdm_total_uptime = pcdm_total_uptime + dt
        pcdm_session_uptime = pcdm_session_uptime + dt
        pcdm_freertos_session_uptime = pcdm_freertos_session_uptime + dt
        if (pcdm_reset):
            pcdm_reset_count = pcdm_reset_count + 1
            pcdm_session_uptime = 0
            pcdm_freertos_session_uptime = 0
        pcdm_reset = 0
        satstate['EPS_PCDM_Primary-Bus'].append(pcdm_primary_bus)
        satstate['EPS_PCM_OBC-MCU-SEL'].append(obc_mcu_select)
        satstate['EPS_PCM_ADCS-MCU-SEL'].append(adcs_mcu_select)
        satstate['EPS_PCDM_RESET-COUNT'].append(pcdm_reset_count)
        satstate['EPS_PCDM_TOTAL-UPTIME'].append(pcdm_total_uptime)
        satstate['EPS_PCDM_SESSION-UPTIME'].append(pcdm_session_uptime)
        satstate['EPS_PCDM_FREERTOS-SESSION-TIME'].append(pcdm_session_uptime)

        satstate['EPS_PCDM_I-PS-3V3'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_I-PS-3V3']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_I-PS-3V3']['PARAM_4'].iloc[0])))
        satstate['EPS_PCDM_I-PS-3V3-MCU'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_I-PS-3V3-MCU']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_I-PS-3V3-MCU']['PARAM_4'].iloc[0])))
        satstate['EPS_PCDM_V-PS-3V3'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_V-PS-3V3']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_V-PS-3V3']['PARAM_4'].iloc[0])))
        satstate['EPS_PCDM_V-PS-3V3-MCU'].append(random.randint(int(df[df['ITEM'] == 'EPS_PCDM_V-PS-3V3-MCU']['PARAM_3'].iloc[0]), int(df[df['ITEM'] == 'EPS_PCDM_V-PS-3V3-MCU']['PARAM_4'].iloc[0])))
        PCDM_3V3buck = random.randint(EPS_buck_min, EPS_buck_max)
        PCDM_Power = satstate['EPS_PCDM_V-PS-3V3'][-1] * satstate['EPS_PCDM_I-PS-3V3'][-1] / PCDM_3V3buck + satstate['EPS_PCDM_V-PS-3V3-MCU'][-1] * satstate['EPS_PCDM_I-PS-3V3-MCU'][-1] / PCDM_3V3buck

        Total_Power = PCDM_Power + AOM_Power + BMM_Power + CIM_Power + SBAND_Power + UHF_Power + OBC_Power + ADCS_Power + Payload_Power

        SP_T[0] = 0.5 * (satstate['EPS_AOM_SP_T1'][-1] + satstate['EPS_AOM_SP_T2'][-1])
        SP_T[1] = 0.5 * (satstate['EPS_AOM_SP_T3'][-1] + satstate['EPS_AOM_SP_T4'][-1])
        SP_T[2] = 0.5 * (satstate['EPS_AOM_SP_T5'][-1] + satstate['EPS_AOM_SP_T6'][-1])
        SP_T[3] = 0.5 * (satstate['EPS_AOM_SP_T7'][-1] + satstate['EPS_AOM_SP_T8'][-1])
        SP_T[4] = 0.5 * (satstate['EPS_AOM_SP_T9'][-1] + satstate['EPS_AOM_SP_T10'][-1])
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

        if ((iseclipse == 0) and (adcs_mode == 3)):
            point_accuracy = np.fabs(satstate['FSSNZ Sun Vector Z'][-1])
            Power_Gen = point_accuracy * mppt_eff * (np.sum(Pmp))
        else:
            Power_Gen = 0
            point_accuracy = 0

        eff_charge = random.randint(EPS_ChargeDis_min, EPS_ChargeDis_max) / 100
        eff_discharge = random.randint(EPS_ChargeDis_min, EPS_ChargeDis_max) / 100
        Total_Power = Total_Power / eff_discharge

        Batt_I_now, Batt_V_now, PBatt_I, PBatt_V, Batt_soc, Batt_dtemp, cell_charge_status, cell_balance_status, PV_V, PV_I, update_PV = charge_simulator(
            dt, iseclipse, Total_Power, Power_Gen, point_accuracy * mppt_eff * eff_charge, Batt_V_now, Batt_I_now, Batt_num, batt_cap,
            cell_charge_status, cell_balance_threshold, cell_balance_status, batt_soc_array, batt_v_array, Isc_v, Voc_v, Vmp_v, Imp_v,
            PV_parallel, PV_series, fix_cell_balance_guard=fix_balance)
        satstate['EPS_BMM_I_PS_BATT'].append(int(PBatt_I))
        satstate['EPS_BMM_Pack_V'].append(int(PBatt_V))
        if (iseclipse):
            SP_I = np.zeros((len(SP_T)))
            SP_V = np.zeros((len(SP_T)))
        elif (update_PV == 0):
            SP_I = Imp_v
            SP_V = Vmp_v
        elif (update_PV == 1):
            SP_I = Isc_v
            SP_V = PV_V * np.ones((len(SP_T)))
        else:
            SP_I = PV_I * np.ones((len(SP_T)))
            SP_V = PV_V * np.ones((len(SP_T)))

        satstate['EPS_AOM_V-PV-CH1'].append(int(SP_V[0] * SP_multiplier))
        satstate['EPS_AOM_V-PV-CH2'].append(int(SP_V[1] * SP_multiplier))
        satstate['EPS_AOM_V-PV-CH3'].append(int(SP_V[2] * SP_multiplier))
        satstate['EPS_AOM_V-PV-CH4'].append(int(SP_V[3] * SP_multiplier))
        satstate['EPS_AOM_V-PV-CH5'].append(int(SP_V[4] * SP_multiplier))
        satstate['EPS_AOM_I-PV-CH1'].append(int(SP_I[0]))
        satstate['EPS_AOM_I-PV-CH2'].append(int(SP_I[1]))
        satstate['EPS_AOM_I-PV-CH3'].append(int(SP_I[2]))
        satstate['EPS_AOM_I-PV-CH4'].append(int(SP_I[3]))
        satstate['EPS_AOM_I-PV-CH5'].append(int(SP_I[4]))
        AOM_V_PS_Unreg = np.mean(SP_V) * SP_multiplier + random.randint(5, 100)
        satstate['EPS_AOM_V-PS-UNREG'].append(int(AOM_V_PS_Unreg))

        Cell_Temp = Cell_Temp + np.mean(Batt_dtemp) * dt + isHeat * Heat_Rate * dt
        satstate['EPS_BMM_Cell_Temp_1'].append(Cell_Temp + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_Cell_Temp_2'].append(Cell_Temp + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_Cell_Temp_3'].append(Cell_Temp + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_Cell_Temp_4'].append(Cell_Temp + random.randint(-100, 100) / 100)
        satstate['EPS_BMM_Avg_Cell_Temp'].append(Cell_Temp)

        satstate['EPS_BMM_Cell_1_V'].append(int(Batt_V_now[0]))
        satstate['EPS_BMM_Cell_2_V'].append(int(Batt_V_now[1]))
        satstate['EPS_BMM_Cell_3_V'].append(int(Batt_V_now[2]))
        satstate['EPS_BMM_Cell_4_V'].append(int(Batt_V_now[3]))
        satstate['EPS_BMM_Cell_1_I(DoNotUse)'].append(int(Batt_I_now[0]))
        satstate['EPS_BMM_Cell_2_I(DoNotUse)'].append(int(Batt_I_now[1]))
        satstate['EPS_BMM_Cell_3_I(DoNotUse)'].append(int(Batt_I_now[2]))
        satstate['EPS_BMM_Cell_4_I(DoNotUse)'].append(int(Batt_I_now[3]))
        satstate['EPS_BMM_V_PS_BATT_IN'].append(int(np.sum(Batt_V_now)))

        PS_BMM_Unreg = np.sum(Batt_V_now) - random.randint(5, 50)
        PS_SYS = PS_BMM_Unreg - random.randint(5, 50)
        satstate['EPS_BMM_V_PS_UNREG'].append(int(PS_BMM_Unreg))
        satstate['EPS_BMM_V_PS_SYS'].append(int(PS_SYS))
        PS_PCMD_Unreg = PS_BMM_Unreg - random.randint(50, 70)
        satstate['EPS_PCDM_V-UNREG-IN'].append(int(PS_PCMD_Unreg))
        satstate['EPS_PCDM_I-UNREG-IN'].append(int(Total_Power / PS_PCMD_Unreg))

        if (np.sum(cell_balance_status) > 0):
            satstate['EPS_BMM_Cell_Bal'].append(int(np.argmax(cell_balance_status) + 1))
        else:
            satstate['EPS_BMM_Cell_Bal'].append(0)

    # ------------------------------------------------------------ cell 10 ----
    mcs_gpass_timestamp = []
    gpass_record = []
    gpass_num = 1

    gpass_start_time = []
    gpass_end_time = []
    isgpass = 0
    wasgpass = 0

    total_datasize = len(satstate['PARAMETER'])
    predict_DLsize = 0

    mcsrate = cfg["mcs"]["downlink_rate_sps"]
    for tnum in range(0, int(endtime.timestamp() - starttime.timestamp()), 1):
        timenow = datetime.datetime.fromtimestamp(int(starttime.timestamp() + tnum))

        pTEME, _vTEME = sk.sgp4(Lsat, timenow)
        pTEME = _vec3(pTEME)
        _vTEME = _vec3(_vTEME)
        qrot = sk.frametransform.qteme2itrf(timenow)
        pITRF = _vec3(qrot * pTEME)

        g2sat = pITRF - gdsn_pos
        g2satu = g2sat / np.linalg.norm(g2sat)
        if (np.dot(gdsn_unit, g2satu) >= math.cos((90 - min_elevation) * d2r)):
            isgpass = 1
            if (wasgpass == 0):
                gpass_start_time.append(timenow)
                wasgpass = 1
        else:
            if ((isgpass) and (wasgpass)):
                gpass_end_time.append(timenow)
                predict_DLsize = predict_DLsize + (gpass_end_time[-1].timestamp() - gpass_start_time[-1].timestamp()) * mcsrate
            isgpass = 0
            wasgpass = 0

        if (predict_DLsize >= total_datasize):
            break

    if len(gpass_end_time) > len(gpass_start_time):
        gpass_end_time = gpass_end_time[:len(gpass_start_time)]  # [ENV-FIX] pair up

    for i in range(0, len(gpass_end_time)):
        num_sample = int((gpass_end_time[i].timestamp() - gpass_start_time[i].timestamp()) * mcsrate)
        for j in range(1, num_sample + 1):
            mcstime = datetime.datetime.fromtimestamp(gpass_start_time[i].timestamp() + (j / 10) + random.randint(-25, 25) / 1000)
            mcstimetext = mcstime.strftime('%Y-%m-%dT%H:%M:%S.%f')
            mcs_gpass_timestamp.append(mcstimetext[0:-3])
            gpass_record.append(int(i + 1))

    gpass_array = np.array(gpass_record)
    # [ENV-FIX] notebook crashes on np.min() of an empty array when no complete
    # ground pass occurred in the window (short sims); emit all-None MCS column.
    if gpass_array.size == 0:
        shuffle_mcs_gpass_timestamp = None
    else:
        x = np.arange(np.min(gpass_array), np.max(gpass_array) + 1, 1)
        random.shuffle(x)
        idx = []
        for i in range(0, len(x)):
            idx_loc = np.where(gpass_array == x[i])[0]
            idx = np.hstack((idx, idx_loc))

        shuffle_mcs_gpass_timestamp = [None] * len(mcs_gpass_timestamp)
        for i in range(0, len(idx)):
            shuffle_mcs_gpass_timestamp[i] = mcs_gpass_timestamp[int(idx[i])]

    # [ENV-FIX] guard: if the MCS pass search could not accumulate enough
    # samples for the full dataset, pad with None instead of raising IndexError
    n_needed = len(satstate['PARAMETER'])
    if shuffle_mcs_gpass_timestamp is None:
        shuffle_mcs_gpass_timestamp = [None] * n_needed
    elif len(shuffle_mcs_gpass_timestamp) < n_needed:
        shuffle_mcs_gpass_timestamp = shuffle_mcs_gpass_timestamp + [None] * (n_needed - len(shuffle_mcs_gpass_timestamp))

    for i in range(0, n_needed):
        satstate['YYYY-mm-ddTHH:MM:SS (MCS)'].append(shuffle_mcs_gpass_timestamp[i])

    # ------------------------------------------------------------ cell 11 ----
    error_list = ['GPS_LockFail', 'GPS_ANTFail', 'GPS_Receiverfail', 'OBC_DSP_Failure',
                  'OBC_NoResponseToEPS', 'CIM_NoResponseToEPS', 'CIM_UHFfail', 'CIM_SBANDfail',
                  'CIM_SBANDOverHeat', 'CIM_Reset', 'BMM_Reset', 'IMUA_OverCurrent',
                  'IMUA_OverHeat', 'IMUB_OverHeat', 'IMUA_GyroScope_CalibrationError',
                  'Reaction_Wheel_Tripped', 'Reaction_Wheel_Saturation', 'Reaction_Wheel_NoResponse',
                  'MagneticTorquerFail', 'Magnetometer_CalibrationError', 'ADCS_Detumble',
                  'ADCS_DSP_Failure', 'PV_LowEfficiency']
    flist = []
    for i in range(0, len(satstate['PARAMETER'])):
        flist.append(False)
    for err in error_list:
        satstate[err] = flist

    # ------------------------------------------------------------ cell 12 ----
    outdir = cfg["output"]["dir"]
    if not os.path.isabs(outdir):
        outdir = os.path.join(cfg["_cfg_dir"], outdir)
    os.makedirs(outdir, exist_ok=True)
    filename = os.path.join(outdir, f'{cfg["output"]["prefix"]}_{int(_time.time())}.csv')
    out_df = pd.DataFrame.from_dict(data=satstate, orient='columns')
    out_df.to_csv(filename, header=True, index=False)
    return out_df, filename
