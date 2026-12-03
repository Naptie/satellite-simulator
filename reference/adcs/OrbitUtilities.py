from datetime import datetime, timezone
import math
import numpy as np

def lla_to_ecef(lat, lon, h):
    """
    lat, lon in radians
    h in meters

    Returns:
        x,y,z (meters)
    """

    a = 6378137.0
    f = 1 / 298.257223563

    e2 = f * (2 - f)

    N = a / np.sqrt(1 - e2 * np.sin(lat)**2)

    x = (N + h) * np.cos(lat) * np.cos(lon)
    y = (N + h) * np.cos(lat) * np.sin(lon)
    z = (N * (1 - e2) + h) * np.sin(lat)

    return x, y, z


class TLEGenerator:

    MU = 398600.4418      # km^3/s^2

    def __init__(
        self,
        satnum,
        epoch,
        a,
        ecc,
        inc,
        raan,
        argp,
        mean_anomaly,
        bstar=0.0,
        classification="U",
        int_designator="24001A",
        ephemeris_type=0,
        element_number=999,
        rev_number=1
    ):
        
        self.satnum = satnum
        self.epoch = epoch.astimezone(timezone.utc)

        self.a = a
        self.ecc = ecc
        self.inc = inc
        self.raan = raan
        self.argp = argp
        self.M = mean_anomaly

        self.bstar = bstar
        
        self.classification = classification
        self.int_designator = int_designator
        self.ephemeris_type = ephemeris_type
        self.element_number = element_number
        self.rev_number = rev_number if rev_number < 9999 else 9999
        
    # --------------------------------------------------------

    def mean_motion(self):
        """
        rev/day
        """
        
        n = math.sqrt(self.MU / self.a**3)

        return n * 86400 / (2 * math.pi)

    # --------------------------------------------------------

    def tle_epoch(self):
        
        year = self.epoch.year % 100

        day = self.epoch.timetuple().tm_yday

        seconds = (
            self.epoch.hour * 3600
            + self.epoch.minute * 60
            + self.epoch.second
            + self.epoch.microsecond / 1e6
        )

        frac = seconds / 86400

        return f"{year:02d}{day + frac:012.8f}"

    # --------------------------------------------------------

    def format_bstar(self):

        """
        Convert

        2.345e-5

        to

        23450-4
        """
        
        if abs(self.bstar) < 1e-20:
            return "00000-0"

        exponent = int(math.floor(math.log10(abs(self.bstar))))

        mantissa = self.bstar / (10 ** exponent)

        exponent += 1
        mantissa /= 10

        mantissa = int(round(abs(mantissa) * 1e5))
        mantissa_sign = " "
        sign = "-" if exponent < 0 else "+"

        return f"{mantissa_sign}{mantissa:05d}{sign}{abs(exponent):1d}"

    # --------------------------------------------------------

    def checksum(self, line):

        s = 0

        for c in line:
            if c.isdigit():
                s += int(c)
            elif c == "-":
                s += 1

        return str(s % 10)

    # --------------------------------------------------------

    def line1(self):

        epoch = self.tle_epoch()

        bstar = self.format_bstar()

        line = (
            f"1 "
            f"{self.satnum:05d}{self.classification} "
            f"{self.int_designator:<8} "
            f"{epoch} "
            f" .00000000 "
            f" 00000-0 "
            f"{bstar} "
            f"{self.ephemeris_type} "
            f"{self.element_number:4d}"
        )

        return line + self.checksum(line)

    # --------------------------------------------------------

    def line2(self):

        ecc = f"{self.ecc:.7f}".split(".")[1]

        mm = self.mean_motion()
        
        line = (
            f"2 "
            f"{self.satnum:05d} "
            f"{self.inc:8.4f} "
            f"{self.raan:8.4f} "
            f"{ecc} "
            f"{self.argp:8.4f} "
            f"{self.M:8.4f} "
            f"{mm:11.8f}"
            f"{self.rev_number:5d}"
        )

        return line + self.checksum(line)

    # --------------------------------------------------------

    def generate(self):
        
        return self.line1(), self.line2()
    
    
def ned_to_ecef(v_ned, lat, lon):
    """
    Convert an NED vector to ECEF.

    Parameters
    ----------
    v_ned : (3,)
        NED vector
    lat : float
        Latitude (radians)
    lon : float
        Longitude (radians)

    Returns
    -------
    v_ecef : ndarray
    """

    sLat = np.sin(lat)
    cLat = np.cos(lat)

    sLon = np.sin(lon)
    cLon = np.cos(lon)

    R = np.array([
        [-sLat*cLon, -sLon, -cLat*cLon],
        [-sLat*sLon,  cLon, -cLat*sLon],
        [ cLat,        0.0, -sLat]
    ])

    return R @ v_ned    

def GSVisibility(pStation, pSat, minElevation = 5):
    # check ground station and satellite visibility 
    pRel = pSat - pStation
    npRel = pRel/np.linalg.norm(pRel)
    
    npStation = pStation/np.linalg.norm(pStation)
    npSat = pSat/np.linalg.norm(pSat)
    
    # visible if the dot product of direction is larger than the minimum elevation angle
    visible = 0 if np.dot(npRel,npStation) < np.cos(math.radians(minElevation)) else 1    
    
    return visible

def sunoccultation(pSat,pSun,minAlt = 100, earthR = 6378.136):
    npSat = pSat/np.linalg.norm(pSat)
    npSun = pSun/np.linalg.norm(pSun)
    
    pRel = pSun-pSat
    npRel = pRel/np.linalg.norm(pRel)
    
    dotP = np.dot(npSat,npSun)
    occult = 0
    if (dotP < 0):
        ctheta = np.dot(-npSat,npRel)
        stheta = np.sin(np.arccos(ctheta))
        height = np.linalg.norm(pSat)*stheta
        if (height < (earthR+minAlt)):
            occult = 1
    
    return occult