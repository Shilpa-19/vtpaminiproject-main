import serial
import math

esp32 = serial.Serial('COM3', 115200, timeout=1)

def get_imu_angle():

    try:
        data = esp32.readline().decode('utf-8').strip()

        if "Accel:" in data and "Gyro:" in data:

            parts = data.replace("Accel:", "").replace("Gyro:", "").replace("|", "").split()

            ax = int(parts[0])
            ay = int(parts[1])
            az = int(parts[2])

            angle = math.atan2(ay, az) * 180 / math.pi

            return angle

    except:
        return None

    return None