import serial

esp32 = serial.Serial('COM3', 115200)

while True:

    data = esp32.readline().decode('utf-8').strip()

    print(data)