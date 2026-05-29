@echo off
echo ============================================
echo   VPTA - Virtual Physical Therapy Assistant
echo ============================================
echo.
echo Installing requirements (first time only)...
pip install flask opencv-python mediapipe numpy --quiet
echo.
echo Starting Flask server...
echo.
echo >> Open your browser and go to:
echo >> http://localhost:5000
echo.
start "" "http://localhost:5000"
python app.py
pause
