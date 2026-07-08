# Driver-Student-Guardian

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)
![dlib](https://img.shields.io/badge/dlib-Facial%20Landmarks-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

Driver-Student-Guardian is a real-time computer vision application designed to detect drowsiness and loss of attention in both drivers and students. Using facial landmark detection and Eye Aspect Ratio (EAR) analysis, the system continuously monitors eye activity and immediately issues alerts when prolonged eye closure is detected.

The project is intended for educational, research, and safety applications and provides a foundation for future integration with embedded systems and vehicle safety hardware.

---

## Features

- Real-time webcam monitoring
- Face detection
- Facial landmark detection
- Eye Aspect Ratio (EAR) based fatigue detection
- Adjustable detection sensitivity
- Audible warning alarm
- External USB camera support
- Live FPS display
- Keyboard shortcuts
- Multi-threaded alarm handling
- Hardware integration hooks
- Lightweight and easy to customize

---

## Applications

### Driver Safety

- Detects driver drowsiness
- Provides immediate audible alerts
- Designed for future steering and braking integration
- Supports external dashboard cameras

### Student Productivity

- Detects sleep during long study sessions
- Alerts students when attention decreases
- Suitable for online learning environments
- Helps maintain focus during extended work sessions

---

## Detection Method

The system calculates the Eye Aspect Ratio (EAR) using facial landmarks.

If the EAR remains below a configurable threshold for several consecutive frames, the user is considered drowsy and the alarm is activated.

---

## Hardware Integration

The application is designed to support future embedded hardware integration.

Possible extensions include:

- Steering control
- Soft braking systems
- Seat vibration motors
- Raspberry Pi
- Arduino
- ESP32
- GPIO control
- Serial communication
- Vehicle safety systems

Callback locations are prepared inside:

- `_enter_sleep()`
- `_exit_sleep()`

---

## Technologies Used

- Python
- OpenCV
- dlib
- NumPy
- SciPy
- imutils
- Threading
- Computer Vision

---

## Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Driver-Student-Guardian.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run

```bash
python s.py
```

---

## Keyboard Controls

| Key | Action |
|------|--------|
| Q | Quit |
| R | Reset |
| + | Increase sensitivity |
| - | Decrease sensitivity |
| Space | Test alarm |

---

## Project Structure

```
Driver-Student-Guardian/
│
├── s.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── screenshots/
└── assets/
```

---

## Future Improvements

- Deep learning eye-state classification
- Yawning detection
- Head pose estimation
- Blink frequency analysis
- Mobile application
- Raspberry Pi deployment
- CAN Bus integration
- Automatic emergency notification
- Cloud monitoring dashboard
- Driver identification
- Attention analytics

---

## Screenshots

Place screenshots inside:

```
screenshots/
```

Suggested screenshots:

- Main interface
- Driver monitoring
- Student monitoring
- Drowsiness alert
- EAR visualization

---

## Disclaimer

This project is intended for educational and research purposes. It is not a certified medical or automotive safety device and should not be relied upon as the sole means of preventing accidents.

---

## License

This project is licensed under the MIT License.

---

## Author

**Hanif Ullah**

BS Botany (2026)

Aspiring AI Engineer

Interested in Artificial Intelligence, Computer Vision, Scientific Computing, Embedded Systems, and Open-Source Development.
