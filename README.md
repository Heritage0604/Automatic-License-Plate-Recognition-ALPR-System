# PlateVision AI – Automatic License Plate Recognition System

PlateVision AI is an Automatic License Plate Recognition (ALPR) system that combines deep learning and Optical Character Recognition (OCR) to detect, recognize, and record vehicle license plates from images and live video streams. Using a YOLO-based object detection model, the system locates license plates in real time and extracts the plate characters using PaddleOCR.

Each recognized license plate is automatically stored in a database along with the captured image, timestamp, confidence score, and other relevant metadata. The system is designed for applications such as smart parking, access control, traffic monitoring, gated communities, and fleet management.

---

## ✨ Features

- Real-time license plate detection
- OCR-based license plate recognition
- Live webcam, CCTV, and IP camera support
- Automatic database storage
- Timestamped vehicle records
- Captured image storage
- Duplicate plate detection
- Fast and accurate plate recognition
- Searchable vehicle database
- High-speed inference using YOLO

---

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Object Detection:** YOLO (Ultralytics)
- **OCR Engine:** PaddleOCR
- **Computer Vision:** OpenCV
- **Deep Learning:** PyTorch
- **Database:** SQLite / MySQL / PostgreSQL
- **Data Processing:** NumPy, Pandas

---

## 📂 Project Structure

```text
PlateVision-AI/
│── dataset/
│── models/
│── src/
│   ├── detect.py
│   ├── ocr.py
│   ├── database.py
│   ├── utils.py
│   └── config.py
│── captures/
│── database/
│── requirements.txt
│── README.md
└── LICENSE
```

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/PlateVision-AI.git
cd PlateVision-AI
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the detection script:

```bash
python src/detect.py
```

The system will:
1. Capture video from a webcam or camera.
2. Detect vehicle license plates using YOLO.
3. Extract plate characters using PaddleOCR.
4. Store the recognized plate number in the database.
5. Save the captured image and timestamp.
6. Display the detection results in real time.

---

## 📊 Applications

- Smart Parking Systems
- Automatic Gate Access
- Residential Estates
- University Campuses
- Corporate Offices
- Toll Booths
- Traffic Monitoring
- Fleet Management
- Law Enforcement
- Vehicle Tracking

---

## 🔮 Future Improvements

- Vehicle make and model recognition
- Vehicle color detection
- Multi-camera support
- Real-time vehicle counting
- Web dashboard for monitoring
- Cloud database integration
- API for third-party applications
- Edge AI deployment (Jetson/Raspberry Pi)
- Blacklist and whitelist functionality
- Automatic gate control integration

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork this repository, create a feature branch, and submit a pull request.

---

## 📜 License

This project is licensed under the MIT License.

---

## 👤 Author

**Heritage Adegbite**

Electrical & Electronics Engineering | Embedded Systems | Computer Vision | Edge AI