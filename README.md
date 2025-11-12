## Face Recognition Attendance System (Prototype)

A modular Python prototype for high-accuracy, real-time face recognition attendance using InsightFace (RetinaFace + ArcFace) with a laptop camera. Designed for scalability to hardware handling 60–100 students.

### Features
- Enrollment with multi-image capture per student
- RetinaFace detection + 5-point alignment
- ArcFace embeddings, cosine similarity matching
- Real-time multi-face recognition and automatic attendance logging
- SQLite storage (students, embeddings, attendance) with optional FAISS vector search
- Overlay UI with names and bounding boxes, clean shutdown

### Requirements
- Python 3.10+
- Windows/macOS/Linux with webcam

### Install
```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

First run downloads pretrained InsightFace models automatically on-demand.

### Project Structure
```
src/
  attendance.py
  enroll.py
  db.py
  config.py
  models/
    insightface_wrapper.py
  utils/
    alignment.py
sample_data/
  students_demo.txt
```

### Usage

1) Enroll students (capture multiple images per student):
```bash
python -m src.enroll --student-id S123 --name "Alice Doe" --num-samples 20
```

2) Run real-time attendance:
```bash
python -m src.attendance --similarity-threshold 0.35 --min-frames 3
```
- Press `q` to quit. Attendance is logged once per day per student by default.

### Configuration
- Modify `src/config.py` for thresholds, database path, model providers, and optional FAISS.

### Data Storage
- SQLite database created at first run (default: `data/attendance.db`).
- Tables: `students`, `embeddings`, `attendance`.

### Scalability & Hardware Notes
- Batch embedding and FAISS index (IVF/PQ) for 60–100+ students.
- Consider smaller detection backbones and reduced input sizes for embedded devices.
- Add liveness detection (e.g., Eye blink or RGB+IR) to mitigate spoofing.

### License
For educational prototype use. Verify privacy and consent policies for real deployments.
