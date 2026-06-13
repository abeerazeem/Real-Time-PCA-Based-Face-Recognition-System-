# Face Recognition Robot Eye

A real-time face recognition system built using **OpenCV**, **NumPy**, and **Eigenfaces (PCA)**. The application captures live video from a webcam, allows the user to manually select a face region, and identifies the person by comparing the captured face against previously trained family profiles.

## Features

* Real-time webcam feed
* Manual face selection using mouse drag-and-drop
* Face preprocessing (grayscale conversion and resizing)
* Eigenfaces-based face recognition
* Displays the processed face image used for recognition
* Detects known family members
* Labels unknown faces as strangers
* Simple keyboard controls for interaction

---

## Project Structure

```text
project/
│
├── face_recognition.py      # Main application
├── trained_brain.pkl        # Trained PCA model and face database
├── README.md
└── requirements.txt
```

---

## Requirements

Install the required Python packages:

```bash
pip install opencv-python numpy
```

---

## Training Data File

The application requires a pre-trained model file:

```text
trained_brain.pkl
```

This file contains:

* `W` → Eigenface projection matrix
* `mean_face` → Mean face vector
* `family_models` → Average feature vectors for each person
* `person_names` → Mapping from labels to actual names

---

## How It Works

### 1. Webcam Capture

The system continuously captures frames from the default camera:

```python
video_capture = cv2.VideoCapture(0)
```

---

### 2. User Face Selection

Press the **Spacebar** to freeze the current frame.

A selection box appears allowing the user to draw a rectangle around their face.

```python
roi = cv2.selectROI(...)
```

---

### 3. Face Preprocessing

The selected image is:

1. Converted to grayscale
2. Resized to 100 × 100 pixels
3. Flattened into a vector

```python
img_gray = cv2.cvtColor(...)
img_resized = cv2.resize(...)
img_flat = img_resized.flatten()
```

---

### 4. Eigenfaces Projection

The image is projected into the trained PCA eigenspace.

```python
live_centered = img_flat - mean_face
live_coordinates = np.dot(W.T, live_centered)
```

This converts the face image into a compact feature representation.

---

### 5. Face Recognition

The system computes the Euclidean distance between the captured face and each stored family profile.

```python
distance = np.linalg.norm(
    live_coordinates - model_profile
)
```

The profile with the smallest distance is selected as the best match.

---

### 6. Stranger Detection

If the minimum distance exceeds the threshold:

```python
7000.0
```

the face is classified as:

```text
Unknown Stranger
```

Otherwise, the corresponding family member's name is displayed.

---

## Controls

| Key                   | Action                       |
| --------------------- | ---------------------------- |
| Spacebar              | Freeze frame and select face |
| Enter                 | Confirm crop selection       |
| Spacebar (ROI window) | Confirm crop selection       |
| q                     | Quit application             |
| X Button              | Close window and exit        |

---

## Example Output

### Known Person

```text
Processing face...
Result: Match Found! Name: Ahmed (Distance: 4231.75)
```

### Unknown Person

```text
Processing face...
Result: Unknown Stranger (Distance: 8124.33)
```

---

## Recognition Pipeline

```text
Webcam Frame
      │
      ▼
Manual Face Crop
      │
      ▼
Grayscale Conversion
      │
      ▼
100×100 Resize
      │
      ▼
Flatten Image
      │
      ▼
Mean Face Subtraction
      │
      ▼
PCA Projection (Eigenfaces)
      │
      ▼
Distance Comparison
      │
      ▼
Identity Prediction
```

---

## Future Improvements

* Automatic face detection using Haar Cascades
* Recognition using deep learning models
* Multiple face recognition in a single frame
* Real-time bounding boxes and labels
* Face registration interface
* Confidence score visualization
* Improved stranger detection threshold tuning

---

## Technologies Used

* Python
* OpenCV
* NumPy
* Pickle
* Principal Component Analysis (PCA)
* Eigenfaces Face Recognition

---

## Author

Developed as a computer vision and machine learning project demonstrating face recognition using the Eigenfaces algorithm and OpenCV.
