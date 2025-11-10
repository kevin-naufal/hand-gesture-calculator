# Gesture-Controlled Calculator

A simple AI-powered calculator that uses your hand signs to input numbers and mathematical operations.  
This project uses **MediaPipe** for real-time hand tracking and **OpenCV** for camera input.

---

## Features

- Detects hand gestures via your webcam  
- Converts hand signs (0–9 and operators) into calculator inputs  
- Displays live camera feed with gesture recognition overlay  
- Evaluates arithmetic expressions in real time  

---

## Technologies Used

- **Python 3.11** (MediaPipe compatibility requirement)
- **OpenCV** – camera access and display  
- **MediaPipe** – hand landmark detection  
- **NumPy** – mathematical processing  

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/gesture-calculator.git
cd gesture-calculator
```

### 2. Create and activate a virtual environment

```bash
py -3.11 -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install opencv-python mediapipe numpy
```

---

## Running the Application

After installation, run:

```bash
python main.py
```

The webcam window will open, showing live detection and calculator input visualization.

---

## How It Works

1. **MediaPipe** detects 21 hand landmarks from your webcam feed.  
2. The system interprets specific finger configurations as digits or operators.  
3. Each detected gesture updates the calculator expression in memory.  
4. When the "equals" gesture is recognized, the expression is evaluated and displayed.

---

## Example Gestures

| Gesture | Meaning |
|----------|----------|
| 1 finger up | 1 |
| 2 fingers up | 2 |
| 3 fingers up | 3 |
| Fist | 0 |
| Flat hand | Evaluate (=) |
| Rock sign | Addition (+) |
| Thumb left | Subtraction (-) |

*(Gesture mappings are customizable in `main.py`.)*

---

## Project Structure

```
gesture-calculator/
│
├── main.py              # Main script
├── requirements.txt     # Dependency list
└── README.md            # Project documentation
```

---

## Future Improvements

- GUI-based calculator display  
- Extended operator support (parentheses, exponents)  
- Audio feedback for recognized gestures  
- Improved gesture recognition using a custom-trained model  

---

## License

This project is released under the [MIT License](LICENSE).

---

## Author

**Kevin Naufal**  
Created for learning and exploration in computer vision and gesture-based interaction.