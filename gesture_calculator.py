"""
gesture_calculator.py
Gesture-controlled calculator using Mediapipe + OpenCV.

Controls (default mapping):
- 0 fingers (fist held briefly)  -> Clear (C)
- 1-5 fingers                     -> Append digit (0-5)
- 2 fingers (index+middle) held   -> "+"
- 3 fingers (index+middle+ring)   -> "-"
- OK sign (index touching thumb)  -> "*"
- Thumb up only                   -> "/"
- "Evaluate": show 5 fingers quickly twice (or 5 fingers held 1.2s)
You can change mappings in the code.

Requires: mediapipe, opencv-python, numpy
"""

import cv2
import mediapipe as mp
import time
import math
import ast
import operator
import numpy as np

# --------------------------
# Safe eval for arithmetic
# --------------------------
# Allow only arithmetic expressions (+ - * / ** parentheses, numbers)
ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}

def safe_eval(expr: str):
    """Evaluate arithmetic expression safely using ast."""
    try:
        tree = ast.parse(expr, mode='eval')
    except Exception:
        raise ValueError("Invalid expression")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Num):  # < Py3.8
            return node.n
        if isinstance(node, ast.Constant):  # Py3.8+
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Invalid constant")
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type in ALLOWED_OPERATORS:
                return ALLOWED_OPERATORS[op_type](_eval(node.left), _eval(node.right))
            raise ValueError("Operator not allowed")
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type in ALLOWED_OPERATORS:
                return ALLOWED_OPERATORS[op_type](_eval(node.operand))
            raise ValueError("Operator not allowed")
        if isinstance(node, ast.Call):
            raise ValueError("Function calls not allowed")
        raise ValueError("Unsupported expression node")
    return _eval(tree)

# --------------------------
# Mediapipe setup
# --------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.6,
                       min_tracking_confidence=0.5)

# --------------------------
# Helper functions (gestures)
# --------------------------
FINGER_TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky

def finger_states(hand_landmarks, handedness='Right'):
    """Return list of 5 ints: 1 if finger is up, 0 if down.
       Uses simple geometric rules. Works with mirrored feed (we flip frame)."""
    lm = hand_landmarks.landmark
    states = [0]*5

    # Thumb: compare tip x with IP joint x (landmark 3)
    # Note: camera feed will be flipped horizontally, so adjust accordingly.
    if lm[FINGER_TIPS[0]].x < lm[FINGER_TIPS[0]-1].x:
        # tip is to the left of previous => likely extended (for one orientation)
        states[0] = 1
    else:
        states[0] = 0

    # Other fingers: tip y lower than pip y => finger is up (y=0 top)
    for i in range(1,5):
        tip = FINGER_TIPS[i]
        pip = tip - 2
        if lm[tip].y < lm[pip].y:
            states[i] = 1
        else:
            states[i] = 0

    return states

def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def is_ok_sign(hand_landmarks):
    """OK sign: thumb tip close to index tip and both are relatively flexed."""
    lm = hand_landmarks.landmark
    d = distance(lm[4], lm[8])
    # compare to some palm size proxy: distance between wrist(0) and middle_mcp(9)
    palm = distance(lm[0], lm[9])
    return d < 0.4 * palm

def is_thumb_up_only(states, hand_landmarks):
    """Thumb up: thumb up and other four fingers down, and thumb is pointing upward."""
    if states[0] != 1 or sum(states[1:]) != 0:
        return False
    # Ensure thumb vertical orientation: tip y < mcp y
    lm = hand_landmarks.landmark
    return lm[4].y < lm[2].y

# --------------------------
# Gesture to action state machine
# --------------------------
expression = ""
display_result = ""
last_action_time = 0
action_cooldown = 0.8  # seconds between registered gestures
hold_start = None
hold_threshold = 1.0  # seconds to interpret as hold (for clear/evaluate)

def try_register_gesture(states, landmarks):
    global expression, display_result, last_action_time, hold_start
    now = time.time()
    if now - last_action_time < action_cooldown:
        return  # prevent spam

    fingers_up = sum(states)

    # CLEAR: fist held for hold_threshold
    if fingers_up == 0:
        if hold_start is None:
            hold_start = now
        elif now - hold_start > hold_threshold:
            expression = ""
            display_result = ""
            last_action_time = now
            hold_start = None
        return
    else:
        hold_start = None

    # NUMBER: direct append of digit 0-5 when count 0..5 appears briefly
    # We accept immediate press for digits 1-5; for 0 we require fist release which we already used for clear.
    if 1 <= fingers_up <= 5:
        # Convert count to digit (0..5). We map 1->1 ... 5->5
        # To allow multi-digit numbers, the user will press digits sequentially.
        expression += str(fingers_up)
        last_action_time = now
        return

    # SPECIALS:
    # 2 fingers => plus
    if states[1] == 1 and states[2] == 1 and states[3] == 0 and states[4] == 0:
        expression += "+"
        last_action_time = now
        return

    # 3 fingers => minus
    if states[1] == 1 and states[2] == 1 and states[3] == 1 and states[4] == 0:
        expression += "-"
        last_action_time = now
        return

    # OK sign => multiply
    if is_ok_sign(landmarks):
        expression += "*"
        last_action_time = now
        return

    # Thumb up only => divide
    if is_thumb_up_only(states, landmarks):
        expression += "/"
        last_action_time = now
        return

    # Evaluate: if five fingers are shown twice quickly or five fingers held for a while
    # We'll use: show 5 fingers and hold for hold_threshold to evaluate
    if fingers_up == 5:
        # hold to evaluate
        if hold_start is None:
            hold_start = now
        elif now - hold_start > hold_threshold:
            # Evaluate
            try:
                display_result = str(safe_eval(expression)) if expression else ""
            except Exception:
                display_result = "Err"
            last_action_time = now
            hold_start = None
        return

# --------------------------
# Main loop
# --------------------------
cap = cv2.VideoCapture(0)  # change index if multiple cams
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

FONT = cv2.FONT_HERSHEY_SIMPLEX

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror feed for natural interaction
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            states = finger_states(hand)
            # visualize finger state
            cv2.putText(frame, f"Fingers:{''.join(map(str,states))}", (10,30), FONT, 0.7, (200,200,200), 2)

            # try to register gesture (with state machine + cooldown)
            try_register_gesture(states, hand)

        # Draw rectangle and text for expression/result
        cv2.rectangle(frame, (0, h-120), (w, h), (0,0,0), -1)  # background
        cv2.putText(frame, f"Expr: {expression}", (10, h-80), FONT, 1.0, (0,255,0), 2)
        cv2.putText(frame, f"Result: {display_result}", (10, h-40), FONT, 1.0, (0,255,255), 2)

        # Tips overlay
        cv2.putText(frame, "Hold fist 1s = Clear | Hold 5 fingers 1s = Eval", (10, h-100), cv2.FONT_HERSHEY_DUPLEX, 0.5, (180,180,180), 1)

        cv2.imshow("Gesture Calculator", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            expression = ""
            display_result = ""
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
