import cv2
import face_recognition
import pickle
import time
import numpy as np
import RPi.GPIO as GPIO
import os

# ---------------- FACE DATA ----------------

print("Loading face encodings...")
with open("encodings123.pkl", "rb") as f:
    data = pickle.load(f)

# ---------------- SPEAK FUNCTION ----------------

def speak(text):
    os.system(f'espeak "{text}"')

print("Testing audio...")
speak("System ready")

# Gender mapping
GENDER = {
    "deepak": "he",
    "abhiram": "he",
    "indru": "he",
    "nandhini": "she"
}

last_spoken = ""
last_time = 0
cooldown = 5
# ---------------- ULTRASONIC SENSOR ----------------

TRIG = 23
ECHO = 24

GPIO.setmode(GPIO.BCM)
GPIO.setup(TRIG, GPIO.OUT)
GPIO.setup(ECHO, GPIO.IN)

def get_distance():

    GPIO.output(TRIG, False)
    time.sleep(0.05)

    GPIO.output(TRIG, True)
    time.sleep(0.00001)
    GPIO.output(TRIG, False)

    start_time = time.time()
    timeout = start_time

    while GPIO.input(ECHO) == 0:
        start_time = time.time()
        if start_time - timeout > 0.05:
            return None

    while GPIO.input(ECHO) == 1:
        end_time = time.time()
        if end_time - start_time > 0.05:
            return None

    duration = end_time - start_time
    distance = (duration * 34300) / 2

    return round(distance, 2)

# ---------------- OBJECT DETECTION ----------------

TARGET_OBJECTS = [
    "person","cat","dog","bicycle","chair",
    "couch","bed","dining table","tv",
    "cell phone","bottle","cup"
]

with open("coco.names","r") as f:
    classes = [line.strip() for line in f.readlines()]

net = cv2.dnn.readNet("yolov4-tiny.weights","yolov4-tiny.cfg")

layer_names = net.getLayerNames()
output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers()]
# ---------------- CAMERA ----------------

video = cv2.VideoCapture(0)
video.set(3,320)
video.set(4,240)

print("SMART SYSTEM STARTED")

# ---------------- MAIN LOOP ----------------

while True:

    ret, frame = video.read()
    if not ret:
        break

    current_time = time.time()
    distance = get_distance()

    # ---------------- FACE RECOGNITION ----------------

    small = cv2.resize(frame,(0,0),fx=0.5,fy=0.5)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, boxes)

    face_detected = False

    for encoding, box in zip(encodings, boxes):

        matches = face_recognition.compare_faces(
            data["encodings"], encoding, tolerance=0.6
        )

        name = "Unknown"
        confidence = 0

        if True in matches:

            matchedIdxs = [i for (i, b) in enumerate(matches) if b]
            counts = {}

            for i in matchedIdxs:
                person = data["names"][i]
                counts[person] = counts.get(person,0) + 1

            name = max(counts, key=counts.get)
            confidence = (counts[name] / len(matchedIdxs)) * 100

        # Scale box
        top,right,bottom,left = box
        top*=2; right*=2; bottom*=2; left*=2

        label = f"{name} ({confidence:.1f}%)"

        cv2.rectangle(frame,(left,top),(right,bottom),(0,255,0),2)
        cv2.putText(frame,label,(left,top-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

        face_detected = True

        if distance is not None:
            dist_text = f"{int(distance)} centimeters"
        else:
            dist_text = "unknown distance"

        print(f"{name} detected | {confidence:.1f}% | Distance: {distance}")

        if (name != last_spoken) or (current_time - last_time > cooldown):

            if name != "Unknown":
                pronoun = GENDER.get(name.lower(), "he")
                speak(f"{name} detected, {pronoun} is at {dist_text}")
            else:
                speak(f"Unknown person at {dist_text}")

            last_spoken = name
            last_time = current_time
# ---------------- OBJECT DETECTION ----------------

    if not face_detected:

        height, width, _ = frame.shape

        blob = cv2.dnn.blobFromImage(frame,1/255,(320,320),swapRB=True)
        net.setInput(blob)
        outs = net.forward(output_layers)

        boxes_list = []
        confidences = []
        class_ids = []

        for out in outs:
            for detection in out:

                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > 0.8:

                    label = classes[class_id]

                    if label not in TARGET_OBJECTS:
                        continue

                    center_x = int(detection[0]*width)
                    center_y = int(detection[1]*height)

                    w = int(detection[2]*width)
                    h = int(detection[3]*height)

                    x = int(center_x - w/2)
                    y = int(center_y - h/2)

                    boxes_list.append([x,y,w,h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes_list, confidences, 0.8, 0.4)

        if len(indexes) > 0:

            for i in indexes.flatten():

                x,y,w,h = boxes_list[i]
                label = classes[class_ids[i]]
                conf = confidences[i]*100

                text = f"{label} ({conf:.1f}%)"

                cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
                cv2.putText(frame,text,(x,y-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)

                if distance is not None:
                    dist_text = f"{int(distance)} centimeters"
                else:
                    dist_text = "unknown distance"

                print(f"{label} detected | {conf:.1f}% | Distance: {distance}")

                if (label != last_spoken) or (current_time - last_time > cooldown):

                    speak(f"{label} detected at {dist_text}")

                    last_spoken = label
                    last_time = current_time

    cv2.imshow("SMART VISION SYSTEM", frame)

    if cv2.waitKey(1) == 27:
        break

video.release()
GPIO.cleanup()
cv2.destroyAllWindows()
