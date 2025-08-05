import cv2
import mediapipe as mp
import numpy as np
import time
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import math

# Initialize video capture
cap = cv2.VideoCapture(0)

# MediaPipe Hands
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

# pycaw for system volume
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))
volRange = volume.GetVolumeRange()
minVol = volRange[0]
maxVol = volRange[1]
currentVol = volume.GetMasterVolumeLevel()

# FPS
pTime = 0

# Angle tracking
prevAngle = None
lastUpdateTime = 0
volumeStep = 1.0  # dB step per rotation tick

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    lmList = []
    if results.multi_hand_landmarks:
        handLms = results.multi_hand_landmarks[0]
        for id, lm in enumerate(handLms.landmark):
            h, w, c = img.shape
            cx, cy = int(lm.x * w), int(lm.y * h)
            lmList.append((id, cx, cy))

        mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

        # Index finger tip (id=8)
        x_tip, y_tip = lmList[8][1], lmList[8][2]
        # Palm center approx = wrist (id=0)
        x_center, y_center = lmList[0][1], lmList[0][2]

        # Draw visual helpers
        cv2.circle(img, (x_center, y_center), 8, (0, 255, 0), cv2.FILLED)
        cv2.circle(img, (x_tip, y_tip), 8, (0, 0, 255), cv2.FILLED)
        cv2.line(img, (x_center, y_center), (x_tip, y_tip), (255, 255, 0), 2)

        # Compute angle
        dx = x_tip - x_center
        dy = y_center - y_tip  # inverted y
        angle = math.degrees(math.atan2(dy, dx))

        if prevAngle is not None:
            angleDiff = angle - prevAngle

            # Normalize angle difference (-180 to +180)
            if angleDiff > 180:
                angleDiff -= 360
            elif angleDiff < -180:
                angleDiff += 360

            # Update volume every 0.1 sec
            now = time.time()
            if abs(angleDiff) > 5 and (now - lastUpdateTime) > 0.1:
                if angleDiff > 0:
                    # Clockwise ➡️ increase volume
                    currentVol += volumeStep
                else:
                    # Counter-clockwise ➡️ decrease volume
                    currentVol -= volumeStep

                # Clamp volume
                currentVol = max(minVol, min(maxVol, currentVol))
                volume.SetMasterVolumeLevel(currentVol, None)
                lastUpdateTime = now

        prevAngle = angle

        # Volume % for display
        volPercent = np.interp(currentVol, [minVol, maxVol], [0, 100])
        volBar = np.interp(volPercent, [0, 100], [400, 150])

        # Color by volume level
        if volPercent <= 33:
            barColor = (0, 255, 0)
        elif volPercent <= 66:
            barColor = (0, 255, 255)
        else:
            barColor = (0, 0, 255)

        # Draw volume bar
        cv2.rectangle(img, (50, 150), (85, 400), (180, 180, 180), 2)
        cv2.rectangle(img, (50, int(volBar)), (85, 400), barColor, cv2.FILLED)
        cv2.circle(img, (68, int(volBar)), 10, barColor, cv2.FILLED)
        cv2.putText(img, f'{int(volPercent)} %', (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # FPS display
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow("Index Finger Circular Gesture Volume Control", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
