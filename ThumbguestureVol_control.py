
import cv2
import mediapipe as mp
import numpy as np
import time
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# Initialize video capture
cap = cv2.VideoCapture(0)

# MediaPipe Hands
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

# pycaw for system volume
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))
volRange = volume.GetVolumeRange()
minVol = volRange[0]
maxVol = volRange[1]

# For FPS
pTime = 0

# Initialize volume
currentVol = volume.GetMasterVolumeLevel()

# Timing control
lastUpdateTime = 0
updateInterval = 0.2  # seconds between updates
volumeStep = 5        # step size in percent

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    lmList = []
    handDetected = False
    gestureState = "HOLD"

    if results.multi_hand_landmarks:
        handDetected = True
        handLms = results.multi_hand_landmarks[0]
        for id, lm in enumerate(handLms.landmark):
            h, w, c = img.shape
            cx, cy = int(lm.x * w), int(lm.y * h)
            lmList.append((id, cx, cy))

        mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

        # Thumb tip and MCP
        x_thumb_tip, y_thumb_tip = lmList[4][1], lmList[4][2]
        x_thumb_mcp, y_thumb_mcp = lmList[2][1], lmList[2][2]

        # Other fingers PIP and tips
        fingersUp = 0
        for tipId, pipId in zip([8, 12, 16, 20], [6, 10, 14, 18]):
            if lmList[tipId][2] < lmList[pipId][2]:
                fingersUp += 1

        # Determine gesture
        if fingersUp == 0 or fingersUp == 4:
            gestureState = "HOLD"
        else:
            if y_thumb_tip < y_thumb_mcp - 20:
                gestureState = "UP"
            elif y_thumb_tip > y_thumb_mcp + 20:
                gestureState = "DOWN"
            else:
                gestureState = "HOLD"

    now = time.time()
    if (now - lastUpdateTime) > updateInterval:
        volPercent = np.interp(currentVol, [minVol, maxVol], [0, 100])

        if gestureState == "UP":
            volPercent += volumeStep
        elif gestureState == "DOWN":
            volPercent -= volumeStep

        # Clamp between 0 and 100
        volPercent = max(0, min(100, volPercent))

        # Mute only if at 0%
        if volPercent == 0:
            volume.SetMute(1, None)
        else:
            volume.SetMute(0, None)
            currentVol = np.interp(volPercent, [0, 100], [minVol, maxVol])
            volume.SetMasterVolumeLevel(currentVol, None)

        lastUpdateTime = now

    # Convert for display
    volPercent = np.interp(currentVol, [minVol, maxVol], [0, 100])
    volBar = np.interp(volPercent, [0, 100], [400, 150])

    # Bar color
    if gestureState == "UP":
        barColor = (0, 255, 0)
    elif gestureState == "DOWN":
        barColor = (0, 0, 255)
    else:
        barColor = (180, 180, 180)

    # Draw volume bar
    cv2.rectangle(img, (50, 150), (85, 400), (180, 180, 180), 2)
    cv2.rectangle(img, (50, int(volBar)), (85, 400), barColor, cv2.FILLED)
    cv2.circle(img, (68, int(volBar)), 10, barColor, cv2.FILLED)

    # Text
    stateText = "NO HAND" if not handDetected else gestureState
    cv2.putText(img, f'{stateText}', (160, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(img, f'{int(volPercent)} %', (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow("Thumb Up/Down Volume Control", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
