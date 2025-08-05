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
hands = mpHands.Hands(max_num_hands=1)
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

# Volume lock state
volumeLocked = False
lockedVolume = None

# Track pinky state
pinkyPreviouslyUp = False

# Custom min volume so 0% is mute
customMinVol = -50.0  # lower dB range for better mapping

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

        # Thumb tip (id=4) and index tip (id=8)
        x1, y1 = lmList[4][1], lmList[4][2]
        x2, y2 = lmList[8][1], lmList[8][2]
        # Pinky tip (id=20)
        x_pinky, y_pinky = lmList[20][1], lmList[20][2]
        # Pinky PIP joint (id=18)
        x_pip, y_pip = lmList[18][1], lmList[18][2]

        # Draw thumb/index
        cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

        # Distance
        length = np.hypot(x2 - x1, y2 - y1)

        # Pinky up
        pinkyUp = y_pinky < y_pip

        # Toggle lock
        if pinkyUp and not pinkyPreviouslyUp:
            volumeLocked = not volumeLocked
            if volumeLocked:
                lockedVolume = volume.GetMasterVolumeLevel()

        pinkyPreviouslyUp = pinkyUp

        if volumeLocked:
            # Lock volume
            volLevel = lockedVolume
            volume.SetMasterVolumeLevel(volLevel, None)
            isMuted = False
            cv2.putText(img, "VOLUME LOCKED", (180, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        else:
            # Dynamic volume
            volLevel = np.interp(length, [30, 200], [customMinVol, maxVol])

        # Convert dB to %
        volPercent = np.interp(volLevel, [customMinVol, maxVol], [0, 100])

        # Mute if very low
        if not volumeLocked:
            if volPercent <= 5:
                volume.SetMute(True, None)
                isMuted = True
            else:
                volume.SetMute(False, None)
                volume.SetMasterVolumeLevel(volLevel, None)
                isMuted = False

        # Volume bar positions
        volBarTop = 150
        volBarBottom = 400
        volBarHeight = np.interp(volPercent, [0, 100], [volBarBottom, volBarTop])

        # Determine color
        if volPercent <= 33:
            barColor = (0, 255, 0)
        elif volPercent <= 66:
            barColor = (0, 255, 255)
        else:
            barColor = (0, 0, 255)

        # Draw bar background
        cv2.rectangle(img, (50, volBarTop), (85, volBarBottom), (180, 180, 180), 2)
        # Draw filled bar
        cv2.rectangle(img, (50, int(volBarHeight)), (85, volBarBottom), barColor, cv2.FILLED)
        # Draw circle indicator
        cv2.circle(img, (68, int(volBarHeight)), 10, barColor, cv2.FILLED)

        # Volume text
        textColor = (0, 0, 255) if isMuted else (255, 255, 255)
        if isMuted:
            cv2.putText(img, "MUTED", (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, textColor, 3)
        else:
            cv2.putText(img, f'{int(volPercent)} %', (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, textColor, 3)

    # FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow("Hand Volume Control (Mute + UI)", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
