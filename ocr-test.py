import time
import re
import numpy as np
import cv2
from PIL import Image
from mss import mss
import pytesseract


def preprocess_score_image(img: Image.Image) -> Image.Image:
    """
    Preprocessing pod Slither.io (bez adaptive threshold):
    - grayscale
    - blur
    - resize (2x)
    """
    img = np.array(img)

    # grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # delikatny blur (usuwa szum, NIE niszczy cyfr)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # resize x2 (bardzo pomaga OCR)
    gray = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_LINEAR
    )

    return Image.fromarray(gray)


with mss() as sct:
    monitor = sct.monitors[1]
    score_region = {
        "left": 140,
        "top": monitor["height"] - 140,
        "width": 190,
        "height": 40
    }

    frame = 0
    fail_count = 0

    while True:
        frame += 1

        # OCR co 10 klatek (jak w ENV)
        if frame % 10 != 0:
            time.sleep(0.1)
            continue

        screenshot = sct.grab(score_region)
        img = Image.frombytes(
            "RGB",
            (screenshot.width, screenshot.height),
            screenshot.rgb
        )

        img = preprocess_score_image(img)

        # ZAPIS DO DEBUGU
        img.save(f"debug_score_{frame}.png")

        # 🔑 Tesseract config – linia liczb
        config = (
            "--oem 3 "
            "--psm 7 "
            "-c tessedit_char_whitelist=0123456789"
        )

        text = pytesseract.image_to_string(img, config=config)

        digits = re.findall(r"\d+", text)

        if digits:
            score = max(map(int, digits))
            print(f"[{frame}] OCR OK → SCORE = {score}")
            fail_count = 0
        else:
            fail_count += 1
            print(f"[{frame}] OCR FAIL (fail_count={fail_count})")

        time.sleep(0.1)
