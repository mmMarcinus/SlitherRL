

# import gymnasium as gym
# import numpy as np
# import pydirectinput
# import time as time
# import cv2
# from PIL import Image

# from mss import mss
# from paddleocr import PaddleOCR
# import re

# # TODO -> PRZEPISAĆ NA TESSERACTA TAK JAK NA DOLE, POTEM ZMIENIĆ STEROWANIE DAĆ INNE OPCJE, CELOWAĆ NA ŚRODEK EKRANU

# class SlitherEnv(gym.Env):
#     def __init__(self):
#         super().__init__()

#         pydirectinput.PAUSE = 0
#         # set action space
#         self.action_space = gym.spaces.Discrete(7)
#         # set observation space
#         self.observation_space = gym.spaces.Box(low=0, high=255, shape=(84, 84, 1), dtype=np.uint8)  
#         self.input = pydirectinput
#         self.ocr_engine = PaddleOCR(
#             use_angle_cls=False,
#             lang='en',
#         )
#         self.monitor = mss().monitors[1]
#         self.gameMonitor = {"left": 300, "top": 500, "width": 84, "height": 84}
#         self.scoreMonitor = {"left": 140, "top": self.monitor["height"] - 140, "width": 190, "height": 40}
#         self.terminated_count = 0
#         self.last_score = 10
#         self.frame_counter = 0

#     def reset(self, *, seed=None, options=None): 
#         print('RESETING')
#         # click start button
#         time.sleep(1)
#         self.input.press('enter')
#         # wait 2 sec
#         time.sleep(1)
#         self.last_score = 10
#         self.frame_counter = 0

#         with mss() as scr:
#             # screen of game center
#             screen_center = np.array( scr.grab(self.gameMonitor) )
#             # grayscale
#             screen_center_grayscaled = np.dot(screen_center[:, :, :3], [0.299, 0.587, 0.114])
#             screen_center_grayscaled = screen_center_grayscaled.reshape((84, 84, 1))

#         return screen_center_grayscaled, {}

#     def step(self, action):
#         # count new observation 
#         with mss() as scr:
#             # screen of game center
#             screen_center = np.array( scr.grab(self.gameMonitor) )
#             # grayscale
#             screen_center_grayscaled = np.dot(screen_center[:, :, :3], [0.299, 0.587, 0.114])
#             screen_center_grayscaled = screen_center_grayscaled.reshape((84, 84, 1))
#             observation = screen_center_grayscaled

#             # count reward
#             # ocr
#             score = -1
#             if self.frame_counter % 10 == 0:
#                 score = self.ocr_score()
#                 print(f"OCR score: {score}")
#             else:
#                 score = self.last_score
#             self.frame_counter += 1

#             if score == -1:
#                 print("OCR FAIL ", self.terminated_count)
#                 self.terminated_count += 1
#                 terminated = False
#                 reward = 0
#                 # death (# no numbers for 4 pics)-> -50, set terminated
#                 if self.terminated_count >= 4:
#                     reward = -50
#                     terminated = True
#             else:
#                 print("OCR SUCCESS")
#                 self.terminated_count = 0
#                 terminated = False      
#                 reward = 0.5  # base reward for living

#                 if score > self.last_score:
#                     reward += (score - self.last_score + 20)  # (+20 buffer for speeding)

#             self.last_score = score # here because we do not want to update it if ocr failed

#         # truncated (was stopped artificially)
#             # check for stopping key or something simillar
#             truncated = False

#         # info (optional auxilary data, if needed)
#             info = {}

#         if action == 0:
#             self.input.moveRel(5, 0) # here not for sure
#         elif action == 1:
#             self.input.moveRel(10, 0)
#         elif action == 2:
#             self.input.moveRel(-10, 0)
#         elif action == 3:
#             self.input.moveRel(0, 10)
#         elif action == 4:
#             self.input.moveRel(0, -10)
#         elif action == 5:
#             self.input.mouseDown()
#         elif action == 6:
#             self.input.mouseUp()

#         time.sleep(0.02)
#         return observation, reward, terminated, truncated, info

#     def render(self):
#         # pass for now 
#         pass # draw environment to user

#     def preprocess_score_image(self, img):
#         img = np.array(img)
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         gray = cv2.GaussianBlur(gray, (3, 3), 0)
#         gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)

#         return Image.fromarray(gray)
    
#     def ocr_score(self) -> int:
#         with mss() as sct:
#             screenshot = sct.grab(self.scoreMonitor)
            
#             img = Image.frombytes("RGB", (screenshot.width, screenshot.height), screenshot.rgb)
#             img = self.preprocess_score_image(img)
#             img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_GRAY2BGR)

#             result = self.ocr_engine.ocr(img_bgr)

#             if not result or not result[0]['rec_texts']:
#                 return -1   

#             text = result[0]['rec_texts'][0]
#             text = re.sub(r'\D', '', text)
#             if text.isdigit():
#                 return int(text)
                
#             return -1

import gymnasium as gym
import numpy as np
import pydirectinput
import time
import cv2
from PIL import Image
import re

from mss import mss
import pytesseract

class SlitherEnv(gym.Env):
    def __init__(self):
        super().__init__()

        pydirectinput.PAUSE = 0
        self.input = pydirectinput

        self.action_space = gym.spaces.Discrete(7)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(84, 84, 1), dtype=np.uint8
        )

        self.monitor = mss().monitors[1]

        self.gameMonitor = {
            "left": 300,
            "top": 500,
            "width": 84,
            "height": 84
        }

        self.scoreMonitor = {
            "left": 140,
            "top": self.monitor["height"] - 140,
            "width": 190,
            "height": 40
        }

        self.last_score = 0
        self.frame_counter = 0
        self.terminated_count = 0

    def reset(self, *, seed=None, options=None):
        print("RESET")

        time.sleep(1)
        self.input.press("enter")
        time.sleep(1)

        self.last_score = 10
        self.frame_counter = 0
        self.terminated_count = 0

        with mss() as scr:
            frame = np.array(scr.grab(self.gameMonitor))
            obs = self._preprocess_game_frame(frame)

        return obs, {}


    def step(self, action):
        with mss() as scr:
            frame = np.array(scr.grab(self.gameMonitor))
            observation = self._preprocess_game_frame(frame)

        if self.frame_counter % 10 == 0:
            score = self.ocr_score()
            print(f"OCR score: {score}")
        else:
            score = self.last_score

        self.frame_counter += 1

        reward = 0.0
        terminated = False

        if score == -1:
            self.terminated_count += 1
            if self.terminated_count >= 4:
                reward = -50
                terminated = True
        else:
            self.terminated_count = 0
            reward = 0.5

            if score > self.last_score:
                reward += (score - self.last_score + 20)

        self.last_score = score

        truncated = False
        info = {}

        if action == 0:
            self.input.moveRel(5, 0)
        elif action == 1:
            self.input.moveRel(10, 0)
        elif action == 2:
            self.input.moveRel(-10, 0)
        elif action == 3:
            self.input.moveRel(0, 10)
        elif action == 4:
            self.input.moveRel(0, -10)
        elif action == 5:
            self.input.mouseDown()
        elif action == 6:
            self.input.mouseUp()

        time.sleep(0.02)

        return observation, reward, terminated, truncated, info
    
    def render(self):
        pass

    def _preprocess_game_frame(self, frame: np.ndarray) -> np.ndarray:
        gray = np.dot(frame[:, :, :3], [0.299, 0.587, 0.114])
        gray = gray.reshape((84, 84, 1)).astype(np.uint8)
        return gray

    def preprocess_score_image(self, img: Image.Image) -> Image.Image:
        img = np.array(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        return Image.fromarray(gray)

    def ocr_score(self) -> int:
        with mss() as sct:
            screenshot = sct.grab(self.scoreMonitor)

            img = Image.frombytes(
                "RGB",
                (screenshot.width, screenshot.height),
                screenshot.rgb
            )

            img = self.preprocess_score_image(img)

            config = (
                "--oem 3 "
                "--psm 7 "
                "-c tessedit_char_whitelist=0123456789"
            )

            text = pytesseract.image_to_string(img, config=config)
            digits = re.findall(r"\d+", text)

            if digits:
                return max(map(int, digits))

        return -1
