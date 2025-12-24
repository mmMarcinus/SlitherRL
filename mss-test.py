from mss import mss
import numpy as np
import cv2 as cv

import time

import gymnasium as gym

TARGET_FPS = 60
FRAME_TIME = 1.0 / TARGET_FPS
next_frame_time = time.perf_counter()

def screen_record():
    global TARGET_FPS, FRAME_TIME, next_frame_time

    monitor = {"top": 40, "left": 0, "width": 800, "height": 640}
    title = "[MMS] Screen record"
    fps = 0
    sct = mss()
    
    last_time = time.time()

    while True:
        now = time.time()

        if now < next_frame_time:
            time.sleep(next_frame_time - now)
        
        next_frame_time += FRAME_TIME

        img = np.asarray(sct.grab(monitor))
        frame = img[:, :, :3]
        print(frame)


screen_record()
