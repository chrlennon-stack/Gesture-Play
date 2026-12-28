
# GesturePlay
# Windows Media Controller

import ctypes
import time

# Windows virtual key codes
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3
VK_VOLUME_UP = 0xAF
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_MUTE = 0xAD

KEYEVENTF_KEYUP = 0x0002


# Simulate a media key press
def press_key(key):

    ctypes.windll.user32.keybd_event(key, 0, 0, 0)

    ctypes.windll.user32.keybd_event(
        key, 0, KEYEVENTF_KEYUP, 0
    )


def next_song():
    press_key(VK_MEDIA_NEXT_TRACK)


def previous_song():
    press_key(VK_MEDIA_PREV_TRACK)
    time.sleep(0.15)
    press_key(VK_MEDIA_PREV_TRACK)


def play_pause():
    press_key(VK_MEDIA_PLAY_PAUSE)


def volume_up():
    press_key(VK_VOLUME_UP)


def volume_down():
    press_key(VK_VOLUME_DOWN)


def mute():
    press_key(VK_VOLUME_MUTE)
