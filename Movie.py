import cv2
import numpy as np
from moviepy.editor import VideoFileClip, concatenate_videoclips, vfx

# Load video
video_path = "input.mp4"
clip = VideoFileClip(video_path)

# --- AI STYLE FILTER (cartoon-like) ---
def ai_filter(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Smooth colors
    img = cv2.bilateralFilter(img, 9, 75, 75)

    # Edge detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # Combine
    cartoon = cv2.subtract(img, edges)

    return cv2.cvtColor(cartoon, cv2.COLOR_BGR2RGB)

# Apply AI style to full video
styled_clip = clip.fl_image(ai_filter)

# --- SPLIT SCENES ---
duration = styled_clip.duration

# Example: split at middle (you can adjust)
scene1 = styled_clip.subclip(0, duration * 0.5)
scene2 = styled_clip.subclip(duration * 0.5, duration)

# --- SLEEP EFFECT SCENE ---
sleep_scene = scene1.fx(vfx.fadeout, 1)

# Add blur + warm tone
def sleep_effect(frame):
    img = cv2.GaussianBlur(frame, (15, 15), 0)
    overlay = np.full(img.shape, (255, 200, 150), dtype=np.uint8)
    img = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
    return img

sleep_scene = sleep_scene.fl_image(sleep_effect).set_duration(2)

# --- NEXT DAY TRANSITION ---
next_day_text = (clip
    .subclip(0, 2)
    .fx(vfx.fadein, 1)
    .fx(vfx.fadeout, 1)
)

# --- FINAL VIDEO ---
final_video = concatenate_videoclips([
    scene1,
    sleep_scene,
    next_day_text,
    scene2
])

# Export
final_video.write_videofile("ai_video_output.mp4", fps=24)