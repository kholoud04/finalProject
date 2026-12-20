import re
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
state = st.session_state
state.setdefault("proc", None)

st.set_page_config(page_title="Video Tracking", layout="wide")
st.title("Video Tracking")
running = state.proc is not None and state.proc.poll() is None

# ---------- الإعدادات ----------
with st.sidebar:
    upload = st.file_uploader("Upload video", type=["mp4", "avi"], disabled=running)
    videos = sorted((ROOT / "datasets").glob("*.mp4"))
    chosen = st.selectbox("Or choose a video", videos,
                          format_func=lambda p: p.name, disabled=running)
    model = st.selectbox("Model", ["yolo26n_fp16.onnx", "yolo26n_fp32.onnx",
                                   "yolo26n_int8.onnx", "yolo26n.pt", "yolov8n.pt"],
                         disabled=running)
    tracker = st.selectbox("Tracker", ["botsort", "bytetrack"], disabled=running)
    conf = st.slider("Confidence", 0.0, 1.0, 0.15, disabled=running)
    iou = st.slider("IoU", 0.0, 1.0, 0.5, disabled=running)
    min_frames = st.number_input("Min frames", 1, 100, 10, disabled=running)
    roi = st.text_input("ROI: X1 Y1 X2 Y2 (optional)", disabled=running)
    line = st.text_input("Line: X1 Y1 X2 Y2 (optional)", disabled=running)
    start = st.button("Start", type="primary", disabled=running)
    stop = st.button("Stop", disabled=not running)

# ---------- Start ----------
if start:
    if upload is None and chosen is None:
        st.error("Choose a video first")
        st.stop()

    out = ROOT / "outputs" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    source = chosen
    if upload is not None:
        source = out / Path(upload.name).name
        source.write_bytes(upload.getbuffer())

    cmd = [sys.executable, "-u", "main.py", "--source", str(source),
           "--model", model, "--tracker", tracker,
           "--conf", str(conf), "--iou", str(iou),
           "--min-frames", str(min_frames),
           "--output-dir", str(out), "--save-video"]
    if roi.strip():
        cmd += ["--roi", *roi.split()]
    if line.strip():
        cmd += ["--line", *line.split()]

    cap = cv2.VideoCapture(str(source))
    state.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    state.out = out
    state.base = f"{source.stem}_{tracker}"
    with open(out / "log.txt", "w") as log_file:
        state.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log_file,
                                      stderr=subprocess.STDOUT)
    st.rerun()

# ---------- Stop ----------
if stop and running:
    state.proc.send_signal(signal.SIGINT)   # نفس Ctrl+C

# ---------- العرض المباشر ----------
@st.fragment(run_every=0.3)
def show_progress():
    if state.proc.poll() is not None:
        st.rerun()
    log = (state.out / "log.txt").read_text(errors="ignore")
    found = re.findall(r"Frame: (\d+)\s+FPS: ([\d.]+)\s+Latency: ([\d.]+)", log)
    if not found:
        st.info("Loading model...")
        return
    frame, fps, latency = found[-1]
    st.progress(min(int(frame) / max(state.total, 1), 1.0))
    a, b, c = st.columns(3)
    a.metric("Frame", f"{frame} / {state.total}")
    b.metric("FPS", fps)
    c.metric("Latency (ms)", latency)
    live = state.out / "live.jpg"
    try:
        st.image(live.read_bytes())
    except OSError:
        pass
# ---------- النتائج ----------
def show_results():
    out, base = state.out, state.base
    log = (out / "log.txt").read_text(errors="ignore")
    video = out / f"{base}.mp4"
    tracks_file = out / f"{base}.csv"
    events_file = out / f"{base}_events.csv"

    if "\nEvents:" not in log or not events_file.exists():
        if "KeyboardInterrupt" in log:
            st.warning("Stopped before processing started. Press Start to try again.")
        else:
            st.error("Processing did not complete")
            st.code(log[-2000:])
        return
    
    # تحويل الفيديو لصيغة بفهمها المتصفح
    web = out / "web.mp4"
    if not web.exists() and shutil.which("ffmpeg"):
        with st.spinner("Preparing video..."):
            subprocess.run(["ffmpeg", "-y", "-i", str(video), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(web)], capture_output=True)
    if web.exists():
        st.video(str(web))
    else:
        st.warning("Install ffmpeg to play the video here")

    summary = log[log.find("Status:"):]
    events = pd.read_csv(events_file)
    st.subheader("Summary")
    st.code(summary)
    st.subheader("Objects per class")
    st.bar_chart(events[events["event"] == "counted"]["class"].value_counts())
    st.subheader("Events")
    st.dataframe(events)

    st.subheader("Export")
    st.download_button("Summary (TXT)", summary, "summary.txt")
    st.download_button("Events (CSV)", events_file.read_bytes(), events_file.name)
    st.download_button("Tracks (CSV)", tracks_file.read_bytes(), tracks_file.name)
    st.download_button("Video (MP4)", video.read_bytes(), video.name)

if running:
    show_progress()
elif state.proc is not None:
    show_results()
else:
    st.info("Choose the settings, then press Start")




#500 300 1100 650
#700 250 700 700