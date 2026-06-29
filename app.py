import threading
import time
import json
import cv2
import numpy as np
import pickle
from flask import Flask, Response, jsonify, render_template

class ParkingDetector:
    def __init__(self, video_path, pkl_path):
        self.video_path = video_path
        self.pkl_path = pkl_path
        
        # Load existing coordinates
        try:
            with open(self.pkl_path, "rb") as f:
                self.poslist = pickle.load(f)
        except Exception as e:
            print(f"Error loading coordinates: {e}")
            self.poslist = []
            
        self.width, self.height = 107, 48
        self.cap = cv2.VideoCapture(self.video_path)
        
        self.latest_annotated_bytes = None
        self.latest_threshold_bytes = None
        self.space_counter = 0
        self.spaces_status = []
        
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        
    def _run(self):
        frame_skip = 3  # Process every 3rd frame to increase speed
        while self.running:
            # Loop the video if it reaches the end
            if self.cap.get(cv2.CAP_PROP_POS_FRAMES) >= self.cap.get(cv2.CAP_PROP_FRAME_COUNT) - frame_skip:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                
            # Skip intermediate frames
            for _ in range(frame_skip - 1):
                self.cap.grab()
                
            success, img = self.cap.read()
            if not success:
                # Fallback: reset video reader
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.1)
                continue
                
            img_annotated = img.copy()
            
            # Preprocessing
            imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            imgBlur = cv2.GaussianBlur(imgGray, (3, 3), 1)
            imgThreshold = cv2.adaptiveThreshold(
                imgBlur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 16
            )
            imgMedian = cv2.medianBlur(imgThreshold, 5)
            kernel = np.ones((3, 3), np.uint8)
            imgDilate = cv2.dilate(imgMedian, kernel, iterations=1)
            
            space_counter = 0
            spaces_status = []
            
            # Process each space coordinate
            for i, pos in enumerate(self.poslist):
                x, y = pos
                imgCrop = imgDilate[y:y + self.height, x:x + self.width]
                count = cv2.countNonZero(imgCrop)
                
                # Check threshold (under 960 white pixels means free space)
                occupied = count >= 960
                if not occupied:
                    color = (0, 255, 0) # Green for free
                    thickness = 3
                    space_counter += 1
                else:
                    color = (0, 0, 255) # Red for occupied
                    thickness = 1
                    
                # Draw box
                cv2.rectangle(img_annotated, pos, (pos[0] + self.width, pos[1] + self.height), color, thickness)
                
                # Draw custom slot label (Clean alternative to cvzone)
                self._draw_label(img_annotated, f"#{i+1}: {count}", (x, y + self.height - 3), color)
                
                spaces_status.append({
                    'id': i + 1,
                    'occupied': occupied,
                    'pixels': count
                })
                
            # Draw overlay banner summary on the annotated output
            self._draw_header(img_annotated, f"Spaces Available: {space_counter}/{len(self.poslist)}", (30, 45), (0, 230, 0))
            
            # Encode frames to JPG
            ret_ann, jpeg_ann = cv2.imencode('.jpg', img_annotated)
            ret_thr, jpeg_thr = cv2.imencode('.jpg', imgDilate)
            
            with self.lock:
                if ret_ann:
                    self.latest_annotated_bytes = jpeg_ann.tobytes()
                if ret_thr:
                    self.latest_threshold_bytes = jpeg_thr.tobytes()
                self.space_counter = space_counter
                self.spaces_status = spaces_status
                
            # Control frame rate (approx 100fps max)
            time.sleep(0.01)
            
    def _draw_label(self, img, text, pos, color):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.4
        thickness = 1
        (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = pos
        # Draw background label rectangle
        cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + baseline), (0, 0, 0), -1)
        # Put text
        cv2.putText(img, text, (x + 2, y - 2), font, scale, color, thickness, cv2.LINE_AA)
        
    def _draw_header(self, img, text, pos, color):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.8
        thickness = 2
        (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = pos
        # Semi-transparent background overlay
        overlay = img.copy()
        cv2.rectangle(overlay, (x - 10, y - h - 10), (x + w + 10, y + baseline + 10), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        # Put white text or custom color text
        cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
        
    def get_frame_bytes(self, mode):
        with self.lock:
            if mode == "threshold":
                return self.latest_threshold_bytes
            return self.latest_annotated_bytes
            
    def get_status(self):
        with self.lock:
            return {
                'total': len(self.poslist),
                'available': self.space_counter,
                'occupied': len(self.poslist) - self.space_counter,
                'slots': self.spaces_status
            }

app = Flask(__name__)
detector = ParkingDetector("carPark.mp4", "CarParkPos.pkl")

@app.route('/')
def index():
    return render_template('index.html')

def gen_video(mode):
    while True:
        frame_bytes = detector.get_frame_bytes(mode)
        if frame_bytes is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
        time.sleep(0.01)

@app.route('/video_feed/<mode>')
def video_feed(mode):
    if mode not in ["annotated", "threshold"]:
        mode = "annotated"
    return Response(gen_video(mode), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stream_status')
def stream_status():
    def event_stream():
        last_status = None
        while True:
            status = detector.get_status()
            if status != last_status:
                yield f"data: {json.dumps(status)}\n\n"
                last_status = status
            time.sleep(0.2)
    return Response(event_stream(), mimetype="text/event-stream")

if __name__ == '__main__':
    # Running on port 5000
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
