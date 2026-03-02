import os
import pickle
import cv2

tapvid_pkl_path = "/mnt/f/tapvid_davis/tapvid_davis.pkl"
target_video = "car-roundabout"
output_dir = "/home/pranav/workspace/objtracking/car_roundabout_frames"

print(f"Loading tapvid_davis from {tapvid_pkl_path}...")
with open(tapvid_pkl_path, "rb") as f:
    data = pickle.load(f)

if target_video not in data:
    print(f"Video {target_video} not found! Available videos: {list(data.keys())[:5]}...")
else:
    print(f"Extracting frames for {target_video}...")
    video_data = data[target_video]
    frames = video_data['video']
    
    os.makedirs(output_dir, exist_ok=True)
    
    num_frames = frames.shape[0]
    for i, frame in enumerate(frames):
        # frames in TAP-Vid are typically RGB uint8, cv2 expects BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out_path = os.path.join(output_dir, f"{i:05d}.jpg")
        cv2.imwrite(out_path, frame_bgr)
        
    print(f"Saved {num_frames} frames to {output_dir}")
