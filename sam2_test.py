import os
import pickle
import numpy as np
import torch
import cv2
import shutil
from tqdm import tqdm

# --- Set up SAM 2 ---
# (Make sure you are running this from the directory containing `sam2`)
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "sam2"))

from sam2.build_sam import build_sam2_video_predictor

tapvid_pkl_path = "/mnt/f/tapvid_davis/tapvid_davis.pkl"
sam2_checkpoint = "sam2/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

print("Loading model...")
predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

# --- Load TapVid .pkl file ---
print("Loading tapvid_davis...")
with open(tapvid_pkl_path, "rb") as f:
    data = pickle.load(f)

# Example: Directory to save segmentations and temp frames
output_dir = "outputs/tapvid_segmentations"
os.makedirs(output_dir, exist_ok=True)

# Process videos
for video_name, video_data in data.items():
    
    print(f"\nProcessing video: {video_name}")
    
    frames = video_data['video']       # shape: (T, H, W, 3)
    points = video_data['points']      # shape: (N, T, 2)
    occluded = video_data['occluded']  # shape: (N, T)
    
    num_frames, H, W, _ = frames.shape
    num_objects = points.shape[0]
    
    # 1. SAM2 Video Predictor requires video frames to be present on disk as JPEGs.
    # We create a temporary directory to save the frames for the predictor.
    tmp_video_dir = f"/tmp/sam2_tapvid/{video_name}"
    os.makedirs(tmp_video_dir, exist_ok=True)
    
    print(f"Saving {num_frames} frames to {tmp_video_dir}...")
    for i, frame in enumerate(frames):
        # frames in TAP-Vid are typically RGB uint8, cv2 expects BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(tmp_video_dir, f"{i:05d}.jpg"), frame_bgr)
        
    # 2. Initialize the predictor state
    inference_state = predictor.init_state(video_path=tmp_video_dir)
    predictor.reset_state(inference_state)
    
    # 3. Add prompts for each object
    for obj_id in range(num_objects):
        obj_points = points[obj_id]       # (T, 2)
        obj_occluded = occluded[obj_id]   # (T,)
        
        # Find the first frame where the object is visible (not occluded)
        valid_frames = np.where(~obj_occluded)[0]
        if len(valid_frames) == 0:
            continue
            
        start_frame = valid_frames[0]
        point = obj_points[start_frame] # shape (2,), typically normalized (x, y)
        
        # Convert normalized [0, 1] coordinates to pixel coordinates
        pixel_x = float(point[0] * W) if point[0] <= 1.0 else float(point[0])
        pixel_y = float(point[1] * H) if point[1] <= 1.0 else float(point[1])
        
        pt = np.array([[pixel_x, pixel_y]], dtype=np.float32)
        label = np.array([1], dtype=np.int32) # 1 means positive click
        
        print(f"Adding point prompt for object {obj_id} at frame {start_frame}: ({pixel_x:.1f}, {pixel_y:.1f})")
        _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=start_frame,
            obj_id=obj_id,
            points=pt,
            labels=label,
        )
        
    # 4. Propagate mask across the entire video
    print("Propagating tracking...")
    video_segments = {}
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }
        
    # 5. Extract and save results as needed
    # For demonstration, we save the first frame's joint masks
    video_out_dir = os.path.join(output_dir, video_name)
    os.makedirs(video_out_dir, exist_ok=True)
    
    print(f"Saving masks to {video_out_dir}...")
    for frame_idx in range(num_frames):
        # Create a blank mask combining all objects
        combined_mask = np.zeros((H, W), dtype=np.uint8)
        
        if frame_idx in video_segments:
            for obj_id, mask in video_segments[frame_idx].items():
                # mask is boolean array of shape (1, H, W)
                mask_2d = mask[0].astype(bool)
                color_val = ((obj_id + 1) * 50) % 255
                if color_val == 0: color_val = 255
                combined_mask[mask_2d] = color_val
                
        # Save as PNG
        out_path = os.path.join(video_out_dir, f"mask_{frame_idx:05d}.png")
        cv2.imwrite(out_path, combined_mask)
        
    # Clean up temporary frames if you want to save space
    shutil.rmtree(tmp_video_dir)
    
    print(f"Finished {video_name}. Break to avoid processing all videos at once.")