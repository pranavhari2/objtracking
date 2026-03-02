import os
import glob
import torch
import matplotlib.pyplot as plt
from sam3.visualization_utils import (
    prepare_masks_for_visualization,
    visualize_formatted_frame_output,
)
from sam3.model_builder import build_sam3_video_predictor


def propagate_in_video(predictor, session_id):
    # we will just propagate from frame 0 to the end of the video
    outputs_per_frame = {}
    for response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        outputs_per_frame[response["frame_index"]] = response["outputs"]

    return outputs_per_frame

# Initialize SAM 3 Predictor
# Use only GPU 0 to avoid distributed processing issues
gpus_to_use = [0]
predictor = build_sam3_video_predictor(gpus_to_use=gpus_to_use)

# 1. Point this to the directory containing the JPEG frames for your TAP-Vid example
video_path = "/home/pranav/workspace/objtracking/car_roundabout_frames"

# 2. Load and correctly sort the JPEG frames for visualization
video_frames_for_vis = glob.glob(os.path.join(video_path, "*.jpg"))
try:
    # Integer sorting is best so that '2.jpg' comes before '11.jpg'
    video_frames_for_vis.sort(
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
    )
except ValueError:
    # Fallback to standard alphabetical sort
    video_frames_for_vis.sort()

# 3. Start the SAM 3 session on the folder of JPEGs
response = predictor.handle_request(
    request=dict(
        type="start_session",
        resource_path=video_path,
    )
)
session_id = response["session_id"]

# 4. Run the model inference using prompt_text_str
prompt_text_str = "car"        # Update this to match what you want to segment
frame_idx = 0                  # Add text prompt on frame 0

response = predictor.handle_request(
    request=dict(
        type="add_prompt",
        session_id=session_id,
        frame_index=frame_idx,
        text=prompt_text_str,
    )
)
out = response["outputs"]

# 5. Propagate through all frames of the video
def propagate_in_video(predictor, session_id):
    """Propagate the prompts through all frames"""
    outputs_per_frame = {}
    # Use handle_stream_request for propagate_in_video (it's a streaming request)
    for frame_response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        frame_idx = frame_response["frame_index"]
        outputs_per_frame[frame_idx] = frame_response["outputs"]
    return outputs_per_frame

# Get outputs for all frames
print("Propagating through video...")
outputs_per_frame = propagate_in_video(predictor, session_id)

# Reformat outputs for visualization
outputs_per_frame = prepare_masks_for_visualization(outputs_per_frame)

# 6. Visualize the outputs - reduce stride to see more frames
vis_frame_stride = 10  # Show every 10th frame instead of every 60th
plt.close("all")
for frame_idx in range(0, len(outputs_per_frame), vis_frame_stride):
    visualize_formatted_frame_output(
        frame_idx,
        video_frames_for_vis,
        outputs_list=[outputs_per_frame],
        titles=["SAM 3 Dense Tracking outputs"],
        figsize=(6, 4),
    )

print(f"Processed {len(outputs_per_frame)} frames total")
print(f"Visualized frames: {list(range(0, len(outputs_per_frame), vis_frame_stride))}")
plt.show()
