import cv2
import torch
import numpy as np
import os
from models.slowfast_fusion import TwoStreamSlowFast
from utils.grad_cam_video import GradCAMVideo, apply_heatmap_to_frames
from utils.optical_flow_farneback import calculate_farneback_flow
import argparse

# Lazy import of Pose to avoid crashing if mediapipe is broken
def get_pose_overlay():
    try:
        from utils.pose_integration import PoseOverlay
        return PoseOverlay()
    except Exception as e:
        print(f"Warning: Could not initialize PoseOverlay: {e}")
        return None

def process_video(video_path, model_path, output_path="output.mp4"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 101
    clip_len = 16
    
    # Load Model
    model = TwoStreamSlowFast(num_classes=num_classes).to(device)
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"Loaded weights from {model_path}")
        except Exception as e:
            print(f"Failed to load weights: {e}. Using random head.")
    else:
        print(f"Weights not found at {model_path}. Using pre-trained backbone with random fusion head.")
    model.eval()
    
    # Initialize Pose and Grad-CAM
    pose_overlay = get_pose_overlay()
    # Target the Pool block where pathways are concatenated
    target_layer = model.rgb_stream.blocks[5]
    grad_cam = GradCAMVideo(model, target_layer)
    
    # Load Video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video {video_path}")
        return
        
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (224, 224))
        frames.append(frame)
    cap.release()
    
    if len(frames) < clip_len:
        print(f"Video too short: {len(frames)} frames. Need at least {clip_len}.")
        return
        
    # Sample a clip (Middle clip)
    start_idx = len(frames) // 2 - clip_len // 2
    rgb_frames = np.stack(frames[start_idx : start_idx + clip_len])
    
    # Stream 1: RGB + Pose Overlay (if available)
    if pose_overlay:
        try:
            rgb_with_pose = pose_overlay.get_pose_sequence(rgb_frames)
        except Exception as e:
            print(f"Pose overlay failed during processing: {e}. Using raw frames.")
            rgb_with_pose = rgb_frames
    else:
        rgb_with_pose = rgb_frames
    
    # Stream 2: Optical Flow
    flow_frames = []
    for i in range(len(rgb_frames) - 1):
        flow = calculate_farneback_flow(rgb_frames[i], rgb_frames[i+1])
        flow_frames.append(flow)
    flow_frames.append(np.zeros_like(flow_frames[-1])) # Pad last
    flow_frames = np.stack(flow_frames)
    
    # Prepare Tensors
    rgb_tensor = torch.from_numpy(rgb_with_pose).permute(3, 0, 1, 2).float().unsqueeze(0) / 255.0
    flow_tensor = torch.from_numpy(flow_frames).permute(3, 0, 1, 2).float().unsqueeze(0)
    rgb_tensor, flow_tensor = rgb_tensor.to(device), flow_tensor.to(device)
    
    # Run Inference
    print("Running inference...")
    from torch.cuda.amp import autocast
    with torch.set_grad_enabled(True): # Enable grads for Grad-CAM
        with autocast():
            heatmap = grad_cam.generate_heatmap(rgb_tensor, flow_tensor)
        
    # Apply Visualization
    print("Applying Grad-CAM heatmaps...")
    final_visualization = apply_heatmap_to_frames(rgb_with_pose, heatmap)
    
    # Save Output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 8, (224, 224))
    for frame in final_visualization:
        out.write(frame)
    out.release()
    print(f"Visualization saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default="models/best_model.pth", help="Path to model weights")
    args = parser.parse_args()
    
    process_video(args.video, args.model)
