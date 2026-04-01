import cv2
import numpy as np
import torch

def calculate_farneback_flow(prev_frame, next_frame):
    """
    Calculates dense optical flow using the Farneback method.
    Args:
        prev_frame (np.ndarray): Previous frame (H, W, 3).
        next_frame (np.ndarray): Next frame (H, W, 3).
    Returns:
        np.ndarray: Optical flow (H, W, 2).
    """
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)
    
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, next_gray, None, 
        pyr_scale=0.5, levels=3, winsize=15, 
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    return flow

def flow_to_rgb(flow):
    """
    Visualizes optical flow as RGB.
    """
    h, w = flow.shape[:2]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 1] = 255
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return rgb

def get_video_flow(frames):
    """
    Calculates optical flow for a sequence of frames.
    Args:
        frames (list/np.ndarray): List of frames (T, H, W, 3).
    Returns:
        np.ndarray: Flow sequence (T-1, H, W, 2).
    """
    flows = []
    for i in range(len(frames) - 1):
        flow = calculate_farneback_flow(frames[i], frames[i+1])
        flows.append(flow)
    return np.stack(flows)
