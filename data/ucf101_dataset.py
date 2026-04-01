import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import random
from utils.optical_flow_farneback import calculate_farneback_flow
from utils.pose_integration import PoseOverlay

class UCF101TwoStreamDataset(Dataset):
    def __init__(self, data_root, split_file, clip_len=16, frame_rate=2, transform=None, use_pose=True):
        """
        Args:
            data_root (str): Root directory of UCF101 videos.
            split_file (str): Path to the split file (e.g., trainlist01.txt).
            clip_len (int): Number of frames in a clip.
            frame_rate (int): Sampling rate for temporal jitter.
            transform (callable, optional): Transform to be applied on a sample.
            use_pose (bool): Whether to overlay pose skeletons.
        """
        self.data_root = data_root
        self.clip_len = clip_len
        self.frame_rate = frame_rate
        self.transform = transform
        self.use_pose = use_pose
        self.pose_overlay = PoseOverlay() if use_pose else None
        
        self.video_paths, self.labels = self._load_split(split_file)
        self.class_to_idx = {cls: i for i, cls in enumerate(sorted(set(self.labels)))}
        self.labels = [self.class_to_idx[l] for l in self.labels]

    def _load_split(self, split_file):
        video_paths = []
        labels = []
        with open(split_file, 'r') as f:
            for line in f:
                path = line.strip().split(' ')[0]
                video_paths.append(os.path.join(self.data_root, path))
                labels.append(path.split('/')[0])
        return video_paths, labels

    def _get_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            # Resize to a standard size to save memory as mentioned (35% reduction goal)
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
        cap.release()
        return np.stack(frames) if frames else None

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        all_frames = self._get_frames(video_path)
        
        if all_frames is None or len(all_frames) < self.clip_len * self.frame_rate:
            # Simple handling for short videos: loop or padding (simplified for now)
            return self.__getitem__(random.randint(0, len(self) - 1))
            
        # Temporal jitter & random clip sampling
        max_start = len(all_frames) - (self.clip_len * self.frame_rate)
        start_idx = random.randint(0, max_start)
        sample_indices = np.arange(start_idx, start_idx + self.clip_len * self.frame_rate, self.frame_rate)
        
        rgb_frames = all_frames[sample_indices]
        
        # Apply pose overlay if requested (auxiliary attention signal)
        if self.use_pose:
            rgb_frames = self.pose_overlay.get_pose_sequence(rgb_frames)
            
        # Calculate Farneback Optical Flow (Second Stream)
        flow_frames = []
        for i in range(len(rgb_frames) - 1):
            flow = calculate_farneback_flow(rgb_frames[i], rgb_frames[i+1])
            flow_frames.append(flow)
        # Pad last frame's flow with zeros or duplicate to maintain length T
        flow_frames.append(np.zeros_like(flow_frames[-1]))
        flow_frames = np.stack(flow_frames)

        # Convert to Tensor (T, H, W, C) -> (C, T, H, W) for 3D CNNs
        rgb_tensor = torch.from_numpy(rgb_frames).permute(3, 0, 1, 2).float() / 255.0
        flow_tensor = torch.from_numpy(flow_frames).permute(3, 0, 1, 2).float()
        
        if self.transform:
            rgb_tensor = self.transform(rgb_tensor)
            flow_tensor = self.transform(flow_tensor)
            
        label = self.labels[idx]
        return {"rgb": rgb_tensor, "flow": flow_tensor, "label": label}
