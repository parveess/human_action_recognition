import cv2
import mediapipe as mp
import numpy as np

class PoseOverlay:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def apply_overlay(self, frame):
        """
        Detects pose and overlays skeletal keypoints on the frame.
        """
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        # Create a copy to draw on
        annotated_frame = frame.copy()
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )
        return annotated_frame

    def get_pose_sequence(self, frames):
        """
        Applies pose overlay to a sequence of frames.
        """
        annotated_frames = []
        for frame in frames:
            annotated_frames.append(self.apply_overlay(frame))
        return np.stack(annotated_frames)
