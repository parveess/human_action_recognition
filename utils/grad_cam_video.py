import torch
import torch.nn.functional as F
import numpy as np
import cv2

class GradCAMVideo:
    """
    Grad-CAM for Video (3D CNNs).
    Adapts standard Grad-CAM for spatiotemporal feature maps (C, T, H, W).
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        # SlowFast blocks return a list of [Slow, Fast] activations
        if isinstance(output, list):
            # Upsample Slow to Fast and combine for Grad-CAM
            slow, fast = output
            slow_up = F.interpolate(slow, size=fast.shape[2:], mode='trilinear', align_corners=False)
            self.activations = torch.cat([slow_up, fast], dim=1)
        else:
            self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple. The first element contains the gradients.
        grad = grad_output[0]
        if isinstance(grad, list):
             # Handle list of gradients for [Slow, Fast]
             slow_grad, fast_grad = grad
             slow_grad_up = F.interpolate(slow_grad, size=fast_grad.shape[2:], mode='trilinear', align_corners=False)
             self.gradients = torch.cat([slow_grad_up, fast_grad], dim=1)
        else:
            self.gradients = grad

    def generate_heatmap(self, rgb_input, flow_input, target_class=None):
        self.model.eval()
        output = self.model(rgb_input, flow_input)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
            
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Global average pooling of gradients
        # Gradients shape: (B, C, T, H, W)
        weights = torch.mean(self.gradients, dim=(2, 3, 4), keepdim=True)
        
        # Weighted sum of activations
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        cam = F.relu(cam) # ReLU to keep only positive contributions
        
        # Normalization
        cam_min, cam_max = cam.min(), cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        
        return cam.detach().cpu().numpy()

def apply_heatmap_to_frames(frames, heatmap):
    """
    Args:
        frames (np.ndarray): (T, H, W, 3)
        heatmap (np.ndarray): (T, H, W) or (H, W) or (T, h, w)
    """
    T, H, W, _ = frames.shape
    
    # If heatmap is 3D (T, h, w), resize each slice
    if heatmap.ndim == 3:
        resized_heatmaps = []
        for t in range(T):
            h_slice = cv2.resize(heatmap[t], (W, H))
            resized_heatmaps.append(h_slice)
        heatmap = np.stack(resized_heatmaps)
    else:
        # If heatmap is 2D, resize once and replicate for T
        heatmap = cv2.resize(heatmap, (W, H))
        heatmap = np.repeat(heatmap[np.newaxis, ...], T, axis=0)

    overlaid_frames = []
    for t in range(T):
        h = (heatmap[t] * 255).astype(np.uint8)
        h = cv2.applyColorMap(h, cv2.COLORMAP_JET)
        # Combine original frame and heatmap
        overlaid = cv2.addWeighted(frames[t], 0.6, h, 0.4, 0)
        overlaid_frames.append(overlaid)
        
    return np.stack(overlaid_frames)
