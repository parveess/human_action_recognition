import torch
import torch.nn as nn
from pytorchvideo.models.hub import slowfast_r50

class TwoStreamSlowFast(nn.Module):
    def __init__(self, num_classes=101):
        super(TwoStreamSlowFast, self).__init__()
        
        # Stream 1: RGB
        self.rgb_stream = slowfast_r50(pretrained=True)
        # Modify final head for UCF-101
        self.rgb_stream.blocks[-1].proj = nn.Linear(
            self.rgb_stream.blocks[-1].proj.in_features, num_classes
        )
        
        # Stream 2: Optical Flow (Uses same backbone architecture)
        self.flow_stream = slowfast_r50(pretrained=True)
        # Input to flow stream is 2 channels (x, y) instead of 3 (R, G, B)
        # We need to modify the first convolution of both slow and fast pathways
        
        # Accessing the conv1 layer for Slow and Fast pathways
        # SlowFast structure: blocks[0] is the stem
        # blocks[0].multipathway_blocks[0] is Slow pathway stem
        # blocks[0].multipathway_blocks[1] is Fast pathway stem
        
        # Slow pathway stem modification
        slow_conv1 = self.flow_stream.blocks[0].multipathway_blocks[0].conv
        self.flow_stream.blocks[0].multipathway_blocks[0].conv = nn.Conv3d(
            2, slow_conv1.out_channels,
            kernel_size=slow_conv1.kernel_size,
            stride=slow_conv1.stride,
            padding=slow_conv1.padding,
            bias=slow_conv1.bias is not None
        )
        
        # Fast pathway stem modification
        fast_conv1 = self.flow_stream.blocks[0].multipathway_blocks[1].conv
        self.flow_stream.blocks[0].multipathway_blocks[1].conv = nn.Conv3d(
            2, fast_conv1.out_channels,
            kernel_size=fast_conv1.kernel_size,
            stride=fast_conv1.stride,
            padding=fast_conv1.padding,
            bias=fast_conv1.bias is not None
        )
        
        # Modify flow head
        self.flow_stream.blocks[-1].proj = nn.Linear(
            self.flow_stream.blocks[-1].proj.in_features, num_classes
        )
        
        # Final Fusion Layer (Late Fusion)
        self.fusion_layer = nn.Linear(num_classes * 2, num_classes)

    def forward(self, rgb_input, flow_input):
        """
        Expects rgb_input: (B, 3, T, H, W)
        Expects flow_input: (B, 2, T, H, W)
        """
        # SlowFast expects a list of [slow_pathway, fast_pathway]
        # For simplicity, we create the list here or use a helper
        
        rgb_logits = self.rgb_stream(self._prepare_pathways(rgb_input))
        flow_logits = self.flow_stream(self._prepare_pathways(flow_input))
        
        # Concatenate and fuse
        combined = torch.cat((rgb_logits, flow_logits), dim=1)
        output = self.fusion_layer(combined)
        
        return output

    def _prepare_pathways(self, x):
        """
        Adjusted for SlowFast 8x8 (Slow=8, Fast=32).
        If input has 16 frames:
        Slow: repeat to 8 (e.g., sample every 2nd frame? No, 16/2=8)
        Fast: repeat to 32 (e.g., 16*2=32)
        """
        # Slow: 16 -> 8 frames (every 2nd)
        slow_pathway = x[:, :, ::2, :, :]
        # Fast: 16 -> 32 frames (repeat each frame twice)
        fast_pathway = torch.repeat_interleave(x, 2, dim=2)
        return [slow_pathway, fast_pathway]
