"""
DTD DocTamper Inference Module
Simplified for Gradio deployment on Hugging Face
Uses scipy DCT as alternative to jpegio (which has compilation issues)
"""
import os
import sys
import cv2
import torch
import numpy as np
import pickle
import tempfile
from PIL import Image
from scipy.fftpack import dct
from models import fix_imports  # Apply compatibility fixes
from models import patch_gelu
from models import patch_droppath
from models.dtd import seg_dtd
import torchvision.transforms as transforms

class DTDPredictor:
    def __init__(self, checkpoint_path='checkpoints/dtd_doctamper.pth', device='cpu'):
        """
        Initialize DTD model for inference

        Args:
            checkpoint_path: Path to model checkpoint
            device: Device to use ('cpu', 'cuda', or 'auto')
        """
        # Auto-detect device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = 'cuda'
            else:
                self.device = 'cpu'
        else:
            self.device = device

        print(f'Using device: {self.device}')

        # Load QT table
        with open('checkpoints/qt_table.pk', 'rb') as fpk:
            pks = pickle.load(fpk)
        self.pks = {}
        for k, v in pks.items():
            self.pks[k] = torch.LongTensor(v)

        # Image transforms
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.455, 0.406),
                               std=(0.229, 0.224, 0.225))
        ])

        # Load model
        self.model = seg_dtd('', 2, device=self.device)
        if self.device == 'cuda':
            self.model = self.model.cuda()
        self.model = self.model.to(self.device)

        # Load checkpoint
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        state_dict = ckpt['state_dict']

        # Remove 'module.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v

        self.model.load_state_dict(new_state_dict)
        self.model.eval()

        print('Model loaded successfully!')

    def extract_dct(self, image_path, quality=90):
        """
        Extract DCT coefficients using scipy (alternative to jpegio)

        Args:
            image_path: Path to image
            quality: JPEG quality (used for QT approximation)

        Returns:
            DCT coefficients and quantization table
        """
        # Load image as grayscale
        im = Image.open(image_path).convert('L')
        im_np = np.array(im).astype(np.float32)

        # Apply 2D DCT in 8x8 blocks
        h, w = im_np.shape
        h = (h // 8) * 8
        w = (w // 8) * 8
        im_np = im_np[:h, :w]

        # Compute DCT for each 8x8 block
        dct_coeffs = np.zeros_like(im_np)
        for i in range(0, h, 8):
            for j in range(0, w, 8):
                block = im_np[i:i+8, j:j+8]
                dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
                dct_coeffs[i:i+8, j:j+8] = dct_block

        # Generate standard JPEG quantization table for given quality
        qt = self.jpeg_quantization_table(quality)

        return dct_coeffs, qt

    def jpeg_quantization_table(self, quality):
        """
        Generate standard JPEG quantization table for given quality

        Args:
            quality: JPEG quality (1-100)

        Returns:
            Flattened quantization table (64 values)
        """
        # Standard JPEG luminance quantization table (quality 50)
        base_table = np.array([
            16, 11, 10, 16, 24, 40, 51, 61,
            12, 12, 14, 19, 26, 58, 60, 55,
            14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62,
            18, 22, 37, 56, 68, 109, 103, 77,
            24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101,
            72, 92, 95, 98, 112, 100, 103, 99
        ])

        # Scale based on quality
        if quality < 50:
            scale = 5000 / quality
        else:
            scale = 200 - 2 * quality

        qt = np.floor((base_table * scale + 50) / 100)
        qt = np.clip(qt, 1, 255)

        return qt.astype(int)

    @torch.no_grad()
    def predict(self, image_path, quality=90):
        """
        Predict tampering mask for input image

        Args:
            image_path: Path to input JPEG image
            quality: JPEG quality for DCT extraction

        Returns:
            Dictionary containing:
                - original: Original image (numpy array)
                - mask: Binary tampering mask (numpy array)
                - heatmap: Colorized heatmap overlay
        """
        # Load image
        im = Image.open(image_path).convert('RGB')
        im_np = np.array(im)

        # Extract DCT coefficients
        dct, qt = self.extract_dct(image_path, quality)

        # Prepare inputs
        # Image
        im_tensor = self.transform(im).unsqueeze(0).to(self.device)

        # DCT coefficients (clip to [0, 20] and convert to integer indices for embedding)
        # Shape should be [B, H, W] for embedding layer
        dct_tensor = torch.from_numpy(np.clip(np.abs(dct), 0, 20).astype(np.int64)).unsqueeze(0).long().to(self.device)

        # Quantization table
        qt_indices = []
        for val in qt:
            # Find closest match in quantization table
            if val in self.pks:
                qt_indices.append(val)
            else:
                # Find closest
                closest = min(self.pks.keys(), key=lambda x: abs(x - val))
                qt_indices.append(closest)

        qt_tensor = torch.LongTensor(qt_indices[:64]).unsqueeze(0).to(self.device)

        # Forward pass
        output = self.model(im_tensor, dct_tensor, qt_tensor)

        # Get prediction mask
        pred_mask = output.argmax(1).squeeze().cpu().numpy()

        # Create heatmap overlay
        heatmap = self.create_heatmap(im_np, pred_mask)

        return {
            'original': im_np,
            'mask': (pred_mask * 255).astype(np.uint8),
            'heatmap': heatmap
        }

    def create_heatmap(self, image, mask):
        """
        Create colorized heatmap overlay

        Args:
            image: Original image (numpy array)
            mask: Binary mask (numpy array)

        Returns:
            Heatmap overlay (numpy array)
        """
        # Create colored mask
        colored_mask = np.zeros_like(image)
        colored_mask[mask == 1] = [255, 0, 0]  # Red for tampered regions

        # Blend with original image
        alpha = 0.5
        heatmap = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)

        return heatmap
