"""
DTD DocTamper Inference Module
Simplified for Gradio deployment on Hugging Face
"""
import os
import sys
import cv2
import torch
import jpegio
import numpy as np
import pickle
import tempfile
from PIL import Image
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
        Extract DCT coefficients from JPEG image

        Args:
            image_path: Path to JPEG image
            quality: JPEG quality for re-compression

        Returns:
            DCT coefficients and quantization table
        """
        # Load image
        im = Image.open(image_path).convert('RGB')

        # Re-compress to JPEG with specified quality
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            im_gray = im.convert("L")
            im_gray.save(tmp, "JPEG", quality=quality)
            tmp_path = tmp.name

        try:
            # Read JPEG with jpegio
            jpg = jpegio.read(tmp_path)
            dct = jpg.coef_arrays[0].copy()

            # Get quantization table
            qt = jpg.quant_tables[0]
            qt_flat = qt.flatten()[:64]  # First 64 values

            return dct, qt_flat
        finally:
            # Clean up temp file
            os.unlink(tmp_path)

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

        # DCT coefficients (clip to [0, 20])
        dct_tensor = torch.from_numpy(np.clip(np.abs(dct), 0, 20)).unsqueeze(0).unsqueeze(0).float().to(self.device)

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
