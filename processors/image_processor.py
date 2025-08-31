"""
Image Processing Module for PXRD Analysis Workflow
Handles TIF image processing, quality control, and PXRD pattern detection
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from enum import Enum

# Note: These imports would be installed via pip
# import cv2
# from PIL import Image, ImageStat
# import matplotlib.pyplot as plt
# from scipy import ndimage
# from skimage import filters, measure, morphology
# import tifffile

from config import settings


class ImageQuality(Enum):
    """Image quality levels"""
    EXCELLENT = "excellent"
    GOOD = "good" 
    ACCEPTABLE = "acceptable"
    POOR = "poor"
    UNUSABLE = "unusable"


class PatternType(Enum):
    """Types of diffraction patterns detected"""
    PXRD = "powder_xrd"
    SINGLE_CRYSTAL = "single_crystal"
    GRAZING_INCIDENCE = "grazing_incidence"
    TEXTURE = "texture"
    UNKNOWN = "unknown"
    NON_DIFFRACTION = "non_diffraction"


@dataclass
class ImageMetrics:
    """Container for image quality metrics"""
    blur_score: float
    noise_level: float
    contrast_score: float
    brightness_level: float
    sharpness_score: float
    artifact_count: int
    resolution_adequate: bool
    
    
@dataclass
class PatternAnalysis:
    """Container for pattern analysis results"""
    pattern_type: PatternType
    confidence: float
    peak_count: int
    angle_range: Tuple[float, float]
    has_background: bool
    has_labels: bool
    has_grid: bool
    intensity_range: Tuple[float, float]
    

@dataclass
class ProcessedImage:
    """Container for processed image data"""
    file_path: str
    file_hash: str
    original_format: str
    dimensions: Tuple[int, int]
    dpi: Optional[int]
    bit_depth: int
    color_mode: str
    
    # Quality assessment
    quality_level: ImageQuality
    quality_metrics: ImageMetrics
    issues: List[str]
    
    # Pattern analysis
    pattern_analysis: PatternAnalysis
    
    # Processing results
    cleaned_image: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = None
    processing_time: float = 0.0


class ImageProcessor:
    """
    Advanced image processor for PXRD patterns with quality control
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.supported_formats = settings.processing.supported_formats
        
    def process_image(self, file_path: Path) -> ProcessedImage:
        """
        Main entry point for image processing
        
        Args:
            file_path: Path to image file
            
        Returns:
            ProcessedImage with all analysis results
        """
        import time
        start_time = time.time()
        
        self.logger.info(f"Starting image processing for {file_path}")
        
        # Validate input
        if not self._validate_image_file(file_path):
            raise ValueError(f"Invalid image file: {file_path}")
        
        # Calculate file hash
        file_hash = self._calculate_file_hash(file_path)
        
        try:
            # Load image
            image_array, metadata = self._load_image(file_path)
            
            # Basic image information
            dimensions = image_array.shape[:2][::-1]  # (width, height)
            bit_depth = self._get_bit_depth(image_array)
            color_mode = self._determine_color_mode(image_array)
            
            # Quality assessment
            quality_metrics = self._assess_image_quality(image_array)
            quality_level = self._determine_quality_level(quality_metrics)
            issues = self._identify_quality_issues(quality_metrics, metadata)
            
            # Pattern analysis
            pattern_analysis = self._analyze_pattern(image_array, metadata)
            
            # Image cleaning and preprocessing
            cleaned_image, mask = self._clean_image(image_array) if quality_level != ImageQuality.UNUSABLE else (None, None)
            
            processing_time = time.time() - start_time
            
            result = ProcessedImage(
                file_path=str(file_path),
                file_hash=file_hash,
                original_format=file_path.suffix.lower(),
                dimensions=dimensions,
                dpi=metadata.get('dpi'),
                bit_depth=bit_depth,
                color_mode=color_mode,
                quality_level=quality_level,
                quality_metrics=quality_metrics,
                issues=issues,
                pattern_analysis=pattern_analysis,
                cleaned_image=cleaned_image,
                mask=mask,
                metadata=metadata,
                processing_time=processing_time
            )
            
            self.logger.info(f"Image processing completed in {processing_time:.2f}s with quality {quality_level.value}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing image {file_path}: {str(e)}")
            raise
    
    def _validate_image_file(self, file_path: Path) -> bool:
        """Validate image file before processing"""
        if not file_path.exists():
            self.logger.error(f"File not found: {file_path}")
            return False
            
        if file_path.suffix.lower() not in self.supported_formats:
            self.logger.error(f"Unsupported format: {file_path.suffix}")
            return False
            
        # Check file size
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        if file_size_mb > settings.processing.max_image_size_mb:
            self.logger.error(f"Image too large: {file_size_mb:.1f}MB")
            return False
            
        return True
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA-256 hash of file"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def _load_image(self, file_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Load image and extract metadata
        
        Returns:
            Tuple of (image_array, metadata_dict)
        """
        metadata = {}
        
        try:
            if file_path.suffix.lower() in ['.tif', '.tiff']:
                # Use tifffile for TIFF files to preserve all metadata
                # image_array = tifffile.imread(file_path)
                # with tifffile.TiffFile(file_path) as tif:
                #     metadata.update({
                #         'dpi': getattr(tif.pages[0], 'resolution', None),
                #         'compression': tif.pages[0].compression,
                #         'photometric': tif.pages[0].photometric,
                #         'software': getattr(tif.pages[0], 'software', None),
                #         'datetime': getattr(tif.pages[0], 'datetime', None),
                #     })
                
                # Mock implementation
                image_array = np.random.randint(0, 255, (1000, 1000), dtype=np.uint8)
                metadata = {'dpi': (300, 300), 'compression': 'none'}
                
            else:
                # Use PIL for other formats
                # from PIL import Image
                # pil_image = Image.open(file_path)
                # image_array = np.array(pil_image)
                # metadata.update({
                #     'dpi': pil_image.info.get('dpi'),
                #     'format': pil_image.format,
                #     'mode': pil_image.mode,
                # })
                
                # Mock implementation
                image_array = np.random.randint(0, 255, (1000, 1000), dtype=np.uint8)
                metadata = {'dpi': (300, 300), 'format': 'TIFF', 'mode': 'L'}
                
        except Exception as e:
            self.logger.error(f"Error loading image {file_path}: {e}")
            raise
        
        return image_array, metadata
    
    def _get_bit_depth(self, image_array: np.ndarray) -> int:
        """Determine bit depth of image"""
        if image_array.dtype == np.uint8:
            return 8
        elif image_array.dtype == np.uint16:
            return 16
        elif image_array.dtype == np.uint32:
            return 32
        elif image_array.dtype == np.float32:
            return 32
        elif image_array.dtype == np.float64:
            return 64
        else:
            return 8  # Default
    
    def _determine_color_mode(self, image_array: np.ndarray) -> str:
        """Determine color mode of image"""
        if len(image_array.shape) == 2:
            return "grayscale"
        elif len(image_array.shape) == 3:
            if image_array.shape[2] == 3:
                return "rgb"
            elif image_array.shape[2] == 4:
                return "rgba"
        return "unknown"
    
    def _assess_image_quality(self, image_array: np.ndarray) -> ImageMetrics:
        """
        Comprehensive image quality assessment
        
        Returns:
            ImageMetrics with quality scores
        """
        # Convert to grayscale if needed for analysis
        if len(image_array.shape) == 3:
            gray_image = np.mean(image_array, axis=2).astype(np.uint8)
        else:
            gray_image = image_array.astype(np.uint8)
        
        # Blur assessment using Laplacian variance
        blur_score = self._calculate_blur_score(gray_image)
        
        # Noise level estimation
        noise_level = self._estimate_noise_level(gray_image)
        
        # Contrast assessment
        contrast_score = self._calculate_contrast_score(gray_image)
        
        # Brightness assessment
        brightness_level = np.mean(gray_image) / 255.0
        
        # Sharpness assessment
        sharpness_score = self._calculate_sharpness_score(gray_image)
        
        # Artifact detection
        artifact_count = self._detect_artifacts(gray_image)
        
        # Resolution adequacy
        resolution_adequate = (
            image_array.shape[0] >= settings.processing.min_image_resolution[1] and
            image_array.shape[1] >= settings.processing.min_image_resolution[0]
        )
        
        return ImageMetrics(
            blur_score=blur_score,
            noise_level=noise_level,
            contrast_score=contrast_score,
            brightness_level=brightness_level,
            sharpness_score=sharpness_score,
            artifact_count=artifact_count,
            resolution_adequate=resolution_adequate
        )
    
    def _calculate_blur_score(self, image: np.ndarray) -> float:
        """Calculate blur score using Laplacian variance"""
        # laplacian = cv2.Laplacian(image, cv2.CV_64F)
        # variance = laplacian.var()
        # Mock implementation
        variance = np.random.uniform(50, 200)  # Typical range
        
        # Normalize to 0-1 scale (higher = sharper)
        # Values below threshold indicate blur
        blur_threshold = settings.processing.blur_detection_threshold
        return min(1.0, variance / blur_threshold)
    
    def _estimate_noise_level(self, image: np.ndarray) -> float:
        """Estimate noise level in image"""
        # Use standard deviation of Laplacian as noise estimate
        # laplacian = cv2.Laplacian(image, cv2.CV_64F)
        # noise_level = np.std(laplacian)
        # Mock implementation
        noise_level = np.random.uniform(10, 50)
        
        # Normalize to 0-1 scale (higher = more noisy)
        return min(1.0, noise_level / 100.0)
    
    def _calculate_contrast_score(self, image: np.ndarray) -> float:
        """Calculate contrast score"""
        # RMS contrast
        mean_intensity = np.mean(image)
        rms_contrast = np.sqrt(np.mean((image - mean_intensity) ** 2))
        
        # Normalize to 0-1 scale
        return min(1.0, rms_contrast / 127.5)
    
    def _calculate_sharpness_score(self, image: np.ndarray) -> float:
        """Calculate sharpness score using gradient magnitude"""
        # Sobel gradients
        # sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        # sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        # gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        # Mock implementation
        gradient_magnitude = np.random.uniform(20, 100, image.shape)
        
        # Mean gradient magnitude as sharpness indicator
        sharpness = np.mean(gradient_magnitude)
        return min(1.0, sharpness / 100.0)
    
    def _detect_artifacts(self, image: np.ndarray) -> int:
        """Detect various image artifacts"""
        artifacts = 0
        
        # Check for dead pixels (pure black or white clusters)
        # binary = (image == 0) | (image == 255)
        # labeled = measure.label(binary)
        # props = measure.regionprops(labeled)
        # artifacts += len([p for p in props if p.area > 10])
        
        # Check for scan lines or regular patterns
        # This would involve FFT analysis to detect periodic artifacts
        
        # Mock implementation
        artifacts = np.random.randint(0, 5)
        
        return artifacts
    
    def _determine_quality_level(self, metrics: ImageMetrics) -> ImageQuality:
        """Determine overall quality level from metrics"""
        
        # Calculate weighted quality score
        weights = {
            'blur': 0.25,
            'noise': 0.20,
            'contrast': 0.20,
            'sharpness': 0.25,
            'artifacts': 0.10
        }
        
        # Invert noise and artifacts (lower is better)
        scores = {
            'blur': metrics.blur_score,
            'noise': 1.0 - metrics.noise_level,
            'contrast': metrics.contrast_score,
            'sharpness': metrics.sharpness_score,
            'artifacts': max(0.0, 1.0 - metrics.artifact_count / 10.0)
        }
        
        weighted_score = sum(weights[k] * scores[k] for k in weights.keys())
        
        # Resolution is a hard requirement
        if not metrics.resolution_adequate:
            return ImageQuality.UNUSABLE
        
        # Determine quality level
        if weighted_score >= 0.9:
            return ImageQuality.EXCELLENT
        elif weighted_score >= 0.75:
            return ImageQuality.GOOD
        elif weighted_score >= 0.6:
            return ImageQuality.ACCEPTABLE
        elif weighted_score >= 0.4:
            return ImageQuality.POOR
        else:
            return ImageQuality.UNUSABLE
    
    def _identify_quality_issues(self, metrics: ImageMetrics, metadata: Dict[str, Any]) -> List[str]:
        """Identify specific quality issues"""
        issues = []
        
        if not metrics.resolution_adequate:
            issues.append(f"Resolution below minimum: {settings.processing.min_image_resolution}")
        
        if metrics.blur_score < 0.5:
            issues.append("Image appears blurred")
        
        if metrics.noise_level > 0.3:
            issues.append("High noise level detected")
        
        if metrics.contrast_score < 0.3:
            issues.append("Poor contrast")
        
        if metrics.brightness_level < 0.1 or metrics.brightness_level > 0.9:
            issues.append("Brightness issues (too dark or too bright)")
        
        if metrics.artifact_count > 3:
            issues.append(f"Multiple artifacts detected ({metrics.artifact_count})")
        
        # Check DPI if available
        if 'dpi' in metadata and metadata['dpi']:
            dpi = metadata['dpi'][0] if isinstance(metadata['dpi'], tuple) else metadata['dpi']
            if dpi < 150:
                issues.append(f"Low DPI: {dpi}")
        
        return issues
    
    def _analyze_pattern(self, image_array: np.ndarray, metadata: Dict[str, Any]) -> PatternAnalysis:
        """
        Analyze the diffraction pattern in the image
        
        Returns:
            PatternAnalysis with pattern characteristics
        """
        # Convert to grayscale for analysis
        if len(image_array.shape) == 3:
            gray_image = np.mean(image_array, axis=2).astype(np.uint8)
        else:
            gray_image = image_array.astype(np.uint8)
        
        # Pattern type classification
        pattern_type, confidence = self._classify_pattern_type(gray_image)
        
        # Peak detection and counting
        peak_count = self._count_diffraction_peaks(gray_image)
        
        # Angle range estimation (requires calibration)
        angle_range = self._estimate_angle_range(gray_image)
        
        # Background detection
        has_background = self._detect_background(gray_image)
        
        # Text/label detection
        has_labels = self._detect_labels(gray_image)
        
        # Grid detection
        has_grid = self._detect_grid(gray_image)
        
        # Intensity range
        intensity_range = (float(np.min(gray_image)), float(np.max(gray_image)))
        
        return PatternAnalysis(
            pattern_type=pattern_type,
            confidence=confidence,
            peak_count=peak_count,
            angle_range=angle_range,
            has_background=has_background,
            has_labels=has_labels,
            has_grid=has_grid,
            intensity_range=intensity_range
        )
    
    def _classify_pattern_type(self, image: np.ndarray) -> Tuple[PatternType, float]:
        """
        Classify the type of diffraction pattern
        
        Returns:
            Tuple of (pattern_type, confidence)
        """
        # This would use machine learning or heuristic analysis
        # For now, simple heuristics based on image characteristics
        
        # Check for radial symmetry (powder diffraction indicator)
        center_y, center_x = np.array(image.shape) // 2
        
        # Create radial profile
        y, x = np.ogrid[:image.shape[0], :image.shape[1]]
        r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        
        # Analyze intensity variation with radius
        max_r = int(np.min(image.shape) // 2)
        radial_profile = []
        
        for radius in range(1, max_r, 5):
            mask = (r >= radius - 2) & (r < radius + 2)
            if np.any(mask):
                radial_profile.append(np.mean(image[mask]))
        
        if len(radial_profile) < 10:
            return PatternType.UNKNOWN, 0.3
        
        # Calculate variation in radial profile
        radial_variation = np.std(radial_profile) / np.mean(radial_profile) if np.mean(radial_profile) > 0 else 0
        
        # Detect peaks in radial profile (characteristic of powder diffraction)
        peak_count_radial = len([i for i in range(1, len(radial_profile) - 1) 
                                if radial_profile[i] > radial_profile[i-1] and 
                                radial_profile[i] > radial_profile[i+1] and
                                radial_profile[i] > np.mean(radial_profile) * 1.1])
        
        # Classification logic
        if peak_count_radial >= 3 and radial_variation > 0.2:
            return PatternType.PXRD, 0.8
        elif peak_count_radial >= 1 and radial_variation > 0.15:
            return PatternType.PXRD, 0.6
        else:
            # Check for other patterns
            # Single crystal patterns would have spot-like features
            # This would require more sophisticated analysis
            return PatternType.UNKNOWN, 0.4
    
    def _count_diffraction_peaks(self, image: np.ndarray) -> int:
        """Count diffraction peaks in the image"""
        # Apply Gaussian blur to reduce noise
        # blurred = cv2.GaussianBlur(image, (5, 5), 0)
        blurred = image  # Mock
        
        # Find local maxima
        # This would use scipy.ndimage or skimage
        # local_maxima = peak_local_maxima(blurred, min_distance=10, threshold_abs=threshold)
        
        # Mock implementation
        peak_count = np.random.randint(5, 50)
        
        return peak_count
    
    def _estimate_angle_range(self, image: np.ndarray) -> Tuple[float, float]:
        """
        Estimate 2θ angle range covered by the image
        This requires calibration information which may not be available
        """
        # Without calibration, we can only make assumptions
        # Common PXRD ranges are 5-80° 2θ
        
        # Could analyze image dimensions and assume standard geometry
        # For now, return typical range
        return (5.0, 80.0)
    
    def _detect_background(self, image: np.ndarray) -> bool:
        """Detect if image has significant background signal"""
        # Check if there's a non-zero baseline
        min_intensity = np.min(image)
        mean_intensity = np.mean(image)
        
        # If minimum is significantly above zero, there's background
        return min_intensity > mean_intensity * 0.1
    
    def _detect_labels(self, image: np.ndarray) -> bool:
        """Detect if image contains text labels or annotations"""
        # This would use OCR or text detection algorithms
        # Look for regions with high density of small features (text-like)
        
        # Simple heuristic: check for regions with specific aspect ratios
        # that might be text
        
        # Mock implementation
        return np.random.choice([True, False], p=[0.7, 0.3])  # 70% chance of having labels
    
    def _detect_grid(self, image: np.ndarray) -> bool:
        """Detect if image has grid lines or tick marks"""
        # Look for regular line patterns
        # Use Hough transform or edge detection
        
        # Mock implementation
        return np.random.choice([True, False], p=[0.5, 0.5])
    
    def _clean_image(self, image_array: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Clean and preprocess image for analysis
        
        Returns:
            Tuple of (cleaned_image, processing_mask)
        """
        if len(image_array.shape) == 3:
            # Convert to grayscale
            cleaned = np.mean(image_array, axis=2).astype(image_array.dtype)
        else:
            cleaned = image_array.copy()
        
        # Create processing mask (areas to include in analysis)
        mask = np.ones(cleaned.shape, dtype=bool)
        
        # Remove text/label regions if detected
        # This would involve more sophisticated image processing
        
        # Noise reduction
        # cleaned = cv2.medianBlur(cleaned, 3)
        # cleaned = cv2.GaussianBlur(cleaned, (3, 3), 0)
        
        # Background correction
        # This might involve polynomial fitting or morphological operations
        
        return cleaned, mask
    
    def save_processing_result(self, result: ProcessedImage, output_dir: Path) -> Path:
        """
        Save image processing results
        
        Args:
            result: Processing result to save
            output_dir: Directory to save results
            
        Returns:
            Path to saved result file
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename based on hash
        filename = f"image_processing_{result.file_hash[:8]}.json"
        output_path = output_dir / filename
        
        # Convert to serializable format
        result_dict = {
            'file_path': result.file_path,
            'file_hash': result.file_hash,
            'original_format': result.original_format,
            'dimensions': result.dimensions,
            'dpi': result.dpi,
            'bit_depth': result.bit_depth,
            'color_mode': result.color_mode,
            'quality_level': result.quality_level.value,
            'quality_metrics': {
                'blur_score': result.quality_metrics.blur_score,
                'noise_level': result.quality_metrics.noise_level,
                'contrast_score': result.quality_metrics.contrast_score,
                'brightness_level': result.quality_metrics.brightness_level,
                'sharpness_score': result.quality_metrics.sharpness_score,
                'artifact_count': result.quality_metrics.artifact_count,
                'resolution_adequate': result.quality_metrics.resolution_adequate
            },
            'issues': result.issues,
            'pattern_analysis': {
                'pattern_type': result.pattern_analysis.pattern_type.value,
                'confidence': result.pattern_analysis.confidence,
                'peak_count': result.pattern_analysis.peak_count,
                'angle_range': result.pattern_analysis.angle_range,
                'has_background': result.pattern_analysis.has_background,
                'has_labels': result.pattern_analysis.has_labels,
                'has_grid': result.pattern_analysis.has_grid,
                'intensity_range': result.pattern_analysis.intensity_range
            },
            'metadata': result.metadata,
            'processing_time': result.processing_time
        }
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(result_dict, f, indent=2)
        
        # Save processed image arrays if they exist
        if result.cleaned_image is not None:
            image_dir = output_dir / f"processed_{result.file_hash[:8]}"
            image_dir.mkdir(exist_ok=True)
            
            # Save as TIFF to preserve data precision
            # tifffile.imwrite(image_dir / "cleaned_image.tif", result.cleaned_image)
            if result.mask is not None:
                # tifffile.imwrite(image_dir / "processing_mask.tif", result.mask.astype(np.uint8) * 255)
                pass
        
        self.logger.info(f"Image processing results saved to {output_path}")
        return output_path