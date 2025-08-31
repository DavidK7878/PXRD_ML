"""
Configuration management for PXRD Analysis Workflow
"""
import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from pathlib import Path
import json

# Load .env file if it exists
def load_env_file():
    """Load environment variables from .env file"""
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    # Only set if not already in environment
                    if key not in os.environ:
                        os.environ[key] = value

# Load .env file at module import
load_env_file()


@dataclass
class LLMConfig:
    """Configuration for LLM providers"""
    anthropic_api_key: str
    openai_api_key: str
    
    # Model preferences
    primary_model: str = "claude-3-sonnet-20240229"
    secondary_model: str = "gpt-4-vision-preview"
    fallback_model: str = "gpt-3.5-turbo"
    
    # Rate limiting
    max_requests_per_minute: int = 30
    max_concurrent_requests: int = 5
    
    # Cost management
    max_daily_cost: float = 100.0
    cost_tracking_enabled: bool = True


@dataclass
class ProcessingConfig:
    """Configuration for document and image processing"""
    
    # PDF processing
    max_pdf_pages: int = 100
    extract_images_from_pdf: bool = True
    ocr_confidence_threshold: float = 0.8
    
    # Image processing
    supported_formats: list = field(default_factory=lambda: ['.tif', '.tiff', '.png', '.jpg', '.jpeg'])
    min_image_resolution: tuple = (300, 300)
    max_image_size_mb: int = 50
    
    # Quality control
    artifact_detection_enabled: bool = True
    blur_detection_threshold: float = 100.0
    noise_detection_enabled: bool = True


@dataclass
class AnalysisConfig:
    """Configuration for PXRD analysis parameters"""
    
    # Peak detection
    min_peak_height: float = 0.05
    min_peak_distance: int = 5
    peak_width_range: tuple = (1, 50)
    
    # Pattern recognition
    angle_range_2theta: tuple = (5.0, 80.0)
    intensity_normalization: str = "max"  # max, area, or none
    
    # Quality thresholds
    min_data_points: int = 100
    max_noise_ratio: float = 0.3
    required_peak_count: tuple = (3, 200)


@dataclass
class ValidationConfig:
    """Configuration for human-in-the-loop validation"""
    
    # Validation thresholds
    auto_approve_confidence: float = 0.95
    require_review_confidence: float = 0.7
    reject_below_confidence: float = 0.3
    
    # Review requirements
    require_peer_review: bool = False
    max_review_time_hours: int = 24
    escalation_enabled: bool = True


@dataclass
class WorkflowConfig:
    """Main workflow configuration"""
    
    # Processing modes
    batch_processing: bool = False
    parallel_processing: bool = True
    max_workers: int = 4
    
    # Checkpoints
    save_intermediate_results: bool = True
    checkpoint_frequency: int = 10  # every N documents
    
    # Error handling
    max_retries: int = 3
    retry_delay_seconds: int = 30
    continue_on_error: bool = False


class Settings:
    """Main settings class that manages all configurations"""
    
    def __init__(self, config_file: Optional[str] = None):
        self.config_file = config_file or "config.json"
        self.base_dir = Path(__file__).parent.parent
        
        # Initialize configurations
        self.llm = LLMConfig(
            anthropic_api_key=os.getenv('ANTHROPIC_API_KEY', ''),
            openai_api_key=os.getenv('OPENAI_API_KEY', '')
        )
        self.processing = ProcessingConfig()
        self.analysis = AnalysisConfig()
        self.validation = ValidationConfig()
        self.workflow = WorkflowConfig()
        
        # Load from file if exists
        self.load_config()
    
    def load_config(self) -> None:
        """Load configuration from JSON file"""
        config_path = self.base_dir / "config" / self.config_file
        
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
                
                # Update configurations from file
                for section, values in config_data.items():
                    if hasattr(self, section):
                        config_obj = getattr(self, section)
                        for key, value in values.items():
                            if hasattr(config_obj, key):
                                setattr(config_obj, key, value)
                                
            except Exception as e:
                print(f"Warning: Could not load config file {config_path}: {e}")
    
    def save_config(self) -> None:
        """Save current configuration to JSON file"""
        config_path = self.base_dir / "config" / self.config_file
        
        config_data = {
            'llm': self._dataclass_to_dict(self.llm),
            'processing': self._dataclass_to_dict(self.processing),
            'analysis': self._dataclass_to_dict(self.analysis),
            'validation': self._dataclass_to_dict(self.validation),
            'workflow': self._dataclass_to_dict(self.workflow)
        }
        
        # Don't save API keys to file for security
        if 'anthropic_api_key' in config_data['llm']:
            config_data['llm']['anthropic_api_key'] = '[SET FROM ENV]'
        if 'openai_api_key' in config_data['llm']:
            config_data['llm']['openai_api_key'] = '[SET FROM ENV]'
        
        try:
            with open(config_path, 'w') as f:
                json.dump(config_data, f, indent=2)
        except Exception as e:
            print(f"Error saving config file {config_path}: {e}")
    
    def _dataclass_to_dict(self, obj) -> Dict[str, Any]:
        """Convert dataclass to dictionary"""
        result = {}
        for key, value in obj.__dict__.items():
            if not key.startswith('_'):
                result[key] = value
        return result
    
    def validate(self) -> list:
        """Validate configuration and return list of issues"""
        issues = []
        
        # Check API keys
        if not self.llm.anthropic_api_key or self.llm.anthropic_api_key == '[SET FROM ENV]':
            if not os.getenv('ANTHROPIC_API_KEY'):
                issues.append("Missing Anthropic API key")
        
        if not self.llm.openai_api_key or self.llm.openai_api_key == '[SET FROM ENV]':
            if not os.getenv('OPENAI_API_KEY'):
                issues.append("Missing OpenAI API key")
        
        # Check processing limits
        if self.processing.max_pdf_pages < 1:
            issues.append("max_pdf_pages must be positive")
            
        if self.processing.min_image_resolution[0] < 100 or self.processing.min_image_resolution[1] < 100:
            issues.append("min_image_resolution too low (minimum 100x100)")
        
        # Check analysis parameters
        if self.analysis.min_peak_height < 0 or self.analysis.min_peak_height > 1:
            issues.append("min_peak_height must be between 0 and 1")
            
        if self.analysis.angle_range_2theta[0] >= self.analysis.angle_range_2theta[1]:
            issues.append("Invalid angle_range_2theta")
        
        # Check validation thresholds
        thresholds = [
            self.validation.reject_below_confidence,
            self.validation.require_review_confidence,
            self.validation.auto_approve_confidence
        ]
        
        if not all(0 <= t <= 1 for t in thresholds):
            issues.append("Confidence thresholds must be between 0 and 1")
            
        if thresholds != sorted(thresholds):
            issues.append("Confidence thresholds must be in ascending order (reject < review < auto-approve)")
        
        return issues
    
    def get_directories(self) -> Dict[str, Path]:
        """Get all important directories"""
        return {
            'base': self.base_dir,
            'config': self.base_dir / 'config',
            'data_input': self.base_dir / 'data' / 'input',
            'data_processed': self.base_dir / 'data' / 'processed',
            'data_output': self.base_dir / 'data' / 'output',
            'logs': self.base_dir / 'logs',
            'outputs': self.base_dir / 'outputs'
        }


# Global settings instance
settings = Settings()