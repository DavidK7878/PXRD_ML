"""
Peak Analysis Module for PXRD Data
Advanced peak fitting, phase identification, and structural analysis
"""
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path

from config import settings


class PeakFitModel(Enum):
    """Peak fitting models"""
    GAUSSIAN = "gaussian"
    LORENTZIAN = "lorentzian"
    PSEUDO_VOIGT = "pseudo_voigt"
    PEARSON_VII = "pearson_vii"


class PhaseIdentificationMethod(Enum):
    """Phase identification methods"""
    PDF_DATABASE = "pdf_database"
    COD_DATABASE = "cod_database"
    PATTERN_MATCHING = "pattern_matching"
    MACHINE_LEARNING = "machine_learning"


@dataclass
class FittedPeak:
    """Container for fitted peak parameters"""
    position: float  # 2θ position
    position_error: float
    intensity: float  # Integrated intensity
    intensity_error: float
    fwhm: float  # Full width at half maximum
    fwhm_error: float
    area: float
    area_error: float
    background: float
    fit_quality: float  # R-squared or similar metric
    model_used: PeakFitModel
    d_spacing: float
    miller_indices: Optional[str] = None
    phase_assignment: Optional[str] = None


@dataclass
class PhaseMatch:
    """Container for phase identification match"""
    phase_name: str
    chemical_formula: str
    crystal_system: str
    space_group: str
    unit_cell_params: Dict[str, float]
    match_score: float
    matched_peaks: List[Tuple[float, float]]  # (observed, reference) 2θ pairs
    reference_pattern: str
    database_id: Optional[str] = None
    confidence: float = 0.0


@dataclass
class StructuralParameters:
    """Container for calculated structural parameters"""
    crystallite_size: Optional[float] = None
    crystallite_size_error: Optional[float] = None
    microstrain: Optional[float] = None
    microstrain_error: Optional[float] = None
    preferred_orientation: Optional[Dict[str, float]] = None
    lattice_parameters: Optional[Dict[str, float]] = None
    lattice_parameters_errors: Optional[Dict[str, float]] = None


@dataclass
class PeakAnalysisResult:
    """Complete peak analysis result"""
    fitted_peaks: List[FittedPeak]
    phase_matches: List[PhaseMatch]
    structural_params: StructuralParameters
    analysis_quality: Dict[str, float]
    analysis_notes: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


class PeakAnalyzer:
    """
    Advanced peak analyzer for PXRD data with fitting and phase identification
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Analysis parameters
        self.wavelength = 1.5406  # Cu Kα wavelength in Angstroms
        self.min_peak_height = settings.analysis.min_peak_height
        self.fitting_tolerance = 0.001  # Convergence tolerance
        
        # Load reference databases (in real implementation)
        self.reference_databases = self._load_reference_databases()
        
        # Peak fitting models
        self.peak_models = {
            PeakFitModel.GAUSSIAN: self._gaussian_model,
            PeakFitModel.LORENTZIAN: self._lorentzian_model,
            PeakFitModel.PSEUDO_VOIGT: self._pseudo_voigt_model,
            PeakFitModel.PEARSON_VII: self._pearson_vii_model
        }
    
    def analyze_peaks(self, two_theta: np.ndarray, intensity: np.ndarray,
                     detected_peaks: Optional[List] = None,
                     metadata: Optional[Dict[str, Any]] = None) -> PeakAnalysisResult:
        """
        Comprehensive peak analysis including fitting and phase identification
        
        Args:
            two_theta: Array of 2θ values
            intensity: Array of intensity values
            detected_peaks: Pre-detected peak positions (optional)
            metadata: Additional metadata
            
        Returns:
            PeakAnalysisResult with complete analysis
        """
        self.logger.info("Starting comprehensive peak analysis")
        
        analysis_notes = []
        
        try:
            # Validate input data
            if len(two_theta) != len(intensity):
                raise ValueError("two_theta and intensity arrays must have same length")
            
            if len(two_theta) < 10:
                raise ValueError("Insufficient data points for analysis")
            
            # Data preprocessing
            processed_2theta, processed_intensity = self._preprocess_data(
                two_theta, intensity, analysis_notes
            )
            
            # Peak detection if not provided
            if detected_peaks is None:
                detected_peaks = self._detect_peaks(processed_2theta, processed_intensity)
                analysis_notes.append(f"Detected {len(detected_peaks)} peaks automatically")
            
            # Peak fitting
            fitted_peaks = self._fit_peaks(
                processed_2theta, processed_intensity, detected_peaks, analysis_notes
            )
            
            # Phase identification
            phase_matches = self._identify_phases(fitted_peaks, analysis_notes)
            
            # Structural analysis
            structural_params = self._calculate_structural_parameters(
                fitted_peaks, phase_matches, analysis_notes
            )
            
            # Quality assessment
            analysis_quality = self._assess_analysis_quality(
                fitted_peaks, phase_matches, analysis_notes
            )
            
            result = PeakAnalysisResult(
                fitted_peaks=fitted_peaks,
                phase_matches=phase_matches,
                structural_params=structural_params,
                analysis_quality=analysis_quality,
                analysis_notes=analysis_notes,
                metadata=metadata or {}
            )
            
            self.logger.info(f"Peak analysis completed: {len(fitted_peaks)} fitted peaks, "
                           f"{len(phase_matches)} phase matches")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Peak analysis failed: {e}")
            raise
    
    def _load_reference_databases(self) -> Dict[str, Any]:
        """
        Load reference pattern databases for phase identification
        In a real implementation, this would load from actual databases
        """
        return {
            "common_phases": {
                "quartz": {
                    "formula": "SiO2",
                    "crystal_system": "hexagonal",
                    "space_group": "P3221",
                    "major_peaks": [20.86, 26.65, 36.54, 39.46, 42.45, 50.14, 59.96],
                    "d_spacings": [4.26, 3.34, 2.46, 2.28, 2.13, 1.82, 1.54]
                },
                "calcite": {
                    "formula": "CaCO3",
                    "crystal_system": "hexagonal",
                    "space_group": "R-3c",
                    "major_peaks": [23.05, 29.40, 36.01, 39.44, 43.16, 47.50, 48.52],
                    "d_spacings": [3.86, 3.04, 2.49, 2.29, 2.10, 1.91, 1.87]
                },
                "silicon": {
                    "formula": "Si",
                    "crystal_system": "cubic",
                    "space_group": "Fd-3m",
                    "major_peaks": [28.44, 47.30, 56.12, 69.13, 76.38, 88.03],
                    "d_spacings": [3.14, 1.92, 1.64, 1.36, 1.25, 1.11]
                }
            }
        }
    
    def _preprocess_data(self, two_theta: np.ndarray, intensity: np.ndarray,
                        notes: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess diffraction data for analysis
        """
        # Remove any NaN or infinite values
        valid_mask = np.isfinite(two_theta) & np.isfinite(intensity)
        if not np.all(valid_mask):
            two_theta = two_theta[valid_mask]
            intensity = intensity[valid_mask]
            notes.append("Removed NaN/infinite values from data")
        
        # Sort by 2theta if not sorted
        if not np.all(two_theta[:-1] <= two_theta[1:]):
            sort_indices = np.argsort(two_theta)
            two_theta = two_theta[sort_indices]
            intensity = intensity[sort_indices]
            notes.append("Data sorted by 2θ values")
        
        # Remove negative intensities
        negative_mask = intensity < 0
        if np.any(negative_mask):
            intensity = np.maximum(intensity, 0)
            notes.append("Corrected negative intensity values")
        
        # Smooth data if very noisy
        noise_level = self._estimate_noise_level(intensity)
        if noise_level > 0.1 * np.max(intensity):
            intensity = self._smooth_data(intensity)
            notes.append("Applied smoothing to reduce noise")
        
        return two_theta, intensity
    
    def _detect_peaks(self, two_theta: np.ndarray, intensity: np.ndarray) -> List[int]:
        """
        Detect peak positions in the data
        """
        # Simple peak detection algorithm
        peaks = []
        min_height = np.max(intensity) * self.min_peak_height
        min_distance = 3  # Minimum distance between peaks in data points
        
        for i in range(min_distance, len(intensity) - min_distance):
            if intensity[i] > min_height:
                # Check if it's a local maximum
                is_peak = True
                for j in range(i - min_distance, i + min_distance + 1):
                    if j != i and intensity[j] >= intensity[i]:
                        is_peak = False
                        break
                
                if is_peak:
                    peaks.append(i)
        
        return peaks
    
    def _fit_peaks(self, two_theta: np.ndarray, intensity: np.ndarray,
                  peak_positions: List[int], notes: List[str]) -> List[FittedPeak]:
        """
        Fit individual peaks with appropriate models
        """
        fitted_peaks = []
        
        for i, peak_idx in enumerate(peak_positions):
            try:
                # Define fitting region around peak
                fit_region = self._define_fit_region(peak_idx, len(intensity))
                
                # Extract data for fitting
                fit_2theta = two_theta[fit_region[0]:fit_region[1]]
                fit_intensity = intensity[fit_region[0]:fit_region[1]]
                
                if len(fit_2theta) < 5:  # Need minimum points for fitting
                    continue
                
                # Estimate initial parameters
                initial_params = self._estimate_initial_parameters(fit_2theta, fit_intensity)
                
                # Try different peak models
                best_fit = None
                best_quality = -1
                
                for model in [PeakFitModel.PSEUDO_VOIGT, PeakFitModel.GAUSSIAN]:
                    try:
                        fit_result = self._fit_peak_model(
                            fit_2theta, fit_intensity, initial_params, model
                        )
                        
                        if fit_result['quality'] > best_quality:
                            best_fit = fit_result
                            best_quality = fit_result['quality']
                    except Exception as e:
                        self.logger.debug(f"Peak fitting failed with model {model}: {e}")
                        continue
                
                if best_fit is not None:
                    fitted_peak = self._create_fitted_peak(best_fit, two_theta[peak_idx])
                    fitted_peaks.append(fitted_peak)
                else:
                    notes.append(f"Failed to fit peak at 2θ = {two_theta[peak_idx]:.2f}°")
                
            except Exception as e:
                self.logger.warning(f"Error fitting peak {i}: {e}")
                continue
        
        return fitted_peaks
    
    def _define_fit_region(self, peak_idx: int, data_length: int) -> Tuple[int, int]:
        """
        Define the region around a peak for fitting
        """
        # Use region approximately ±10 data points around peak
        window = 10
        start_idx = max(0, peak_idx - window)
        end_idx = min(data_length, peak_idx + window + 1)
        
        return start_idx, end_idx
    
    def _estimate_initial_parameters(self, two_theta: np.ndarray, 
                                   intensity: np.ndarray) -> Dict[str, float]:
        """
        Estimate initial parameters for peak fitting
        """
        # Find peak position (maximum intensity)
        max_idx = np.argmax(intensity)
        peak_position = two_theta[max_idx]
        peak_height = intensity[max_idx]
        
        # Estimate background as minimum intensity
        background = np.min(intensity)
        
        # Estimate width as approximate FWHM
        half_max = (peak_height + background) / 2
        
        # Find points closest to half maximum
        left_idx = max_idx
        while left_idx > 0 and intensity[left_idx] > half_max:
            left_idx -= 1
        
        right_idx = max_idx
        while right_idx < len(intensity) - 1 and intensity[right_idx] > half_max:
            right_idx += 1
        
        if right_idx > left_idx:
            fwhm = two_theta[right_idx] - two_theta[left_idx]
        else:
            fwhm = 0.2  # Default width
        
        return {
            'position': peak_position,
            'height': peak_height - background,
            'width': fwhm,
            'background': background
        }
    
    def _fit_peak_model(self, two_theta: np.ndarray, intensity: np.ndarray,
                       initial_params: Dict[str, float], 
                       model: PeakFitModel) -> Dict[str, Any]:
        """
        Fit a specific peak model to data
        """
        # In a real implementation, this would use scipy.optimize or similar
        # For now, return mock fitting results
        
        params = initial_params.copy()
        param_errors = {k: v * 0.01 for k, v in params.items()}  # 1% error estimate
        
        # Calculate R-squared (mock)
        model_intensity = self._evaluate_peak_model(two_theta, params, model)
        ss_res = np.sum((intensity - model_intensity) ** 2)
        ss_tot = np.sum((intensity - np.mean(intensity)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        return {
            'parameters': params,
            'parameter_errors': param_errors,
            'quality': max(0.0, min(1.0, r_squared)),
            'model': model,
            'fitted_curve': model_intensity
        }
    
    def _evaluate_peak_model(self, two_theta: np.ndarray, params: Dict[str, float],
                           model: PeakFitModel) -> np.ndarray:
        """
        Evaluate peak model with given parameters
        """
        if model == PeakFitModel.GAUSSIAN:
            return self._gaussian_model(two_theta, params)
        elif model == PeakFitModel.LORENTZIAN:
            return self._lorentzian_model(two_theta, params)
        elif model == PeakFitModel.PSEUDO_VOIGT:
            return self._pseudo_voigt_model(two_theta, params)
        else:
            # Default to Gaussian
            return self._gaussian_model(two_theta, params)
    
    def _gaussian_model(self, x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
        """Gaussian peak model"""
        position = params['position']
        height = params['height']
        width = params['width']
        background = params['background']
        
        sigma = width / (2 * np.sqrt(2 * np.log(2)))  # Convert FWHM to sigma
        gaussian = height * np.exp(-((x - position) ** 2) / (2 * sigma ** 2))
        
        return gaussian + background
    
    def _lorentzian_model(self, x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
        """Lorentzian peak model"""
        position = params['position']
        height = params['height']
        width = params['width']
        background = params['background']
        
        gamma = width / 2  # Half-width at half-maximum
        lorentzian = height / (1 + ((x - position) / gamma) ** 2)
        
        return lorentzian + background
    
    def _pseudo_voigt_model(self, x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
        """Pseudo-Voigt peak model (linear combination of Gaussian and Lorentzian)"""
        eta = 0.5  # Mixing parameter (could be fitted)
        
        gaussian = self._gaussian_model(x, params) - params['background']
        lorentzian = self._lorentzian_model(x, params) - params['background']
        
        pseudo_voigt = eta * lorentzian + (1 - eta) * gaussian + params['background']
        
        return pseudo_voigt
    
    def _pearson_vii_model(self, x: np.ndarray, params: Dict[str, float]) -> np.ndarray:
        """Pearson VII peak model"""
        position = params['position']
        height = params['height']
        width = params['width']
        background = params['background']
        m = 2.0  # Shape parameter
        
        beta = width / (2 * np.sqrt(2 ** (1/m) - 1))
        pearson_vii = height / (1 + ((x - position) / beta) ** 2) ** m
        
        return pearson_vii + background
    
    def _create_fitted_peak(self, fit_result: Dict[str, Any], peak_2theta: float) -> FittedPeak:
        """
        Create FittedPeak object from fitting results
        """
        params = fit_result['parameters']
        errors = fit_result['parameter_errors']
        
        # Calculate d-spacing
        d_spacing = self._calculate_d_spacing(params['position'])
        
        # Estimate integrated intensity (area under peak)
        area = params['height'] * params['width'] * np.sqrt(np.pi / (4 * np.log(2)))
        area_error = area * 0.05  # 5% error estimate
        
        return FittedPeak(
            position=params['position'],
            position_error=errors['position'],
            intensity=params['height'],
            intensity_error=errors['height'],
            fwhm=params['width'],
            fwhm_error=errors['width'],
            area=area,
            area_error=area_error,
            background=params['background'],
            fit_quality=fit_result['quality'],
            model_used=fit_result['model'],
            d_spacing=d_spacing
        )
    
    def _calculate_d_spacing(self, two_theta: float) -> float:
        """
        Calculate d-spacing from 2θ using Bragg's law
        """
        if two_theta <= 0:
            return float('inf')
        
        theta_rad = np.radians(two_theta / 2)
        d_spacing = self.wavelength / (2 * np.sin(theta_rad))
        
        return d_spacing
    
    def _identify_phases(self, fitted_peaks: List[FittedPeak], 
                        notes: List[str]) -> List[PhaseMatch]:
        """
        Identify crystalline phases from fitted peaks
        """
        phase_matches = []
        
        if not fitted_peaks:
            notes.append("No fitted peaks available for phase identification")
            return phase_matches
        
        # Extract peak positions
        observed_positions = [peak.position for peak in fitted_peaks]
        observed_d_spacings = [peak.d_spacing for peak in fitted_peaks]
        
        # Match against reference database
        for phase_name, phase_data in self.reference_databases["common_phases"].items():
            match_score, matched_peaks = self._match_pattern(
                observed_positions, phase_data["major_peaks"]
            )
            
            if match_score > 0.3:  # Minimum match score threshold
                confidence = min(1.0, match_score * 1.2)  # Boost confidence slightly
                
                phase_match = PhaseMatch(
                    phase_name=phase_name,
                    chemical_formula=phase_data["formula"],
                    crystal_system=phase_data["crystal_system"],
                    space_group=phase_data["space_group"],
                    unit_cell_params={},  # Would be filled from database
                    match_score=match_score,
                    matched_peaks=matched_peaks,
                    reference_pattern="internal_database",
                    confidence=confidence
                )
                
                phase_matches.append(phase_match)
        
        # Sort by match score
        phase_matches.sort(key=lambda x: x.match_score, reverse=True)
        
        # Limit number of matches
        phase_matches = phase_matches[:5]  # Top 5 matches
        
        if phase_matches:
            notes.append(f"Identified {len(phase_matches)} potential phase matches")
        else:
            notes.append("No phase matches found in database")
        
        return phase_matches
    
    def _match_pattern(self, observed_peaks: List[float], 
                      reference_peaks: List[float]) -> Tuple[float, List[Tuple[float, float]]]:
        """
        Match observed peaks against reference pattern
        """
        if not observed_peaks or not reference_peaks:
            return 0.0, []
        
        matched_pairs = []
        tolerance = 0.1  # ±0.1° 2θ tolerance
        
        # Find matches within tolerance
        for ref_peak in reference_peaks:
            closest_obs = None
            min_diff = float('inf')
            
            for obs_peak in observed_peaks:
                diff = abs(obs_peak - ref_peak)
                if diff < tolerance and diff < min_diff:
                    min_diff = diff
                    closest_obs = obs_peak
            
            if closest_obs is not None:
                matched_pairs.append((closest_obs, ref_peak))
        
        # Calculate match score
        if len(reference_peaks) == 0:
            return 0.0, matched_pairs
        
        match_score = len(matched_pairs) / len(reference_peaks)
        
        # Penalize for too many unmatched observed peaks
        unmatched_observed = len(observed_peaks) - len(matched_pairs)
        if unmatched_observed > len(reference_peaks):
            penalty = 0.1 * (unmatched_observed - len(reference_peaks))
            match_score = max(0.0, match_score - penalty)
        
        return match_score, matched_pairs
    
    def _calculate_structural_parameters(self, fitted_peaks: List[FittedPeak],
                                       phase_matches: List[PhaseMatch],
                                       notes: List[str]) -> StructuralParameters:
        """
        Calculate structural parameters like crystallite size and microstrain
        """
        structural_params = StructuralParameters()
        
        if not fitted_peaks or len(fitted_peaks) < 3:
            notes.append("Insufficient peaks for structural parameter calculation")
            return structural_params
        
        # Crystallite size using Scherrer equation
        try:
            crystallite_size = self._calculate_crystallite_size(fitted_peaks)
            structural_params.crystallite_size = crystallite_size
            structural_params.crystallite_size_error = crystallite_size * 0.1  # 10% error
            notes.append(f"Crystallite size calculated: {crystallite_size:.1f} nm")
        except Exception as e:
            notes.append(f"Crystallite size calculation failed: {e}")
        
        # Microstrain analysis (simplified)
        try:
            microstrain = self._calculate_microstrain(fitted_peaks)
            structural_params.microstrain = microstrain
            structural_params.microstrain_error = microstrain * 0.2  # 20% error
            notes.append(f"Microstrain calculated: {microstrain:.6f}")
        except Exception as e:
            notes.append(f"Microstrain calculation failed: {e}")
        
        # Lattice parameters (if single phase identified)
        if len(phase_matches) == 1:
            try:
                lattice_params = self._refine_lattice_parameters(fitted_peaks, phase_matches[0])
                structural_params.lattice_parameters = lattice_params
                notes.append("Lattice parameters refined")
            except Exception as e:
                notes.append(f"Lattice parameter refinement failed: {e}")
        
        return structural_params
    
    def _calculate_crystallite_size(self, fitted_peaks: List[FittedPeak]) -> float:
        """
        Calculate crystallite size using Scherrer equation
        """
        # Scherrer equation: D = Kλ / (β cos θ)
        # K = Scherrer constant (~0.9)
        # λ = wavelength
        # β = FWHM in radians
        # θ = Bragg angle
        
        K = 0.9  # Scherrer constant
        crystallite_sizes = []
        
        for peak in fitted_peaks[:5]:  # Use first 5 peaks
            if peak.fwhm > 0:
                theta_rad = np.radians(peak.position / 2)
                beta_rad = np.radians(peak.fwhm)
                
                # Instrument broadening correction (simplified)
                # In real analysis, this would be more sophisticated
                instrument_broadening = np.radians(0.1)  # Assume 0.1° instrument broadening
                beta_corrected = np.sqrt(beta_rad**2 - instrument_broadening**2)
                
                if beta_corrected > 0:
                    D = (K * self.wavelength) / (beta_corrected * np.cos(theta_rad))
                    D_nm = D * 10  # Convert Å to nm
                    crystallite_sizes.append(D_nm)
        
        if crystallite_sizes:
            return np.mean(crystallite_sizes)
        else:
            raise ValueError("No valid peaks for crystallite size calculation")
    
    def _calculate_microstrain(self, fitted_peaks: List[FittedPeak]) -> float:
        """
        Calculate microstrain using simplified Williamson-Hall method
        """
        # Williamson-Hall plot: β cos θ vs 4 sin θ
        # Slope gives microstrain
        
        if len(fitted_peaks) < 3:
            raise ValueError("Insufficient peaks for microstrain calculation")
        
        cos_theta_values = []
        sin_theta_values = []
        beta_cos_theta_values = []
        
        for peak in fitted_peaks:
            theta_rad = np.radians(peak.position / 2)
            beta_rad = np.radians(peak.fwhm)
            
            cos_theta_values.append(np.cos(theta_rad))
            sin_theta_values.append(4 * np.sin(theta_rad))
            beta_cos_theta_values.append(beta_rad * np.cos(theta_rad))
        
        # Simple linear regression to find slope
        x = np.array(sin_theta_values)
        y = np.array(beta_cos_theta_values)
        
        if len(x) > 1:
            slope = np.polyfit(x, y, 1)[0]  # Linear fit slope
            microstrain = abs(slope)  # Microstrain is absolute value of slope
            return microstrain
        else:
            raise ValueError("Insufficient data for microstrain calculation")
    
    def _refine_lattice_parameters(self, fitted_peaks: List[FittedPeak],
                                 phase_match: PhaseMatch) -> Dict[str, float]:
        """
        Refine lattice parameters using observed peak positions
        """
        # This would involve complex crystallographic calculations
        # For now, return default values based on crystal system
        
        crystal_system = phase_match.crystal_system.lower()
        
        if crystal_system == "cubic":
            # For cubic: a = b = c, α = β = γ = 90°
            # Use first peak to estimate lattice parameter
            if fitted_peaks:
                first_peak = fitted_peaks[0]
                # Rough estimate for cubic lattice
                a = first_peak.d_spacing * np.sqrt(3)  # Simplified calculation
                return {"a": a, "b": a, "c": a, "alpha": 90.0, "beta": 90.0, "gamma": 90.0}
        
        elif crystal_system == "hexagonal":
            # For hexagonal: a = b ≠ c, α = β = 90°, γ = 120°
            if fitted_peaks:
                a = fitted_peaks[0].d_spacing * 2  # Simplified
                c = fitted_peaks[1].d_spacing * 2 if len(fitted_peaks) > 1 else a * 1.6
                return {"a": a, "b": a, "c": c, "alpha": 90.0, "beta": 90.0, "gamma": 120.0}
        
        # Default return for other systems
        return {"a": 5.0, "b": 5.0, "c": 5.0, "alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    
    def _assess_analysis_quality(self, fitted_peaks: List[FittedPeak],
                               phase_matches: List[PhaseMatch],
                               notes: List[str]) -> Dict[str, float]:
        """
        Assess overall quality of peak analysis
        """
        quality_metrics = {}
        
        # Peak fitting quality
        if fitted_peaks:
            fit_qualities = [peak.fit_quality for peak in fitted_peaks]
            quality_metrics["average_fit_quality"] = np.mean(fit_qualities)
            quality_metrics["peak_count"] = len(fitted_peaks)
        else:
            quality_metrics["average_fit_quality"] = 0.0
            quality_metrics["peak_count"] = 0
        
        # Phase identification quality
        if phase_matches:
            match_scores = [match.match_score for match in phase_matches]
            quality_metrics["best_phase_match"] = max(match_scores)
            quality_metrics["phase_match_count"] = len(phase_matches)
        else:
            quality_metrics["best_phase_match"] = 0.0
            quality_metrics["phase_match_count"] = 0
        
        # Overall analysis quality
        fit_score = quality_metrics["average_fit_quality"]
        phase_score = quality_metrics["best_phase_match"]
        peak_count_score = min(1.0, quality_metrics["peak_count"] / 10.0)
        
        overall_quality = (fit_score * 0.4 + phase_score * 0.4 + peak_count_score * 0.2)
        quality_metrics["overall_quality"] = overall_quality
        
        # Issue penalty
        issue_count = len([note for note in notes if "failed" in note.lower() or "error" in note.lower()])
        quality_metrics["issue_penalty"] = issue_count * 0.1
        quality_metrics["final_quality"] = max(0.0, overall_quality - quality_metrics["issue_penalty"])
        
        return quality_metrics
    
    # Helper methods
    def _estimate_noise_level(self, data: np.ndarray) -> float:
        """Estimate noise level in data"""
        if len(data) < 2:
            return 0.0
        
        diff = np.diff(data)
        noise_estimate = np.std(diff) / np.sqrt(2)
        return noise_estimate
    
    def _smooth_data(self, data: np.ndarray, window_size: int = 5) -> np.ndarray:
        """Apply smoothing to noisy data"""
        if len(data) < window_size:
            return data
        
        # Simple moving average
        smoothed = np.convolve(data, np.ones(window_size)/window_size, mode='same')
        return smoothed