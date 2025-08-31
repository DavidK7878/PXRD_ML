"""
LLM Client and Orchestration Framework for PXRD Analysis
Handles communication with Anthropic and OpenAI APIs with anti-hallucination measures
"""
import logging
import asyncio
import time
from typing import Dict, List, Optional, Any, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
import json
import base64
from pathlib import Path

# Note: These imports would be installed via pip
import anthropic
import openai
from openai import OpenAI

from config import settings


class LLMProvider(Enum):
    """LLM Provider types"""
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class PromptType(Enum):
    """Types of prompts for different analysis stages"""
    DOCUMENT_ANALYSIS = "document_analysis"
    IMAGE_CLASSIFICATION = "image_classification"
    DATA_EXTRACTION = "data_extraction"
    VALIDATION = "validation"
    SCIENTIFIC_ANALYSIS = "scientific_analysis"


@dataclass
class LLMResponse:
    """Container for LLM response data"""
    content: str
    provider: LLMProvider
    model: str
    prompt_type: PromptType
    confidence: float
    assumptions: List[str]
    equations_cited: List[str]
    processing_time: float
    token_usage: Dict[str, int]
    cost_estimate: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Result of response validation"""
    is_valid: bool
    confidence_score: float
    issues: List[str]
    assumptions_documented: bool
    equations_documented: bool
    

class LLMClient:
    """
    Advanced LLM client with anti-hallucination measures and chaining capabilities
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize clients
        self.anthropic_client = None
        self.openai_client = None
        self._initialize_clients()
        
        # Usage tracking
        self.daily_cost = 0.0
        self.request_history = []
        
        # Prompt templates
        self.prompt_templates = self._load_prompt_templates()
        
    def _initialize_clients(self):
        """Initialize API clients"""
        try:
            if settings.llm.anthropic_api_key:
                self.anthropic_client = anthropic.Anthropic(api_key=settings.llm.anthropic_api_key)
                self.logger.info("Anthropic client initialized (REAL)")
                
            if settings.llm.openai_api_key:
                self.openai_client = OpenAI(api_key=settings.llm.openai_api_key)
                self.logger.info("OpenAI client initialized (REAL)")
                
        except Exception as e:
            self.logger.error(f"Error initializing LLM clients: {e}")
    
    def _load_prompt_templates(self) -> Dict[PromptType, str]:
        """Load prompt templates for different analysis types"""
        return {
            PromptType.DOCUMENT_ANALYSIS: """
You are a scientific document analyzer specializing in X-ray diffraction research.

CRITICAL REQUIREMENTS:
1. You MUST explicitly state any assumptions you make
2. You MUST cite the source of any equations or scientific principles you reference
3. You MUST provide confidence scores for your assessments
4. You MUST flag any content you're uncertain about

TASK: Analyze the following document text and identify sections related to powder X-ray diffraction (PXRD).

Document text:
{document_text}

RESPONSE FORMAT (JSON):
{{
    "pxrd_sections": [
        {{
            "section_title": "title or description",
            "content": "relevant text",
            "relevance_score": 0.0-1.0,
            "page_numbers": [1, 2, ...],
            "keywords_found": ["list", "of", "keywords"]
        }}
    ],
    "overall_relevance": 0.0-1.0,
    "assumptions": [
        "List all assumptions made during analysis"
    ],
    "equations_cited": [
        "List any equations referenced with sources"
    ],
    "uncertainty_flags": [
        "List any uncertain interpretations"
    ],
    "confidence": 0.0-1.0
}}
""",
            
            PromptType.IMAGE_CLASSIFICATION: """
You are an expert in X-ray diffraction pattern recognition.

CRITICAL REQUIREMENTS:
1. You MUST explicitly state any assumptions about image content
2. You MUST cite sources for pattern recognition criteria
3. You MUST provide confidence scores for classifications
4. You MUST flag uncertain identifications

TASK: Analyze this image and determine if it contains a powder X-ray diffraction pattern.

Image analysis should consider:
- Peak patterns typical of PXRD
- Background characteristics
- Axis labels and scales
- Overall pattern geometry

RESPONSE FORMAT (JSON):
{{
    "is_pxrd_pattern": true/false,
    "pattern_confidence": 0.0-1.0,
    "pattern_characteristics": {{
        "peak_count_estimate": number,
        "has_2theta_axis": true/false,
        "has_intensity_axis": true/false,
        "background_present": true/false,
        "pattern_quality": "excellent/good/poor/unusable"
    }},
    "alternative_interpretations": [
        "List possible alternative pattern types"
    ],
    "assumptions": [
        "List all assumptions made"
    ],
    "classification_criteria_sources": [
        "Cite sources for classification criteria used"
    ],
    "confidence": 0.0-1.0
}}
""",
            
            PromptType.DATA_EXTRACTION: """
You are a scientific data extraction specialist for X-ray diffraction analysis.

CRITICAL REQUIREMENTS:
1. You MUST document all assumptions about data interpretation
2. You MUST cite sources for any crystallographic calculations
3. You MUST provide uncertainty estimates for extracted values
4. You MUST flag any data that seems inconsistent or uncertain

TASK: Extract numerical PXRD data from the provided text and/or image.

Extract the following if present:
- Peak positions (2θ values)
- Peak intensities
- d-spacings
- Miller indices (hkl)
- Unit cell parameters
- Crystal system information
- Sample identification

RESPONSE FORMAT (JSON):
{{
    "peak_data": [
        {{
            "two_theta": value,
            "two_theta_uncertainty": value,
            "intensity": value,
            "intensity_uncertainty": value,
            "d_spacing": value,
            "miller_indices": "hkl",
            "confidence": 0.0-1.0
        }}
    ],
    "crystal_info": {{
        "crystal_system": "cubic/tetragonal/etc",
        "unit_cell_params": {{
            "a": value,
            "b": value,
            "c": value,
            "alpha": value,
            "beta": value,
            "gamma": value
        }},
        "space_group": "symbol"
    }},
    "measurement_conditions": {{
        "wavelength": value,
        "temperature": value,
        "instrument": "description"
    }},
    "assumptions": [
        "All assumptions made during extraction"
    ],
    "calculation_sources": [
        "Sources for any formulas used"
    ],
    "uncertainty_flags": [
        "Data points with high uncertainty"
    ],
    "confidence": 0.0-1.0
}}
""",
            
            PromptType.VALIDATION: """
You are a scientific data validator for X-ray diffraction analysis.

CRITICAL REQUIREMENTS:
1. You MUST validate data consistency using established crystallographic principles
2. You MUST cite sources for validation criteria
3. You MUST flag any inconsistencies or anomalies
4. You MUST provide detailed reasoning for validation decisions

TASK: Validate the extracted PXRD data for consistency and scientific accuracy.

Data to validate:
{extracted_data}

Validation checks to perform:
- Peak position reasonableness
- Intensity ratios consistency
- d-spacing calculations accuracy
- Crystal system compatibility
- Literature value comparison (if available)

RESPONSE FORMAT (JSON):
{{
    "validation_passed": true/false,
    "overall_confidence": 0.0-1.0,
    "validation_checks": [
        {{
            "check_name": "description",
            "passed": true/false,
            "details": "explanation",
            "severity": "critical/warning/info"
        }}
    ],
    "inconsistencies_found": [
        {{
            "type": "description",
            "details": "explanation",
            "suggested_correction": "recommendation"
        }}
    ],
    "validation_criteria_sources": [
        "Sources for validation methods used"
    ],
    "assumptions": [
        "Assumptions made during validation"
    ],
    "confidence": 0.0-1.0
}}
""",
            
            PromptType.SCIENTIFIC_ANALYSIS: """
You are a crystallography expert performing scientific analysis of PXRD data.

CRITICAL REQUIREMENTS:
1. You MUST base all interpretations on established crystallographic theory
2. You MUST cite sources for theoretical principles and equations
3. You MUST clearly distinguish between observations and interpretations
4. You MUST provide uncertainty estimates for all conclusions

TASK: Perform comprehensive scientific analysis of the validated PXRD data.

Validated data:
{validated_data}

Analysis to perform:
- Phase identification possibilities
- Crystal structure analysis
- Crystallite size estimation (if applicable)
- Strain analysis (if applicable)
- Preferred orientation assessment
- Literature comparison

RESPONSE FORMAT (JSON):
{{
    "phase_identification": {{
        "possible_phases": [
            {{
                "phase_name": "name",
                "confidence": 0.0-1.0,
                "matching_peaks": ["2theta values"],
                "reference_pattern": "source/database"
            }}
        ],
        "primary_phase": "most likely phase",
        "secondary_phases": ["list of minor phases"]
    }},
    "structural_analysis": {{
        "crystallite_size": {{
            "value": number,
            "uncertainty": number,
            "method": "Scherrer/Williamson-Hall",
            "equation_source": "citation"
        }},
        "microstrain": {{
            "value": number,
            "uncertainty": number,
            "method": "description"
        }}
    }},
    "quality_assessment": {{
        "pattern_quality": "excellent/good/acceptable/poor",
        "peak_resolution": "description",
        "background_quality": "description"
    }},
    "literature_comparison": [
        {{
            "reference": "citation",
            "match_quality": 0.0-1.0,
            "differences_noted": ["list"]
        }}
    ],
    "theoretical_basis": [
        "Citations for all theoretical principles used"
    ],
    "assumptions": [
        "All assumptions made in analysis"
    ],
    "uncertainties": [
        "Sources of uncertainty in conclusions"
    ],
    "confidence": 0.0-1.0
}}
"""
        }
    
    async def analyze_document(self, document_text: str, 
                             provider: LLMProvider = LLMProvider.ANTHROPIC) -> LLMResponse:
        """Analyze document text for PXRD content"""
        prompt = self.prompt_templates[PromptType.DOCUMENT_ANALYSIS].format(
            document_text=document_text
        )
        
        return await self._make_llm_request(
            prompt=prompt,
            prompt_type=PromptType.DOCUMENT_ANALYSIS,
            provider=provider
        )
    
    async def classify_image(self, image_data: bytes, 
                           provider: LLMProvider = LLMProvider.OPENAI) -> LLMResponse:
        """Classify image as PXRD pattern or not"""
        
        # Convert image to base64 for API
        image_b64 = base64.b64encode(image_data).decode('utf-8')
        
        return await self._make_vision_request(
            prompt=self.prompt_templates[PromptType.IMAGE_CLASSIFICATION],
            image_data=image_b64,
            prompt_type=PromptType.IMAGE_CLASSIFICATION,
            provider=provider
        )
    
    async def extract_data(self, content: Union[str, bytes],
                          provider: LLMProvider = LLMProvider.ANTHROPIC) -> LLMResponse:
        """Extract numerical data from text or image"""
        if isinstance(content, bytes):
            # Handle image data extraction
            return await self._make_vision_request(
                prompt=self.prompt_templates[PromptType.DATA_EXTRACTION],
                image_data=base64.b64encode(content).decode('utf-8'),
                prompt_type=PromptType.DATA_EXTRACTION,
                provider=provider
            )
        else:
            # Handle text data extraction
            prompt = self.prompt_templates[PromptType.DATA_EXTRACTION].format(
                content=content
            )
            return await self._make_llm_request(
                prompt=prompt,
                prompt_type=PromptType.DATA_EXTRACTION,
                provider=provider
            )
    
    async def validate_data(self, extracted_data: Dict[str, Any],
                          provider: LLMProvider = LLMProvider.ANTHROPIC) -> LLMResponse:
        """Validate extracted data for consistency"""
        prompt = self.prompt_templates[PromptType.VALIDATION].format(
            extracted_data=json.dumps(extracted_data, indent=2)
        )
        
        return await self._make_llm_request(
            prompt=prompt,
            prompt_type=PromptType.VALIDATION,
            provider=provider
        )
    
    async def analyze_scientifically(self, validated_data: Dict[str, Any],
                                   provider: LLMProvider = LLMProvider.ANTHROPIC) -> LLMResponse:
        """Perform scientific analysis of validated data"""
        prompt = self.prompt_templates[PromptType.SCIENTIFIC_ANALYSIS].format(
            validated_data=json.dumps(validated_data, indent=2)
        )
        
        return await self._make_llm_request(
            prompt=prompt,
            prompt_type=PromptType.SCIENTIFIC_ANALYSIS,
            provider=provider
        )
    
    async def _make_llm_request(self, prompt: str, prompt_type: PromptType,
                               provider: LLMProvider) -> LLMResponse:
        """Make text-based LLM request with error handling"""
        start_time = time.time()
        
        try:
            # Check rate limits and cost limits
            if not self._check_limits():
                raise Exception("Rate limit or cost limit exceeded")
            
            if provider == LLMProvider.ANTHROPIC:
                response_data = await self._call_anthropic(prompt)
            elif provider == LLMProvider.OPENAI:
                response_data = await self._call_openai(prompt)
            else:
                raise ValueError(f"Unsupported provider: {provider}")
            
            processing_time = time.time() - start_time
            
            # Parse and validate response
            llm_response = self._create_llm_response(
                content=response_data['content'],
                provider=provider,
                prompt_type=prompt_type,
                processing_time=processing_time,
                token_usage=response_data.get('token_usage', {}),
                cost_estimate=response_data.get('cost_estimate', 0.0)
            )
            
            # Validate response quality
            validation = self._validate_response(llm_response)
            llm_response.confidence = validation.confidence_score
            
            # Update usage tracking
            self._update_usage_tracking(llm_response.cost_estimate)
            
            return llm_response
            
        except Exception as e:
            self.logger.error(f"LLM request failed: {e}")
            raise
    
    async def _make_vision_request(self, prompt: str, image_data: str,
                                  prompt_type: PromptType,
                                  provider: LLMProvider) -> LLMResponse:
        """Make vision-based LLM request"""
        start_time = time.time()
        
        try:
            if not self._check_limits():
                raise Exception("Rate limit or cost limit exceeded")
            
            if provider == LLMProvider.OPENAI:
                response_data = await self._call_openai_vision(prompt, image_data)
            else:
                # Anthropic vision support would go here when available
                raise ValueError(f"Vision not supported for provider: {provider}")
            
            processing_time = time.time() - start_time
            
            llm_response = self._create_llm_response(
                content=response_data['content'],
                provider=provider,
                prompt_type=prompt_type,
                processing_time=processing_time,
                token_usage=response_data.get('token_usage', {}),
                cost_estimate=response_data.get('cost_estimate', 0.0)
            )
            
            validation = self._validate_response(llm_response)
            llm_response.confidence = validation.confidence_score
            
            self._update_usage_tracking(llm_response.cost_estimate)
            
            return llm_response
            
        except Exception as e:
            self.logger.error(f"Vision request failed: {e}")
            raise
    
    async def _call_anthropic(self, prompt: str) -> Dict[str, Any]:
        """Call Anthropic API (REAL implementation)"""
        if not self.anthropic_client:
            raise ValueError("Anthropic client not initialized")
            
        try:
            start_time = time.time()
            
            message = await asyncio.to_thread(
                self.anthropic_client.messages.create,
                model=settings.llm.primary_model,
                max_tokens=4000,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}]
            )
            
            processing_time = time.time() - start_time
            
            return {
                'content': message.content[0].text,
                'token_usage': {
                    'input_tokens': message.usage.input_tokens,
                    'output_tokens': message.usage.output_tokens
                },
                'cost_estimate': (message.usage.input_tokens * 0.003 + message.usage.output_tokens * 0.015) / 1000,
                'processing_time': processing_time
            }
            
        except Exception as e:
            self.logger.error(f"Anthropic API call failed: {e}")
            raise
    
    async def _call_openai(self, prompt: str) -> Dict[str, Any]:
        """Call OpenAI API (REAL implementation)"""
        if not self.openai_client:
            raise ValueError("OpenAI client not initialized")
            
        try:
            start_time = time.time()
            
            response = await asyncio.to_thread(
                self.openai_client.chat.completions.create,
                model=settings.llm.secondary_model,
                max_tokens=4000,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}]
            )
            
            processing_time = time.time() - start_time
            
            return {
                'content': response.choices[0].message.content,
                'token_usage': {
                    'input_tokens': response.usage.prompt_tokens,
                    'output_tokens': response.usage.completion_tokens
                },
                'cost_estimate': (response.usage.prompt_tokens * 0.001 + response.usage.completion_tokens * 0.002) / 1000,
                'processing_time': processing_time
            }
            
        except Exception as e:
            self.logger.error(f"OpenAI API call failed: {e}")
            raise
    
    async def _call_openai_vision(self, prompt: str, image_data: str) -> Dict[str, Any]:
        """Call OpenAI Vision API (mock implementation)"""
        await asyncio.sleep(0.2)  # Simulate API delay
        
        return {
            'content': '{"is_pxrd_pattern": true, "pattern_confidence": 0.75, "assumptions": ["mock vision assumption"], "confidence": 0.75}',
            'token_usage': {'input_tokens': 200, 'output_tokens': 80},
            'cost_estimate': 0.05
        }
    
    def _create_llm_response(self, content: str, provider: LLMProvider,
                           prompt_type: PromptType, processing_time: float,
                           token_usage: Dict[str, int], cost_estimate: float) -> LLMResponse:
        """Create LLMResponse object with parsed content"""
        
        # Try to parse JSON response
        assumptions = []
        equations_cited = []
        confidence = 0.5  # Default
        
        try:
            parsed_content = json.loads(content)
            assumptions = parsed_content.get('assumptions', [])
            equations_cited = parsed_content.get('equations_cited', [])
            confidence = parsed_content.get('confidence', 0.5)
        except json.JSONDecodeError:
            self.logger.warning("Could not parse LLM response as JSON")
        
        return LLMResponse(
            content=content,
            provider=provider,
            model=self._get_model_name(provider),
            prompt_type=prompt_type,
            confidence=confidence,
            assumptions=assumptions,
            equations_cited=equations_cited,
            processing_time=processing_time,
            token_usage=token_usage,
            cost_estimate=cost_estimate
        )
    
    def _validate_response(self, response: LLMResponse) -> ValidationResult:
        """Validate LLM response for quality and completeness"""
        issues = []
        confidence_score = response.confidence
        
        # Check if assumptions are documented
        assumptions_documented = len(response.assumptions) > 0
        if not assumptions_documented:
            issues.append("No assumptions documented")
            confidence_score *= 0.8
        
        # Check if equations are cited (for analysis types that should have them)
        should_have_equations = response.prompt_type in [
            PromptType.DATA_EXTRACTION,
            PromptType.SCIENTIFIC_ANALYSIS,
            PromptType.VALIDATION
        ]
        
        equations_documented = len(response.equations_cited) > 0 or not should_have_equations
        if should_have_equations and not equations_documented:
            issues.append("No equation sources cited")
            confidence_score *= 0.9
        
        # Try to parse JSON content
        try:
            json.loads(response.content)
        except json.JSONDecodeError:
            issues.append("Response not in expected JSON format")
            confidence_score *= 0.7
        
        # Check response length (too short might indicate incomplete response)
        if len(response.content) < 50:
            issues.append("Response appears incomplete")
            confidence_score *= 0.6
        
        is_valid = len(issues) == 0 or all("No" not in issue for issue in issues)
        
        return ValidationResult(
            is_valid=is_valid,
            confidence_score=max(0.0, min(1.0, confidence_score)),
            issues=issues,
            assumptions_documented=assumptions_documented,
            equations_documented=equations_documented
        )
    
    def _check_limits(self) -> bool:
        """Check rate limits and cost limits"""
        # Check daily cost limit
        if settings.llm.cost_tracking_enabled:
            if self.daily_cost >= settings.llm.max_daily_cost:
                self.logger.error(f"Daily cost limit exceeded: ${self.daily_cost:.2f}")
                return False
        
        # Check rate limits (simple implementation)
        current_time = time.time()
        recent_requests = [
            req_time for req_time in self.request_history
            if current_time - req_time < 60  # Last minute
        ]
        
        if len(recent_requests) >= settings.llm.max_requests_per_minute:
            self.logger.warning("Rate limit approaching")
            return False
        
        return True
    
    def _update_usage_tracking(self, cost: float):
        """Update usage statistics"""
        self.daily_cost += cost
        self.request_history.append(time.time())
        
        # Clean old request history (keep only last hour)
        current_time = time.time()
        self.request_history = [
            req_time for req_time in self.request_history
            if current_time - req_time < 3600
        ]
    
    def _get_model_name(self, provider: LLMProvider) -> str:
        """Get model name for provider"""
        if provider == LLMProvider.ANTHROPIC:
            return settings.llm.primary_model
        elif provider == LLMProvider.OPENAI:
            return settings.llm.secondary_model
        else:
            return "unknown"
    
    def reset_daily_usage(self):
        """Reset daily usage counters"""
        self.daily_cost = 0.0
        self.request_history = []
        self.logger.info("Daily usage counters reset")
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """Get current usage statistics"""
        current_time = time.time()
        recent_requests = len([
            req_time for req_time in self.request_history
            if current_time - req_time < 3600
        ])
        
        return {
            'daily_cost': self.daily_cost,
            'cost_limit': settings.llm.max_daily_cost,
            'recent_requests': recent_requests,
            'rate_limit': settings.llm.max_requests_per_minute
        }