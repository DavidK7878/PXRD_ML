"""
Main Workflow Orchestration for PXRD Analysis
Coordinates the entire pipeline from input to output
"""
import logging
import asyncio
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import json
import time
from enum import Enum

from config import settings
from processors import PDFProcessor, ImageProcessor, PDFProcessingResult, ProcessedImage
from core.llm_client import LLMClient, LLMProvider, LLMResponse
from human_loop.validation import HumanValidator


class WorkflowStage(Enum):
    """Workflow processing stages"""
    INITIALIZATION = "initialization"
    INPUT_VALIDATION = "input_validation"
    DOCUMENT_PROCESSING = "document_processing"
    IMAGE_PROCESSING = "image_processing"
    CONTENT_ANALYSIS = "content_analysis"
    DATA_EXTRACTION = "data_extraction"
    VALIDATION = "validation"
    HUMAN_REVIEW = "human_review"
    SCIENTIFIC_ANALYSIS = "scientific_analysis"
    REPORT_GENERATION = "report_generation"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class WorkflowInput:
    """Container for workflow inputs"""
    pdf_files: List[Path] = field(default_factory=list)
    image_files: List[Path] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowResult:
    """Container for complete workflow results"""
    workflow_id: str
    input_files: WorkflowInput
    processing_results: Dict[str, Any]
    final_analysis: Dict[str, Any]
    quality_score: float
    confidence: float
    issues: List[str]
    processing_time: float
    stage_times: Dict[WorkflowStage, float]
    human_validations: List[Dict[str, Any]]
    

class WorkflowOrchestrator:
    """
    Main workflow orchestrator that manages the entire PXRD analysis pipeline
    """
    
    def __init__(self, workflow_id: Optional[str] = None):
        self.workflow_id = workflow_id or f"workflow_{int(time.time())}"
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.pdf_processor = PDFProcessor()
        self.image_processor = ImageProcessor()
        self.llm_client = LLMClient()
        self.human_validator = None  # Will be initialized when needed
        
        # State management
        self.current_stage = WorkflowStage.INITIALIZATION
        self.stage_results = {}
        self.stage_times = {}
        self.issues = []
        
        # Workflow configuration
        self.require_human_validation = True
        self.auto_approve_threshold = settings.validation.auto_approve_confidence
        self.reject_threshold = settings.validation.reject_below_confidence
        
        self.logger.info(f"Workflow orchestrator initialized: {self.workflow_id}")
    
    async def process_documents(self, workflow_input: WorkflowInput) -> WorkflowResult:
        """
        Main entry point for processing documents through the complete pipeline
        
        Args:
            workflow_input: Input files and metadata
            
        Returns:
            WorkflowResult with complete analysis
        """
        start_time = time.time()
        self.logger.info(f"Starting workflow {self.workflow_id}")
        
        try:
            # Stage 1: Input Validation
            await self._execute_stage(
                WorkflowStage.INPUT_VALIDATION,
                self._validate_inputs,
                workflow_input
            )
            
            # Stage 2: Document Processing
            pdf_results = []
            if workflow_input.pdf_files:
                pdf_results = await self._execute_stage(
                    WorkflowStage.DOCUMENT_PROCESSING,
                    self._process_pdfs,
                    workflow_input.pdf_files
                )
            
            # Stage 3: Image Processing
            image_results = []
            if workflow_input.image_files:
                image_results = await self._execute_stage(
                    WorkflowStage.IMAGE_PROCESSING,
                    self._process_images,
                    workflow_input.image_files
                )
            
            # Stage 4: Content Analysis (LLM-based)
            content_analysis = await self._execute_stage(
                WorkflowStage.CONTENT_ANALYSIS,
                self._analyze_content,
                {"pdf_results": pdf_results, "image_results": image_results}
            )
            
            # Stage 5: Data Extraction
            extracted_data = await self._execute_stage(
                WorkflowStage.DATA_EXTRACTION,
                self._extract_data,
                content_analysis
            )
            
            # Stage 6: Validation
            validation_result = await self._execute_stage(
                WorkflowStage.VALIDATION,
                self._validate_extracted_data,
                extracted_data
            )
            
            # Stage 7: Human Review (if needed)
            human_validations = []
            if self._requires_human_review(validation_result):
                human_validations = await self._execute_stage(
                    WorkflowStage.HUMAN_REVIEW,
                    self._conduct_human_review,
                    validation_result
                )
            
            # Stage 8: Scientific Analysis
            scientific_analysis = await self._execute_stage(
                WorkflowStage.SCIENTIFIC_ANALYSIS,
                self._perform_scientific_analysis,
                {"validation_result": validation_result, "human_input": human_validations}
            )
            
            # Stage 9: Report Generation
            final_report = await self._execute_stage(
                WorkflowStage.REPORT_GENERATION,
                self._generate_report,
                {
                    "pdf_results": pdf_results,
                    "image_results": image_results,
                    "content_analysis": content_analysis,
                    "extracted_data": extracted_data,
                    "validation_result": validation_result,
                    "human_validations": human_validations,
                    "scientific_analysis": scientific_analysis
                }
            )
            
            # Complete workflow
            self.current_stage = WorkflowStage.COMPLETED
            total_time = time.time() - start_time
            
            # Calculate overall quality and confidence
            quality_score, confidence = self._calculate_final_scores()
            
            result = WorkflowResult(
                workflow_id=self.workflow_id,
                input_files=workflow_input,
                processing_results=self.stage_results,
                final_analysis=final_report,
                quality_score=quality_score,
                confidence=confidence,
                issues=self.issues,
                processing_time=total_time,
                stage_times=self.stage_times,
                human_validations=human_validations
            )
            
            # Save workflow results
            await self._save_workflow_result(result)
            
            self.logger.info(f"Workflow {self.workflow_id} completed successfully in {total_time:.2f}s")
            return result
            
        except Exception as e:
            self.current_stage = WorkflowStage.FAILED
            self.logger.error(f"Workflow {self.workflow_id} failed at stage {self.current_stage}: {e}")
            raise
    
    async def _execute_stage(self, stage: WorkflowStage, func, *args) -> Any:
        """Execute a workflow stage with timing and error handling"""
        stage_start = time.time()
        self.current_stage = stage
        
        self.logger.info(f"Executing stage: {stage.value}")
        
        try:
            result = await func(*args)
            stage_time = time.time() - stage_start
            
            self.stage_results[stage.value] = result
            self.stage_times[stage] = stage_time
            
            self.logger.info(f"Stage {stage.value} completed in {stage_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Stage {stage.value} failed: {e}")
            self.issues.append(f"Stage {stage.value} failed: {str(e)}")
            raise
    
    async def _validate_inputs(self, workflow_input: WorkflowInput) -> Dict[str, Any]:
        """Validate input files and parameters"""
        validation_result = {
            "valid_pdfs": [],
            "valid_images": [],
            "invalid_files": [],
            "warnings": []
        }
        
        # Validate PDF files
        for pdf_path in workflow_input.pdf_files:
            if not pdf_path.exists():
                validation_result["invalid_files"].append(str(pdf_path))
                continue
                
            if pdf_path.suffix.lower() != '.pdf':
                validation_result["invalid_files"].append(f"{pdf_path}: Not a PDF file")
                continue
                
            # Check file size
            size_mb = pdf_path.stat().st_size / (1024 * 1024)
            if size_mb > 100:  # Large file warning
                validation_result["warnings"].append(f"{pdf_path}: Large file ({size_mb:.1f}MB)")
            
            validation_result["valid_pdfs"].append(pdf_path)
        
        # Validate image files
        supported_formats = settings.processing.supported_formats
        for img_path in workflow_input.image_files:
            if not img_path.exists():
                validation_result["invalid_files"].append(str(img_path))
                continue
                
            if img_path.suffix.lower() not in supported_formats:
                validation_result["invalid_files"].append(f"{img_path}: Unsupported format")
                continue
                
            # Check file size
            size_mb = img_path.stat().st_size / (1024 * 1024)
            if size_mb > settings.processing.max_image_size_mb:
                validation_result["invalid_files"].append(f"{img_path}: File too large ({size_mb:.1f}MB)")
                continue
            
            validation_result["valid_images"].append(img_path)
        
        # Check if we have any valid inputs
        if not validation_result["valid_pdfs"] and not validation_result["valid_images"]:
            raise ValueError("No valid input files found")
        
        if validation_result["invalid_files"]:
            self.issues.extend(validation_result["invalid_files"])
        
        return validation_result
    
    async def _process_pdfs(self, pdf_files: List[Path]) -> List[PDFProcessingResult]:
        """Process all PDF files"""
        results = []
        
        for pdf_path in pdf_files:
            try:
                self.logger.info(f"Processing PDF: {pdf_path}")
                result = self.pdf_processor.process_pdf(pdf_path)
                results.append(result)
                
                # Save intermediate results if configured
                if settings.workflow.save_intermediate_results:
                    output_dir = settings.get_directories()['data_processed']
                    self.pdf_processor.save_processing_result(result, output_dir)
                    
            except Exception as e:
                self.logger.error(f"Error processing PDF {pdf_path}: {e}")
                self.issues.append(f"PDF processing failed for {pdf_path}: {str(e)}")
                
                if not settings.workflow.continue_on_error:
                    raise
        
        return results
    
    async def _process_images(self, image_files: List[Path]) -> List[ProcessedImage]:
        """Process all image files"""
        results = []
        
        for img_path in image_files:
            try:
                self.logger.info(f"Processing image: {img_path}")
                result = self.image_processor.process_image(img_path)
                results.append(result)
                
                # Save intermediate results if configured
                if settings.workflow.save_intermediate_results:
                    output_dir = settings.get_directories()['data_processed']
                    self.image_processor.save_processing_result(result, output_dir)
                    
            except Exception as e:
                self.logger.error(f"Error processing image {img_path}: {e}")
                self.issues.append(f"Image processing failed for {img_path}: {str(e)}")
                
                if not settings.workflow.continue_on_error:
                    raise
        
        return results
    
    async def _analyze_content(self, processing_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze processed content using LLMs"""
        pdf_results = processing_results["pdf_results"]
        image_results = processing_results["image_results"]
        
        analysis_result = {
            "document_analysis": [],
            "image_classifications": [],
            "pxrd_content_found": False,
            "confidence_scores": []
        }
        
        # Analyze PDF content
        for pdf_result in pdf_results:
            try:
                # Combine all extracted text
                full_text = " ".join([text.content for text in pdf_result.extracted_texts])
                
                # Analyze with LLM
                llm_response = await self.llm_client.analyze_document(
                    full_text, 
                    provider=LLMProvider.ANTHROPIC
                )
                
                analysis_result["document_analysis"].append({
                    "file_path": pdf_result.file_path,
                    "llm_response": llm_response,
                    "quality_score": pdf_result.quality_score
                })
                
                analysis_result["confidence_scores"].append(llm_response.confidence)
                
                # Check if PXRD content found
                try:
                    parsed_response = json.loads(llm_response.content)
                    if parsed_response.get("overall_relevance", 0) > 0.5:
                        analysis_result["pxrd_content_found"] = True
                except json.JSONDecodeError:
                    self.logger.warning("Could not parse document analysis response")
                    
            except Exception as e:
                self.logger.error(f"Document analysis failed: {e}")
                self.issues.append(f"Document analysis failed: {str(e)}")
        
        # Classify images
        for img_result in image_results:
            try:
                # Use original image data for classification
                with open(img_result.file_path, 'rb') as f:
                    image_data = f.read()
                
                llm_response = await self.llm_client.classify_image(
                    image_data,
                    provider=LLMProvider.OPENAI
                )
                
                analysis_result["image_classifications"].append({
                    "file_path": img_result.file_path,
                    "llm_response": llm_response,
                    "quality_level": img_result.quality_level.value,
                    "pattern_analysis": img_result.pattern_analysis
                })
                
                analysis_result["confidence_scores"].append(llm_response.confidence)
                
                # Check if PXRD pattern found
                try:
                    parsed_response = json.loads(llm_response.content)
                    if parsed_response.get("is_pxrd_pattern", False):
                        analysis_result["pxrd_content_found"] = True
                except json.JSONDecodeError:
                    self.logger.warning("Could not parse image classification response")
                    
            except Exception as e:
                self.logger.error(f"Image classification failed: {e}")
                self.issues.append(f"Image classification failed: {str(e)}")
        
        return analysis_result
    
    async def _extract_data(self, content_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Extract numerical data from analyzed content"""
        extraction_result = {
            "extracted_datasets": [],
            "confidence_scores": [],
            "extraction_issues": []
        }
        
        # Extract from documents
        for doc_analysis in content_analysis["document_analysis"]:
            try:
                # Parse the document analysis to find PXRD sections
                llm_response = doc_analysis["llm_response"]
                parsed_analysis = json.loads(llm_response.content)
                
                # If PXRD sections found, extract data
                if parsed_analysis.get("pxrd_sections"):
                    for section in parsed_analysis["pxrd_sections"]:
                        if section["relevance_score"] > 0.6:
                            # Extract data from this section
                            data_response = await self.llm_client.extract_data(
                                section["content"],
                                provider=LLMProvider.ANTHROPIC
                            )
                            
                            extraction_result["extracted_datasets"].append({
                                "source_file": doc_analysis["file_path"],
                                "source_section": section["section_title"],
                                "data_response": data_response,
                                "extraction_confidence": data_response.confidence
                            })
                            
                            extraction_result["confidence_scores"].append(data_response.confidence)
                            
            except Exception as e:
                error_msg = f"Data extraction from document failed: {str(e)}"
                self.logger.error(error_msg)
                extraction_result["extraction_issues"].append(error_msg)
        
        # Extract from images
        for img_classification in content_analysis["image_classifications"]:
            try:
                parsed_classification = json.loads(img_classification["llm_response"].content)
                
                # If classified as PXRD pattern, extract data
                if parsed_classification.get("is_pxrd_pattern", False):
                    with open(img_classification["file_path"], 'rb') as f:
                        image_data = f.read()
                    
                    data_response = await self.llm_client.extract_data(
                        image_data,
                        provider=LLMProvider.OPENAI
                    )
                    
                    extraction_result["extracted_datasets"].append({
                        "source_file": img_classification["file_path"],
                        "source_section": "PXRD Pattern Image",
                        "data_response": data_response,
                        "extraction_confidence": data_response.confidence
                    })
                    
                    extraction_result["confidence_scores"].append(data_response.confidence)
                    
            except Exception as e:
                error_msg = f"Data extraction from image failed: {str(e)}"
                self.logger.error(error_msg)
                extraction_result["extraction_issues"].append(error_msg)
        
        return extraction_result
    
    async def _validate_extracted_data(self, extracted_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate extracted data for consistency and accuracy"""
        validation_result = {
            "validated_datasets": [],
            "validation_issues": [],
            "overall_confidence": 0.0,
            "requires_human_review": False
        }
        
        confidence_scores = []
        
        for dataset in extracted_data["extracted_datasets"]:
            try:
                # Parse extracted data
                data_response = dataset["data_response"]
                parsed_data = json.loads(data_response.content)
                
                # Validate with LLM
                validation_response = await self.llm_client.validate_data(
                    parsed_data,
                    provider=LLMProvider.ANTHROPIC
                )
                
                validation_result["validated_datasets"].append({
                    "original_dataset": dataset,
                    "validation_response": validation_response,
                    "validation_confidence": validation_response.confidence
                })
                
                confidence_scores.append(validation_response.confidence)
                
                # Check if validation passed
                try:
                    parsed_validation = json.loads(validation_response.content)
                    if not parsed_validation.get("validation_passed", False):
                        validation_result["validation_issues"].append({
                            "source": dataset["source_file"],
                            "issues": parsed_validation.get("inconsistencies_found", [])
                        })
                except json.JSONDecodeError:
                    validation_result["validation_issues"].append({
                        "source": dataset["source_file"],
                        "issues": ["Could not parse validation response"]
                    })
                
            except Exception as e:
                error_msg = f"Validation failed for dataset from {dataset['source_file']}: {str(e)}"
                self.logger.error(error_msg)
                validation_result["validation_issues"].append({
                    "source": dataset["source_file"],
                    "issues": [error_msg]
                })
        
        # Calculate overall confidence
        if confidence_scores:
            validation_result["overall_confidence"] = sum(confidence_scores) / len(confidence_scores)
        
        # Determine if human review is needed
        validation_result["requires_human_review"] = (
            validation_result["overall_confidence"] < self.auto_approve_threshold or
            len(validation_result["validation_issues"]) > 0
        )
        
        return validation_result
    
    def _requires_human_review(self, validation_result: Dict[str, Any]) -> bool:
        """Determine if human review is required"""
        if not self.require_human_validation:
            return False
        
        return validation_result.get("requires_human_review", False)
    
    async def _conduct_human_review(self, validation_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Conduct human-in-the-loop review"""
        # This would integrate with the human validation system
        # For now, return mock validation
        
        self.logger.info("Human review required - initiating validation process")
        
        # Mock human validation result
        await asyncio.sleep(1)  # Simulate human review time
        
        return [{
            "reviewer": "mock_reviewer",
            "review_time": time.time(),
            "approved": True,
            "confidence": 0.85,
            "comments": "Mock human validation - approved with minor concerns",
            "suggested_corrections": []
        }]
    
    async def _perform_scientific_analysis(self, analysis_input: Dict[str, Any]) -> Dict[str, Any]:
        """Perform comprehensive scientific analysis"""
        validation_result = analysis_input["validation_result"]
        human_input = analysis_input["human_input"]
        
        scientific_analysis = {
            "phase_identifications": [],
            "structural_analyses": [],
            "quality_assessments": [],
            "literature_comparisons": [],
            "confidence_scores": []
        }
        
        for validated_dataset in validation_result["validated_datasets"]:
            try:
                # Extract validated data
                validation_response = validated_dataset["validation_response"]
                parsed_validation = json.loads(validation_response.content)
                
                # Only analyze if validation passed or human approved
                should_analyze = (
                    parsed_validation.get("validation_passed", False) or
                    any(review.get("approved", False) for review in human_input)
                )
                
                if should_analyze:
                    # Perform scientific analysis
                    analysis_response = await self.llm_client.analyze_scientifically(
                        parsed_validation,
                        provider=LLMProvider.ANTHROPIC
                    )
                    
                    scientific_analysis["phase_identifications"].append({
                        "source": validated_dataset["original_dataset"]["source_file"],
                        "analysis": analysis_response
                    })
                    
                    scientific_analysis["confidence_scores"].append(analysis_response.confidence)
                    
            except Exception as e:
                self.logger.error(f"Scientific analysis failed: {e}")
                self.issues.append(f"Scientific analysis failed: {str(e)}")
        
        return scientific_analysis
    
    async def _generate_report(self, all_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate final comprehensive report"""
        
        report = {
            "workflow_summary": {
                "workflow_id": self.workflow_id,
                "processing_date": time.time(),
                "input_files": {
                    "pdfs": len(all_results["pdf_results"]),
                    "images": len(all_results["image_results"])
                },
                "stages_completed": list(self.stage_times.keys()),
                "total_processing_time": sum(self.stage_times.values())
            },
            "content_analysis_summary": all_results["content_analysis"],
            "data_extraction_summary": all_results["extracted_data"],
            "validation_summary": all_results["validation_result"],
            "scientific_findings": all_results["scientific_analysis"],
            "quality_assessment": {
                "overall_confidence": self._calculate_overall_confidence(all_results),
                "issues_identified": self.issues,
                "human_validations": all_results["human_validations"]
            },
            "recommendations": self._generate_recommendations(all_results)
        }
        
        return report
    
    def _calculate_final_scores(self) -> Tuple[float, float]:
        """Calculate final quality and confidence scores"""
        # This would be a comprehensive scoring algorithm
        # For now, simple averaging
        
        all_confidences = []
        
        # Collect confidence scores from all stages
        for stage_result in self.stage_results.values():
            if isinstance(stage_result, dict) and "confidence_scores" in stage_result:
                all_confidences.extend(stage_result["confidence_scores"])
        
        if all_confidences:
            confidence = sum(all_confidences) / len(all_confidences)
        else:
            confidence = 0.5
        
        # Quality score based on issues and confidence
        quality_score = confidence
        if self.issues:
            quality_score *= (1.0 - min(0.5, len(self.issues) * 0.1))
        
        return quality_score, confidence
    
    def _calculate_overall_confidence(self, all_results: Dict[str, Any]) -> float:
        """Calculate overall confidence from all results"""
        confidence_scores = []
        
        # Extract confidence from scientific analysis
        if "scientific_analysis" in all_results:
            confidence_scores.extend(all_results["scientific_analysis"].get("confidence_scores", []))
        
        # Extract confidence from validation
        if "validation_result" in all_results:
            confidence_scores.append(all_results["validation_result"].get("overall_confidence", 0.5))
        
        return sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.5
    
    def _generate_recommendations(self, all_results: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on analysis results"""
        recommendations = []
        
        # Check overall confidence
        overall_confidence = self._calculate_overall_confidence(all_results)
        
        if overall_confidence < 0.7:
            recommendations.append("Consider manual review of results due to low confidence")
        
        if len(self.issues) > 3:
            recommendations.append("Multiple processing issues detected - consider re-processing with different parameters")
        
        # Check validation issues
        validation_issues = all_results.get("validation_result", {}).get("validation_issues", [])
        if validation_issues:
            recommendations.append("Validation inconsistencies found - verify data manually")
        
        # Check if PXRD content was found
        content_analysis = all_results.get("content_analysis", {})
        if not content_analysis.get("pxrd_content_found", False):
            recommendations.append("No PXRD content detected - verify input documents contain diffraction data")
        
        if not recommendations:
            recommendations.append("Analysis completed successfully with high confidence")
        
        return recommendations
    
    async def _save_workflow_result(self, result: WorkflowResult):
        """Save complete workflow result to file"""
        output_dir = settings.get_directories()['data_output']
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename
        filename = f"workflow_result_{result.workflow_id}.json"
        output_path = output_dir / filename
        
        # Convert result to serializable format
        result_dict = {
            "workflow_id": result.workflow_id,
            "input_files": {
                "pdf_files": [str(p) for p in result.input_files.pdf_files],
                "image_files": [str(p) for p in result.input_files.image_files],
                "metadata": result.input_files.metadata
            },
            "final_analysis": result.final_analysis,
            "quality_score": result.quality_score,
            "confidence": result.confidence,
            "issues": result.issues,
            "processing_time": result.processing_time,
            "stage_times": {stage.value: time_val for stage, time_val in result.stage_times.items()},
            "human_validations": result.human_validations
        }
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(result_dict, f, indent=2, default=str)
        
        self.logger.info(f"Workflow result saved to {output_path}")
        
        return output_path