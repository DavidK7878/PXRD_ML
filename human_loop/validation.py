"""
Human-in-the-Loop Validation System for PXRD Analysis
Provides interfaces and workflows for human expert validation
"""
import logging
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import asyncio

from config import settings


class ValidationStatus(Enum):
    """Status of validation tasks"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    REJECTED = "rejected"
    ESCALATED = "escalated"


class ValidationPriority(Enum):
    """Priority levels for validation tasks"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class ValidationTask:
    """Container for validation task data"""
    task_id: str
    task_type: str
    priority: ValidationPriority
    data_to_validate: Dict[str, Any]
    context: Dict[str, Any]
    created_time: float
    assigned_reviewer: Optional[str] = None
    status: ValidationStatus = ValidationStatus.PENDING
    deadline: Optional[float] = None
    validation_result: Optional[Dict[str, Any]] = None
    reviewer_notes: str = ""
    confidence_before: float = 0.0
    confidence_after: float = 0.0


@dataclass
class ValidationResult:
    """Result of human validation"""
    task_id: str
    reviewer_id: str
    approved: bool
    confidence: float
    corrections: Dict[str, Any]
    comments: str
    time_spent: float
    review_timestamp: float


class HumanValidator:
    """
    Human-in-the-loop validation system for PXRD analysis results
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.pending_tasks = {}
        self.completed_tasks = {}
        self.reviewers = {}
        
        # Load reviewer database
        self._load_reviewers()
        
        # Initialize validation interfaces
        self.validation_interfaces = {
            "document_analysis": self._validate_document_analysis,
            "image_classification": self._validate_image_classification,
            "data_extraction": self._validate_data_extraction,
            "scientific_analysis": self._validate_scientific_analysis
        }
        
    def _load_reviewers(self):
        """Load reviewer information and capabilities"""
        # In a real system, this would load from a database
        self.reviewers = {
            "expert_1": {
                "name": "Dr. Jane Smith",
                "expertise": ["pxrd", "crystallography", "materials"],
                "availability": "available",
                "workload": 0,
                "rating": 4.8
            },
            "expert_2": {
                "name": "Prof. John Doe",
                "expertise": ["xrd", "phase_identification", "structure"],
                "availability": "busy",
                "workload": 3,
                "rating": 4.9
            }
        }
    
    async def create_validation_task(self, task_type: str, data_to_validate: Dict[str, Any],
                                   context: Dict[str, Any], priority: ValidationPriority = ValidationPriority.MEDIUM) -> ValidationTask:
        """
        Create a new validation task for human review
        
        Args:
            task_type: Type of validation needed
            data_to_validate: Data requiring validation
            context: Additional context for reviewer
            priority: Task priority level
            
        Returns:
            ValidationTask object
        """
        task_id = f"val_{task_type}_{int(time.time())}"
        
        # Calculate deadline based on priority
        deadline = self._calculate_deadline(priority)
        
        # Determine confidence before validation
        confidence_before = context.get("confidence", 0.5)
        
        task = ValidationTask(
            task_id=task_id,
            task_type=task_type,
            priority=priority,
            data_to_validate=data_to_validate,
            context=context,
            created_time=time.time(),
            deadline=deadline,
            confidence_before=confidence_before
        )
        
        # Assign reviewer
        assigned_reviewer = self._assign_reviewer(task_type, priority)
        if assigned_reviewer:
            task.assigned_reviewer = assigned_reviewer
            task.status = ValidationStatus.IN_PROGRESS
        
        self.pending_tasks[task_id] = task
        
        self.logger.info(f"Created validation task {task_id} assigned to {assigned_reviewer}")
        
        # Save task for persistence
        await self._save_task(task)
        
        return task
    
    def _calculate_deadline(self, priority: ValidationPriority) -> float:
        """Calculate deadline based on priority and settings"""
        base_hours = settings.validation.max_review_time_hours
        
        priority_multipliers = {
            ValidationPriority.CRITICAL: 0.25,  # 25% of base time
            ValidationPriority.HIGH: 0.5,      # 50% of base time
            ValidationPriority.MEDIUM: 1.0,    # Full base time
            ValidationPriority.LOW: 2.0        # Double base time
        }
        
        multiplier = priority_multipliers.get(priority, 1.0)
        deadline_hours = base_hours * multiplier
        
        return time.time() + (deadline_hours * 3600)
    
    def _assign_reviewer(self, task_type: str, priority: ValidationPriority) -> Optional[str]:
        """
        Assign the most appropriate reviewer for a task
        
        Args:
            task_type: Type of validation task
            priority: Task priority
            
        Returns:
            Reviewer ID or None if no reviewer available
        """
        # Find reviewers with relevant expertise
        suitable_reviewers = []
        
        for reviewer_id, reviewer_info in self.reviewers.items():
            if reviewer_info["availability"] == "available":
                # Check if reviewer has relevant expertise
                expertise_match = False
                for expertise in reviewer_info["expertise"]:
                    if expertise.lower() in task_type.lower():
                        expertise_match = True
                        break
                
                if expertise_match or "general" in reviewer_info["expertise"]:
                    suitable_reviewers.append((reviewer_id, reviewer_info))
        
        if not suitable_reviewers:
            self.logger.warning(f"No available reviewers for task type {task_type}")
            return None
        
        # Sort by workload and rating
        suitable_reviewers.sort(key=lambda x: (x[1]["workload"], -x[1]["rating"]))
        
        # Assign to best available reviewer
        selected_reviewer = suitable_reviewers[0][0]
        self.reviewers[selected_reviewer]["workload"] += 1
        
        return selected_reviewer
    
    async def submit_validation(self, task_id: str, reviewer_id: str,
                              approved: bool, confidence: float,
                              corrections: Dict[str, Any] = None,
                              comments: str = "") -> ValidationResult:
        """
        Submit validation result from human reviewer
        
        Args:
            task_id: ID of validation task
            reviewer_id: ID of reviewer submitting validation
            approved: Whether the data is approved
            confidence: Reviewer's confidence in the data
            corrections: Any corrections to be applied
            comments: Reviewer comments
            
        Returns:
            ValidationResult object
        """
        if task_id not in self.pending_tasks:
            raise ValueError(f"Task {task_id} not found")
        
        task = self.pending_tasks[task_id]
        
        if task.assigned_reviewer != reviewer_id:
            raise ValueError(f"Task {task_id} not assigned to reviewer {reviewer_id}")
        
        # Calculate time spent
        time_spent = time.time() - task.created_time
        
        # Create validation result
        result = ValidationResult(
            task_id=task_id,
            reviewer_id=reviewer_id,
            approved=approved,
            confidence=confidence,
            corrections=corrections or {},
            comments=comments,
            time_spent=time_spent,
            review_timestamp=time.time()
        )
        
        # Update task
        task.status = ValidationStatus.COMPLETED if approved else ValidationStatus.REJECTED
        task.validation_result = {
            "approved": approved,
            "confidence": confidence,
            "corrections": corrections or {},
            "comments": comments,
            "reviewer": reviewer_id
        }
        task.confidence_after = confidence
        task.reviewer_notes = comments
        
        # Move task to completed
        self.completed_tasks[task_id] = task
        del self.pending_tasks[task_id]
        
        # Update reviewer workload
        if reviewer_id in self.reviewers:
            self.reviewers[reviewer_id]["workload"] -= 1
        
        self.logger.info(f"Validation completed for task {task_id} by {reviewer_id}: {'Approved' if approved else 'Rejected'}")
        
        # Save result
        await self._save_validation_result(result)
        
        return result
    
    async def get_validation_interface(self, task_id: str) -> Dict[str, Any]:
        """
        Get validation interface data for a specific task
        
        Args:
            task_id: ID of validation task
            
        Returns:
            Interface data for frontend display
        """
        if task_id not in self.pending_tasks:
            raise ValueError(f"Task {task_id} not found")
        
        task = self.pending_tasks[task_id]
        
        # Get task-specific interface
        if task.task_type in self.validation_interfaces:
            interface_data = await self.validation_interfaces[task.task_type](task)
        else:
            interface_data = await self._default_validation_interface(task)
        
        # Add common interface elements
        interface_data.update({
            "task_id": task.task_id,
            "task_type": task.task_type,
            "priority": task.priority.value,
            "deadline": task.deadline,
            "time_remaining": max(0, task.deadline - time.time()) if task.deadline else None,
            "confidence_before": task.confidence_before,
            "context": task.context
        })
        
        return interface_data
    
    async def _validate_document_analysis(self, task: ValidationTask) -> Dict[str, Any]:
        """Create validation interface for document analysis tasks"""
        data = task.data_to_validate
        
        return {
            "interface_type": "document_analysis",
            "title": "Document Analysis Validation",
            "description": "Please review the automated analysis of the research document",
            "data_sections": [
                {
                    "title": "Identified PXRD Sections",
                    "type": "text_sections",
                    "content": data.get("pxrd_sections", []),
                    "validation_fields": [
                        {"name": "relevance_correct", "type": "boolean", "label": "Is the relevance assessment correct?"},
                        {"name": "keywords_accurate", "type": "boolean", "label": "Are the identified keywords accurate?"},
                        {"name": "missed_sections", "type": "text", "label": "Any important sections missed?"}
                    ]
                },
                {
                    "title": "Overall Relevance",
                    "type": "score_validation",
                    "content": data.get("overall_relevance", 0),
                    "validation_fields": [
                        {"name": "relevance_score", "type": "slider", "range": [0, 1], "label": "Correct relevance score"},
                        {"name": "reasoning", "type": "textarea", "label": "Reasoning for score adjustment"}
                    ]
                }
            ],
            "validation_questions": [
                "Does this document contain genuine PXRD data or discussion?",
                "Are there any sections that discuss X-ray diffraction that were missed?",
                "Is the confidence level appropriate for this analysis?"
            ]
        }
    
    async def _validate_image_classification(self, task: ValidationTask) -> Dict[str, Any]:
        """Create validation interface for image classification tasks"""
        data = task.data_to_validate
        context = task.context
        
        return {
            "interface_type": "image_classification",
            "title": "PXRD Pattern Classification Validation",
            "description": "Please verify the automated classification of this image",
            "image_data": {
                "file_path": context.get("image_path"),
                "classification": data.get("is_pxrd_pattern"),
                "confidence": data.get("pattern_confidence"),
                "characteristics": data.get("pattern_characteristics", {})
            },
            "validation_fields": [
                {
                    "name": "correct_classification",
                    "type": "radio",
                    "options": ["Correct PXRD", "Incorrect - Not PXRD", "Incorrect - Different Pattern Type"],
                    "label": "Classification Assessment"
                },
                {
                    "name": "pattern_quality",
                    "type": "select",
                    "options": ["Excellent", "Good", "Acceptable", "Poor", "Unusable"],
                    "label": "Pattern Quality Assessment"
                },
                {
                    "name": "alternative_classification",
                    "type": "text",
                    "label": "If incorrect, what type of pattern is this?"
                }
            ],
            "validation_questions": [
                "Is this genuinely a powder X-ray diffraction pattern?",
                "Is the pattern quality sufficient for analysis?",
                "Are there any obvious artifacts or issues with the image?"
            ]
        }
    
    async def _validate_data_extraction(self, task: ValidationTask) -> Dict[str, Any]:
        """Create validation interface for data extraction tasks"""
        data = task.data_to_validate
        
        return {
            "interface_type": "data_extraction",
            "title": "PXRD Data Extraction Validation",
            "description": "Please verify the extracted numerical data",
            "extracted_data": {
                "peak_data": data.get("peak_data", []),
                "crystal_info": data.get("crystal_info", {}),
                "measurement_conditions": data.get("measurement_conditions", {})
            },
            "validation_sections": [
                {
                    "title": "Peak Data Validation",
                    "type": "table_validation",
                    "data": data.get("peak_data", []),
                    "columns": ["two_theta", "intensity", "d_spacing", "miller_indices"],
                    "validation_fields": [
                        {"name": "peaks_accurate", "type": "boolean", "label": "Are peak positions accurate?"},
                        {"name": "intensities_reasonable", "type": "boolean", "label": "Are intensities reasonable?"},
                        {"name": "missing_peaks", "type": "number", "label": "Number of missing major peaks"}
                    ]
                }
            ],
            "validation_questions": [
                "Do the extracted 2θ values match the visible peaks?",
                "Are the intensity values proportionally correct?",
                "Is the d-spacing calculation accurate?",
                "Are there any major peaks that were missed?"
            ]
        }
    
    async def _validate_scientific_analysis(self, task: ValidationTask) -> Dict[str, Any]:
        """Create validation interface for scientific analysis tasks"""
        data = task.data_to_validate
        
        return {
            "interface_type": "scientific_analysis",
            "title": "Scientific Analysis Validation",
            "description": "Please review the scientific interpretation and conclusions",
            "analysis_sections": [
                {
                    "title": "Phase Identification",
                    "content": data.get("phase_identification", {}),
                    "validation_fields": [
                        {"name": "phase_correct", "type": "boolean", "label": "Is the phase identification correct?"},
                        {"name": "alternative_phases", "type": "text", "label": "Alternative phase suggestions"},
                        {"name": "confidence_assessment", "type": "slider", "range": [0, 1], "label": "Confidence in phase ID"}
                    ]
                },
                {
                    "title": "Structural Analysis",
                    "content": data.get("structural_analysis", {}),
                    "validation_fields": [
                        {"name": "calculations_correct", "type": "boolean", "label": "Are calculations correct?"},
                        {"name": "methods_appropriate", "type": "boolean", "label": "Are methods appropriate?"},
                        {"name": "uncertainty_reasonable", "type": "boolean", "label": "Are uncertainties reasonable?"}
                    ]
                }
            ],
            "validation_questions": [
                "Are the phase identification results scientifically sound?",
                "Are the calculation methods appropriate for this data?",
                "Do the conclusions match the data quality and limitations?",
                "Are uncertainties properly estimated and reported?"
            ]
        }
    
    async def _default_validation_interface(self, task: ValidationTask) -> Dict[str, Any]:
        """Default validation interface for unspecified task types"""
        return {
            "interface_type": "generic",
            "title": f"{task.task_type.title()} Validation",
            "description": "Please review the automated analysis results",
            "data_display": task.data_to_validate,
            "validation_fields": [
                {"name": "approved", "type": "boolean", "label": "Approve this analysis?"},
                {"name": "confidence", "type": "slider", "range": [0, 1], "label": "Confidence level"},
                {"name": "comments", "type": "textarea", "label": "Comments and suggestions"}
            ]
        }
    
    async def get_pending_tasks(self, reviewer_id: Optional[str] = None) -> List[ValidationTask]:
        """
        Get list of pending validation tasks
        
        Args:
            reviewer_id: Filter by assigned reviewer (optional)
            
        Returns:
            List of pending validation tasks
        """
        tasks = list(self.pending_tasks.values())
        
        if reviewer_id:
            tasks = [task for task in tasks if task.assigned_reviewer == reviewer_id]
        
        # Sort by priority and deadline
        priority_order = {
            ValidationPriority.CRITICAL: 0,
            ValidationPriority.HIGH: 1,
            ValidationPriority.MEDIUM: 2,
            ValidationPriority.LOW: 3
        }
        
        tasks.sort(key=lambda t: (
            priority_order.get(t.priority, 99),
            t.deadline or float('inf'),
            t.created_time
        ))
        
        return tasks
    
    async def escalate_task(self, task_id: str, reason: str) -> bool:
        """
        Escalate a validation task to senior reviewer
        
        Args:
            task_id: Task to escalate
            reason: Reason for escalation
            
        Returns:
            True if escalation successful
        """
        if task_id not in self.pending_tasks:
            return False
        
        task = self.pending_tasks[task_id]
        task.status = ValidationStatus.ESCALATED
        task.priority = ValidationPriority.HIGH  # Escalated tasks get high priority
        task.context["escalation_reason"] = reason
        task.context["escalated_at"] = time.time()
        
        # Reassign to senior reviewer
        senior_reviewer = self._find_senior_reviewer(task.task_type)
        if senior_reviewer:
            # Release current reviewer
            if task.assigned_reviewer and task.assigned_reviewer in self.reviewers:
                self.reviewers[task.assigned_reviewer]["workload"] -= 1
            
            # Assign to senior reviewer
            task.assigned_reviewer = senior_reviewer
            self.reviewers[senior_reviewer]["workload"] += 1
        
        self.logger.info(f"Task {task_id} escalated to {senior_reviewer}: {reason}")
        return True
    
    def _find_senior_reviewer(self, task_type: str) -> Optional[str]:
        """Find the most senior available reviewer for escalation"""
        senior_reviewers = [
            (reviewer_id, info) for reviewer_id, info in self.reviewers.items()
            if info["rating"] >= 4.8 and info["availability"] == "available"
        ]
        
        if not senior_reviewers:
            return None
        
        # Return highest rated reviewer with lowest workload
        senior_reviewers.sort(key=lambda x: (-x[1]["rating"], x[1]["workload"]))
        return senior_reviewers[0][0]
    
    async def _save_task(self, task: ValidationTask):
        """Save validation task to persistent storage"""
        # In a real system, this would save to database
        # For now, save to file
        
        output_dir = settings.get_directories()['data_processed'] / "validation_tasks"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        task_data = {
            "task_id": task.task_id,
            "task_type": task.task_type,
            "priority": task.priority.value,
            "data_to_validate": task.data_to_validate,
            "context": task.context,
            "created_time": task.created_time,
            "assigned_reviewer": task.assigned_reviewer,
            "status": task.status.value,
            "deadline": task.deadline,
            "confidence_before": task.confidence_before
        }
        
        with open(output_dir / f"{task.task_id}.json", 'w') as f:
            json.dump(task_data, f, indent=2)
    
    async def _save_validation_result(self, result: ValidationResult):
        """Save validation result to persistent storage"""
        output_dir = settings.get_directories()['data_processed'] / "validation_results"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result_data = {
            "task_id": result.task_id,
            "reviewer_id": result.reviewer_id,
            "approved": result.approved,
            "confidence": result.confidence,
            "corrections": result.corrections,
            "comments": result.comments,
            "time_spent": result.time_spent,
            "review_timestamp": result.review_timestamp
        }
        
        with open(output_dir / f"result_{result.task_id}.json", 'w') as f:
            json.dump(result_data, f, indent=2)
    
    def get_validation_statistics(self) -> Dict[str, Any]:
        """Get validation system statistics"""
        total_tasks = len(self.pending_tasks) + len(self.completed_tasks)
        completed_count = len(self.completed_tasks)
        
        # Calculate average review time
        if self.completed_tasks:
            total_time = sum(
                task.validation_result.get("time_spent", 0) 
                for task in self.completed_tasks.values()
                if task.validation_result
            )
            avg_review_time = total_time / len(self.completed_tasks) / 3600  # Convert to hours
        else:
            avg_review_time = 0
        
        # Calculate approval rate
        approved_count = sum(
            1 for task in self.completed_tasks.values()
            if task.validation_result and task.validation_result.get("approved", False)
        )
        approval_rate = approved_count / completed_count if completed_count > 0 else 0
        
        return {
            "total_tasks": total_tasks,
            "pending_tasks": len(self.pending_tasks),
            "completed_tasks": completed_count,
            "approval_rate": approval_rate,
            "average_review_time_hours": avg_review_time,
            "active_reviewers": len([r for r in self.reviewers.values() if r["availability"] == "available"]),
            "total_reviewers": len(self.reviewers)
        }