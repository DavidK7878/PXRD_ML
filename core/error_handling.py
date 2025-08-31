"""
Error Handling Framework for PXRD Analysis Workflow
Comprehensive error handling with recovery strategies and user-friendly messages
"""
import logging
import traceback
import time
from typing import Dict, Any, Optional, List, Callable, Union
from dataclasses import dataclass
from enum import Enum
import functools
import asyncio

from .logging_config import log_exception, get_logger, LogCategory


class ErrorSeverity(Enum):
    """Error severity levels"""
    LOW = "low"           # Minor issues that don't affect results
    MEDIUM = "medium"     # Issues that may affect quality
    HIGH = "high"         # Issues that significantly impact results
    CRITICAL = "critical" # Issues that prevent completion


class ErrorCategory(Enum):
    """Categories of errors in the system"""
    INPUT_VALIDATION = "input_validation"
    FILE_PROCESSING = "file_processing"
    LLM_API = "llm_api"
    DATA_EXTRACTION = "data_extraction"
    ANALYSIS = "analysis"
    VALIDATION = "validation"
    OUTPUT_GENERATION = "output_generation"
    SYSTEM = "system"
    AUTHENTICATION = "authentication"
    RATE_LIMITING = "rate_limiting"
    NETWORK = "network"


class RecoveryAction(Enum):
    """Available recovery actions"""
    RETRY = "retry"
    SKIP = "skip"
    FALLBACK = "fallback"
    USER_INPUT = "user_input"
    ABORT = "abort"
    CONTINUE = "continue"


@dataclass
class ErrorContext:
    """Context information for errors"""
    workflow_id: Optional[str] = None
    component: Optional[str] = None
    operation: Optional[str] = None
    file_path: Optional[str] = None
    user_id: Optional[str] = None
    additional_data: Dict[str, Any] = None


@dataclass
class RecoveryStrategy:
    """Strategy for recovering from errors"""
    action: RecoveryAction
    max_retries: int = 0
    retry_delay: float = 1.0
    fallback_method: Optional[Callable] = None
    user_message: Optional[str] = None
    auto_approve_threshold: float = 0.0


@dataclass
class PXRDError:
    """Structured error information"""
    error_id: str
    timestamp: float
    category: ErrorCategory
    severity: ErrorSeverity
    message: str
    technical_message: str
    context: ErrorContext
    original_exception: Optional[Exception]
    recovery_strategy: Optional[RecoveryStrategy]
    stack_trace: Optional[str]
    resolved: bool = False
    resolution_notes: Optional[str] = None


class PXRDAnalysisException(Exception):
    """Base exception for PXRD analysis errors"""
    
    def __init__(self, message: str, category: ErrorCategory = ErrorCategory.SYSTEM,
                 severity: ErrorSeverity = ErrorSeverity.MEDIUM,
                 context: ErrorContext = None, recovery_strategy: RecoveryStrategy = None):
        super().__init__(message)
        self.category = category
        self.severity = severity
        self.context = context or ErrorContext()
        self.recovery_strategy = recovery_strategy
        self.timestamp = time.time()


class InputValidationError(PXRDAnalysisException):
    """Error in input validation"""
    def __init__(self, message: str, **kwargs):
        super().__init__(message, category=ErrorCategory.INPUT_VALIDATION, **kwargs)


class FileProcessingError(PXRDAnalysisException):
    """Error in file processing"""
    def __init__(self, message: str, **kwargs):
        super().__init__(message, category=ErrorCategory.FILE_PROCESSING, **kwargs)


class LLMAPIError(PXRDAnalysisException):
    """Error in LLM API calls"""
    def __init__(self, message: str, **kwargs):
        super().__init__(message, category=ErrorCategory.LLM_API, **kwargs)


class DataExtractionError(PXRDAnalysisException):
    """Error in data extraction"""
    def __init__(self, message: str, **kwargs):
        super().__init__(message, category=ErrorCategory.DATA_EXTRACTION, **kwargs)


class AnalysisError(PXRDAnalysisException):
    """Error in analysis pipeline"""
    def __init__(self, message: str, **kwargs):
        super().__init__(message, category=ErrorCategory.ANALYSIS, **kwargs)


class ValidationError(PXRDAnalysisException):
    """Error in validation process"""
    def __init__(self, message: str, **kwargs):
        super().__init__(message, category=ErrorCategory.VALIDATION, **kwargs)


class NetworkError(PXRDAnalysisException):
    """Network-related error"""
    def __init__(self, message: str, **kwargs):
        super().__init__(message, category=ErrorCategory.NETWORK, **kwargs)


class RateLimitError(PXRDAnalysisException):
    """Rate limiting error"""
    def __init__(self, message: str, **kwargs):
        super().__init__(message, category=ErrorCategory.RATE_LIMITING, **kwargs)


class ErrorHandler:
    """
    Comprehensive error handler for the PXRD analysis system
    """
    
    def __init__(self):
        self.logger = get_logger("error_handler", LogCategory.WORKFLOW)
        self.error_history: List[PXRDError] = []
        self.recovery_strategies: Dict[ErrorCategory, RecoveryStrategy] = self._init_recovery_strategies()
        self.error_metrics = {
            'total_errors': 0,
            'errors_by_category': {},
            'errors_by_severity': {},
            'recovery_success_rate': 0.0
        }
    
    def _init_recovery_strategies(self) -> Dict[ErrorCategory, RecoveryStrategy]:
        """Initialize default recovery strategies for each error category"""
        return {
            ErrorCategory.INPUT_VALIDATION: RecoveryStrategy(
                action=RecoveryAction.USER_INPUT,
                user_message="Please check your input files and try again."
            ),
            ErrorCategory.FILE_PROCESSING: RecoveryStrategy(
                action=RecoveryAction.RETRY,
                max_retries=3,
                retry_delay=2.0,
                user_message="Retrying file processing with different parameters."
            ),
            ErrorCategory.LLM_API: RecoveryStrategy(
                action=RecoveryAction.RETRY,
                max_retries=3,
                retry_delay=5.0,
                user_message="Retrying API call. This may take a moment."
            ),
            ErrorCategory.DATA_EXTRACTION: RecoveryStrategy(
                action=RecoveryAction.FALLBACK,
                user_message="Using alternative extraction method."
            ),
            ErrorCategory.ANALYSIS: RecoveryStrategy(
                action=RecoveryAction.CONTINUE,
                user_message="Analysis completed with reduced confidence."
            ),
            ErrorCategory.VALIDATION: RecoveryStrategy(
                action=RecoveryAction.USER_INPUT,
                user_message="Manual validation required."
            ),
            ErrorCategory.OUTPUT_GENERATION: RecoveryStrategy(
                action=RecoveryAction.RETRY,
                max_retries=2,
                user_message="Regenerating output in alternative format."
            ),
            ErrorCategory.NETWORK: RecoveryStrategy(
                action=RecoveryAction.RETRY,
                max_retries=5,
                retry_delay=10.0,
                user_message="Network issue detected. Retrying connection."
            ),
            ErrorCategory.RATE_LIMITING: RecoveryStrategy(
                action=RecoveryAction.RETRY,
                max_retries=3,
                retry_delay=60.0,
                user_message="Rate limit reached. Waiting before retry."
            ),
            ErrorCategory.SYSTEM: RecoveryStrategy(
                action=RecoveryAction.ABORT,
                user_message="System error occurred. Please contact support."
            )
        }
    
    def handle_error(self, error: Exception, context: ErrorContext = None,
                    custom_recovery: RecoveryStrategy = None) -> PXRDError:
        """
        Main error handling method
        
        Args:
            error: The exception that occurred
            context: Context information about the error
            custom_recovery: Custom recovery strategy (overrides default)
            
        Returns:
            Structured error information
        """
        # Determine error category and severity
        if isinstance(error, PXRDAnalysisException):
            category = error.category
            severity = error.severity
            recovery_strategy = custom_recovery or error.recovery_strategy
        else:
            category = self._categorize_error(error)
            severity = self._assess_severity(error, category)
            recovery_strategy = custom_recovery
        
        # Use default recovery strategy if none provided
        if recovery_strategy is None:
            recovery_strategy = self.recovery_strategies.get(category)
        
        # Create structured error
        error_id = self._generate_error_id()
        pxrd_error = PXRDError(
            error_id=error_id,
            timestamp=time.time(),
            category=category,
            severity=severity,
            message=self._create_user_message(error, category),
            technical_message=str(error),
            context=context or ErrorContext(),
            original_exception=error,
            recovery_strategy=recovery_strategy,
            stack_trace=traceback.format_exc()
        )
        
        # Log the error
        self._log_error(pxrd_error)
        
        # Store in error history
        self.error_history.append(pxrd_error)
        self._update_error_metrics(pxrd_error)
        
        # Limit error history size
        if len(self.error_history) > 1000:
            self.error_history = self.error_history[-1000:]
        
        return pxrd_error
    
    async def attempt_recovery(self, pxrd_error: PXRDError, 
                              operation_func: Callable, *args, **kwargs) -> Any:
        """
        Attempt to recover from an error using the defined strategy
        
        Args:
            pxrd_error: The error to recover from
            operation_func: Function to retry
            *args, **kwargs: Arguments for the operation function
            
        Returns:
            Result of successful recovery, or raises exception
        """
        if not pxrd_error.recovery_strategy:
            raise pxrd_error.original_exception
        
        strategy = pxrd_error.recovery_strategy
        
        if strategy.action == RecoveryAction.RETRY:
            return await self._attempt_retry(pxrd_error, operation_func, *args, **kwargs)
        
        elif strategy.action == RecoveryAction.FALLBACK:
            if strategy.fallback_method:
                try:
                    result = await strategy.fallback_method(*args, **kwargs)
                    pxrd_error.resolved = True
                    pxrd_error.resolution_notes = "Resolved using fallback method"
                    return result
                except Exception as fallback_error:
                    self.logger.warning(f"Fallback method also failed: {fallback_error}")
                    raise pxrd_error.original_exception
        
        elif strategy.action == RecoveryAction.SKIP:
            pxrd_error.resolved = True
            pxrd_error.resolution_notes = "Operation skipped"
            self.logger.info(f"Skipping operation due to error: {pxrd_error.error_id}")
            return None
        
        elif strategy.action == RecoveryAction.CONTINUE:
            pxrd_error.resolved = True
            pxrd_error.resolution_notes = "Continuing with degraded functionality"
            self.logger.warning(f"Continuing despite error: {pxrd_error.error_id}")
            return None
        
        elif strategy.action == RecoveryAction.USER_INPUT:
            # This would trigger user input request in a real system
            self.logger.info(f"User input required for error: {pxrd_error.error_id}")
            raise pxrd_error.original_exception
        
        else:  # ABORT
            self.logger.error(f"Aborting due to error: {pxrd_error.error_id}")
            raise pxrd_error.original_exception
    
    async def _attempt_retry(self, pxrd_error: PXRDError, operation_func: Callable,
                           *args, **kwargs) -> Any:
        """Attempt to retry an operation with backoff"""
        strategy = pxrd_error.recovery_strategy
        
        for attempt in range(strategy.max_retries):
            try:
                # Wait before retry (with exponential backoff)
                if attempt > 0:
                    delay = strategy.retry_delay * (2 ** (attempt - 1))
                    self.logger.info(f"Retrying in {delay:.1f} seconds (attempt {attempt + 1}/{strategy.max_retries})")
                    await asyncio.sleep(delay)
                
                # Attempt the operation
                result = await operation_func(*args, **kwargs)
                
                # Success - mark error as resolved
                pxrd_error.resolved = True
                pxrd_error.resolution_notes = f"Resolved after {attempt + 1} attempts"
                self.logger.info(f"Operation succeeded after {attempt + 1} attempts")
                
                return result
                
            except Exception as retry_error:
                self.logger.warning(f"Retry attempt {attempt + 1} failed: {retry_error}")
                
                if attempt == strategy.max_retries - 1:
                    # Final attempt failed
                    self.logger.error(f"All retry attempts failed for error: {pxrd_error.error_id}")
                    raise pxrd_error.original_exception
        
        # Should not reach here
        raise pxrd_error.original_exception
    
    def _categorize_error(self, error: Exception) -> ErrorCategory:
        """Categorize an error based on its type and message"""
        error_str = str(error).lower()
        error_type = type(error).__name__.lower()
        
        # Network-related errors
        if 'connection' in error_str or 'network' in error_str or 'timeout' in error_str:
            return ErrorCategory.NETWORK
        
        # Rate limiting
        if 'rate limit' in error_str or '429' in error_str or 'quota' in error_str:
            return ErrorCategory.RATE_LIMITING
        
        # File-related errors
        if 'file' in error_str or isinstance(error, (FileNotFoundError, PermissionError, IOError)):
            return ErrorCategory.FILE_PROCESSING
        
        # Validation errors
        if 'validation' in error_str or isinstance(error, ValueError):
            return ErrorCategory.INPUT_VALIDATION
        
        # API errors
        if 'api' in error_str or 'http' in error_str:
            return ErrorCategory.LLM_API
        
        # Default to system error
        return ErrorCategory.SYSTEM
    
    def _assess_severity(self, error: Exception, category: ErrorCategory) -> ErrorSeverity:
        """Assess the severity of an error"""
        
        # Critical errors that prevent system operation
        if isinstance(error, (MemoryError, KeyboardInterrupt, SystemExit)):
            return ErrorSeverity.CRITICAL
        
        # High severity for core functionality failures
        if category in [ErrorCategory.LLM_API, ErrorCategory.DATA_EXTRACTION, ErrorCategory.ANALYSIS]:
            return ErrorSeverity.HIGH
        
        # Medium severity for processing issues
        if category in [ErrorCategory.FILE_PROCESSING, ErrorCategory.VALIDATION]:
            return ErrorSeverity.MEDIUM
        
        # Low severity for minor issues
        return ErrorSeverity.LOW
    
    def _create_user_message(self, error: Exception, category: ErrorCategory) -> str:
        """Create user-friendly error message"""
        
        base_messages = {
            ErrorCategory.INPUT_VALIDATION: "There's an issue with the input files or parameters.",
            ErrorCategory.FILE_PROCESSING: "Unable to process one or more files.",
            ErrorCategory.LLM_API: "There was an issue communicating with the AI analysis service.",
            ErrorCategory.DATA_EXTRACTION: "Unable to extract data from the documents.",
            ErrorCategory.ANALYSIS: "An error occurred during the analysis process.",
            ErrorCategory.VALIDATION: "There was an issue with the validation process.",
            ErrorCategory.OUTPUT_GENERATION: "Unable to generate the requested output format.",
            ErrorCategory.NETWORK: "Network connectivity issue detected.",
            ErrorCategory.RATE_LIMITING: "Service usage limit reached.",
            ErrorCategory.SYSTEM: "A system error has occurred."
        }
        
        base_message = base_messages.get(category, "An unexpected error occurred.")
        
        # Add specific details if helpful
        error_str = str(error)
        if len(error_str) < 100 and not any(word in error_str.lower() for word in ['traceback', 'exception', 'error']):
            return f"{base_message} Details: {error_str}"
        
        return base_message
    
    def _generate_error_id(self) -> str:
        """Generate unique error ID"""
        return f"ERR_{int(time.time())}_{len(self.error_history)}"
    
    def _log_error(self, pxrd_error: PXRDError):
        """Log error information"""
        log_level = {
            ErrorSeverity.LOW: logging.INFO,
            ErrorSeverity.MEDIUM: logging.WARNING,
            ErrorSeverity.HIGH: logging.ERROR,
            ErrorSeverity.CRITICAL: logging.CRITICAL
        }.get(pxrd_error.severity, logging.ERROR)
        
        self.logger.log(
            log_level,
            f"Error {pxrd_error.error_id}: {pxrd_error.message}",
            extra={
                'workflow_id': pxrd_error.context.workflow_id,
                'metadata': {
                    'error_id': pxrd_error.error_id,
                    'category': pxrd_error.category.value,
                    'severity': pxrd_error.severity.value,
                    'component': pxrd_error.context.component,
                    'operation': pxrd_error.context.operation,
                    'file_path': pxrd_error.context.file_path,
                    'technical_message': pxrd_error.technical_message
                }
            }
        )
        
        # Also log to global exception handler
        log_exception(
            pxrd_error.original_exception,
            context={
                'error_id': pxrd_error.error_id,
                'category': pxrd_error.category.value,
                'severity': pxrd_error.severity.value,
                'user_message': pxrd_error.message
            },
            workflow_id=pxrd_error.context.workflow_id
        )
    
    def _update_error_metrics(self, pxrd_error: PXRDError):
        """Update error tracking metrics"""
        self.error_metrics['total_errors'] += 1
        
        # Update category counts
        category_key = pxrd_error.category.value
        self.error_metrics['errors_by_category'][category_key] = \
            self.error_metrics['errors_by_category'].get(category_key, 0) + 1
        
        # Update severity counts
        severity_key = pxrd_error.severity.value
        self.error_metrics['errors_by_severity'][severity_key] = \
            self.error_metrics['errors_by_severity'].get(severity_key, 0) + 1
        
        # Update recovery success rate
        resolved_errors = sum(1 for e in self.error_history if e.resolved)
        total_errors = len(self.error_history)
        if total_errors > 0:
            self.error_metrics['recovery_success_rate'] = resolved_errors / total_errors
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get summary of error statistics"""
        recent_errors = [
            e for e in self.error_history 
            if time.time() - e.timestamp < 3600  # Last hour
        ]
        
        return {
            'total_errors': self.error_metrics['total_errors'],
            'recent_errors_count': len(recent_errors),
            'errors_by_category': self.error_metrics['errors_by_category'],
            'errors_by_severity': self.error_metrics['errors_by_severity'],
            'recovery_success_rate': self.error_metrics['recovery_success_rate'],
            'unresolved_errors': sum(1 for e in self.error_history if not e.resolved),
            'most_common_error_category': max(
                self.error_metrics['errors_by_category'], 
                key=self.error_metrics['errors_by_category'].get
            ) if self.error_metrics['errors_by_category'] else None
        }
    
    def get_recent_errors(self, limit: int = 10) -> List[PXRDError]:
        """Get most recent errors"""
        return sorted(self.error_history, key=lambda e: e.timestamp, reverse=True)[:limit]
    
    def clear_resolved_errors(self):
        """Remove resolved errors from history"""
        self.error_history = [e for e in self.error_history if not e.resolved]
        self.logger.info(f"Cleared resolved errors. {len(self.error_history)} errors remaining.")


# Global error handler instance
error_handler = ErrorHandler()


# Decorator for automatic error handling
def handle_errors(category: ErrorCategory = ErrorCategory.SYSTEM,
                 severity: ErrorSeverity = ErrorSeverity.MEDIUM,
                 recovery_strategy: RecoveryStrategy = None,
                 reraise: bool = True):
    """
    Decorator for automatic error handling
    
    Args:
        category: Error category
        severity: Error severity
        recovery_strategy: Recovery strategy to use
        reraise: Whether to reraise the exception after handling
    """
    def decorator(func):
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                context = ErrorContext(
                    component=func.__module__,
                    operation=func.__name__
                )
                
                pxrd_error = error_handler.handle_error(
                    e, context, recovery_strategy
                )
                
                if reraise:
                    raise
                return None
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                context = ErrorContext(
                    component=func.__module__,
                    operation=func.__name__
                )
                
                pxrd_error = error_handler.handle_error(
                    e, context, recovery_strategy
                )
                
                if reraise:
                    raise
                return None
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


# Convenience functions
def handle_error(error: Exception, context: ErrorContext = None) -> PXRDError:
    """Handle an error using the global error handler"""
    return error_handler.handle_error(error, context)


async def attempt_recovery(pxrd_error: PXRDError, operation_func: Callable, 
                          *args, **kwargs) -> Any:
    """Attempt recovery using the global error handler"""
    return await error_handler.attempt_recovery(pxrd_error, operation_func, *args, **kwargs)


def get_error_summary() -> Dict[str, Any]:
    """Get error summary from global handler"""
    return error_handler.get_error_summary()