"""
Logging Configuration for PXRD Analysis Workflow
Comprehensive logging system with structured output and audit trails
"""
import logging
import logging.handlers
import json
import time
import traceback
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
import sys
import os
from enum import Enum

from config import settings


class LogLevel(Enum):
    """Custom log levels for PXRD analysis"""
    CRITICAL = logging.CRITICAL
    ERROR = logging.ERROR
    WARNING = logging.WARNING
    INFO = logging.INFO
    DEBUG = logging.DEBUG
    TRACE = 5  # Custom trace level


class LogCategory(Enum):
    """Log categories for different system components"""
    WORKFLOW = "workflow"
    PDF_PROCESSING = "pdf_processing"
    IMAGE_PROCESSING = "image_processing"
    LLM_CALLS = "llm_calls"
    VALIDATION = "validation"
    ANALYSIS = "analysis"
    SECURITY = "security"
    PERFORMANCE = "performance"
    USER_ACTION = "user_action"


@dataclass
class LogEntry:
    """Structured log entry for audit trails"""
    timestamp: float
    level: str
    category: str
    component: str
    message: str
    workflow_id: Optional[str] = None
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    metadata: Dict[str, Any] = None
    exception_info: Optional[str] = None
    stack_trace: Optional[str] = None


class StructuredFormatter(logging.Formatter):
    """
    Custom formatter for structured JSON logging
    """
    
    def __init__(self, include_traceback: bool = True):
        super().__init__()
        self.include_traceback = include_traceback
    
    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record as structured JSON
        """
        # Base log entry
        log_entry = {
            'timestamp': record.created,
            'datetime': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(record.created)),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # Add workflow context if available
        if hasattr(record, 'workflow_id'):
            log_entry['workflow_id'] = record.workflow_id
        
        if hasattr(record, 'category'):
            log_entry['category'] = record.category
        
        if hasattr(record, 'user_id'):
            log_entry['user_id'] = record.user_id
        
        if hasattr(record, 'session_id'):
            log_entry['session_id'] = record.session_id
        
        # Add custom metadata
        if hasattr(record, 'metadata'):
            log_entry['metadata'] = record.metadata
        
        # Add exception information
        if record.exc_info and self.include_traceback:
            log_entry['exception'] = {
                'type': record.exc_info[0].__name__ if record.exc_info[0] else None,
                'message': str(record.exc_info[1]) if record.exc_info[1] else None,
                'traceback': self.formatException(record.exc_info)
            }
        
        return json.dumps(log_entry, default=str)


class SecurityFilter(logging.Filter):
    """
    Filter to remove sensitive information from logs
    """
    
    def __init__(self):
        super().__init__()
        # Patterns to redact
        self.sensitive_patterns = [
            'api_key',
            'password',
            'token',
            'secret',
            'credential',
            'auth',
            'bearer'
        ]
    
    def filter(self, record: logging.LogRecord) -> bool:
        """
        Filter and sanitize log records
        """
        # Check message for sensitive information
        message = record.getMessage().lower()
        
        for pattern in self.sensitive_patterns:
            if pattern in message:
                # Replace the entire message with redacted version
                record.msg = "[REDACTED - Contains sensitive information]"
                break
        
        # Check metadata if present
        if hasattr(record, 'metadata') and isinstance(record.metadata, dict):
            sanitized_metadata = {}
            for key, value in record.metadata.items():
                if any(pattern in key.lower() for pattern in self.sensitive_patterns):
                    sanitized_metadata[key] = "[REDACTED]"
                else:
                    sanitized_metadata[key] = value
            record.metadata = sanitized_metadata
        
        return True


class AuditLogger:
    """
    Specialized logger for audit trails and compliance
    """
    
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.audit_file = log_dir / "audit.jsonl"
        
        # Initialize audit logger
        self.logger = logging.getLogger("pxrd.audit")
        self.logger.setLevel(logging.INFO)
        
        # File handler for audit logs
        handler = logging.FileHandler(self.audit_file)
        handler.setFormatter(StructuredFormatter(include_traceback=False))
        handler.addFilter(SecurityFilter())
        
        self.logger.addHandler(handler)
        self.logger.propagate = False
    
    def log_workflow_start(self, workflow_id: str, input_files: List[str], 
                          user_id: Optional[str] = None):
        """Log workflow initiation"""
        self.logger.info(
            "Workflow started",
            extra={
                'category': LogCategory.WORKFLOW.value,
                'workflow_id': workflow_id,
                'user_id': user_id,
                'metadata': {
                    'action': 'workflow_start',
                    'input_files': input_files,
                    'file_count': len(input_files)
                }
            }
        )
    
    def log_workflow_completion(self, workflow_id: str, success: bool, 
                               processing_time: float, user_id: Optional[str] = None):
        """Log workflow completion"""
        self.logger.info(
            f"Workflow {'completed' if success else 'failed'}",
            extra={
                'category': LogCategory.WORKFLOW.value,
                'workflow_id': workflow_id,
                'user_id': user_id,
                'metadata': {
                    'action': 'workflow_complete',
                    'success': success,
                    'processing_time': processing_time
                }
            }
        )
    
    def log_llm_call(self, workflow_id: str, provider: str, model: str, 
                     prompt_type: str, token_usage: Dict[str, int], cost: float,
                     user_id: Optional[str] = None):
        """Log LLM API calls for cost and usage tracking"""
        self.logger.info(
            "LLM API call",
            extra={
                'category': LogCategory.LLM_CALLS.value,
                'workflow_id': workflow_id,
                'user_id': user_id,
                'metadata': {
                    'action': 'llm_call',
                    'provider': provider,
                    'model': model,
                    'prompt_type': prompt_type,
                    'token_usage': token_usage,
                    'cost': cost
                }
            }
        )
    
    def log_validation_event(self, workflow_id: str, task_id: str, 
                           reviewer_id: str, approved: bool, confidence: float,
                           user_id: Optional[str] = None):
        """Log human validation events"""
        self.logger.info(
            "Validation completed",
            extra={
                'category': LogCategory.VALIDATION.value,
                'workflow_id': workflow_id,
                'user_id': user_id,
                'metadata': {
                    'action': 'validation_complete',
                    'task_id': task_id,
                    'reviewer_id': reviewer_id,
                    'approved': approved,
                    'confidence': confidence
                }
            }
        )
    
    def log_security_event(self, event_type: str, details: Dict[str, Any],
                          user_id: Optional[str] = None, severity: str = "INFO"):
        """Log security-related events"""
        getattr(self.logger, severity.lower())(
            f"Security event: {event_type}",
            extra={
                'category': LogCategory.SECURITY.value,
                'user_id': user_id,
                'metadata': {
                    'action': 'security_event',
                    'event_type': event_type,
                    'details': details
                }
            }
        )
    
    def log_performance_metric(self, workflow_id: str, component: str,
                             metric_name: str, value: float,
                             user_id: Optional[str] = None):
        """Log performance metrics"""
        self.logger.info(
            f"Performance metric: {metric_name}",
            extra={
                'category': LogCategory.PERFORMANCE.value,
                'workflow_id': workflow_id,
                'user_id': user_id,
                'metadata': {
                    'action': 'performance_metric',
                    'component': component,
                    'metric_name': metric_name,
                    'value': value
                }
            }
        )
    
    def log_user_action(self, user_id: str, action: str, details: Dict[str, Any],
                       workflow_id: Optional[str] = None):
        """Log user actions for compliance"""
        self.logger.info(
            f"User action: {action}",
            extra={
                'category': LogCategory.USER_ACTION.value,
                'workflow_id': workflow_id,
                'user_id': user_id,
                'metadata': {
                    'action': 'user_action',
                    'user_action': action,
                    'details': details
                }
            }
        )


class LoggingManager:
    """
    Central logging manager for the entire PXRD analysis system
    """
    
    def __init__(self):
        self.log_dir = settings.get_directories()['logs']
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize logging system
        self.setup_logging()
        
        # Initialize audit logger
        self.audit_logger = AuditLogger(self.log_dir)
        
        # Main application logger
        self.logger = logging.getLogger("pxrd")
        
        # Component loggers
        self.component_loggers = {}
        
        # Error tracking
        self.error_counts = {}
        self.recent_errors = []
        
        self.logger.info("Logging system initialized")
    
    def setup_logging(self):
        """
        Setup the logging configuration
        """
        # Root logger configuration
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG)
        
        # Clear any existing handlers
        root_logger.handlers.clear()
        
        # Console handler for development
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        console_handler.addFilter(SecurityFilter())
        root_logger.addHandler(console_handler)
        
        # File handler for general application logs
        app_log_file = self.log_dir / "pxrd_analysis.log"
        file_handler = logging.handlers.RotatingFileHandler(
            app_log_file, 
            maxBytes=50*1024*1024,  # 50MB
            backupCount=10
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(StructuredFormatter())
        file_handler.addFilter(SecurityFilter())
        root_logger.addHandler(file_handler)
        
        # Error log file
        error_log_file = self.log_dir / "errors.log"
        error_handler = logging.handlers.RotatingFileHandler(
            error_log_file,
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(StructuredFormatter())
        error_handler.addFilter(SecurityFilter())
        root_logger.addHandler(error_handler)
        
        # Performance log file
        perf_log_file = self.log_dir / "performance.log"
        perf_handler = logging.FileHandler(perf_log_file)
        perf_handler.setLevel(logging.INFO)
        perf_handler.addFilter(lambda record: hasattr(record, 'category') and 
                              record.category == LogCategory.PERFORMANCE.value)
        perf_handler.setFormatter(StructuredFormatter(include_traceback=False))
        root_logger.addHandler(perf_handler)
    
    def get_logger(self, name: str, category: LogCategory = None) -> logging.Logger:
        """
        Get a logger for a specific component
        
        Args:
            name: Logger name
            category: Log category for filtering
            
        Returns:
            Configured logger instance
        """
        logger = logging.getLogger(f"pxrd.{name}")
        
        # Add category information to all log records
        if category:
            old_makeRecord = logger.makeRecord
            
            def makeRecord(*args, **kwargs):
                record = old_makeRecord(*args, **kwargs)
                record.category = category.value
                return record
            
            logger.makeRecord = makeRecord
        
        # Store reference
        self.component_loggers[name] = logger
        
        return logger
    
    def log_exception(self, exception: Exception, context: Dict[str, Any] = None,
                     workflow_id: Optional[str] = None):
        """
        Log exception with full context and error tracking
        
        Args:
            exception: Exception to log
            context: Additional context information
            workflow_id: Associated workflow ID
        """
        logger = self.get_logger("exceptions")
        
        # Track error counts
        error_type = type(exception).__name__
        self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1
        
        # Store recent errors
        error_info = {
            'timestamp': time.time(),
            'type': error_type,
            'message': str(exception),
            'workflow_id': workflow_id,
            'context': context or {}
        }
        
        self.recent_errors.append(error_info)
        
        # Keep only last 100 errors
        if len(self.recent_errors) > 100:
            self.recent_errors.pop(0)
        
        # Log the exception
        logger.error(
            f"Exception occurred: {error_type}",
            extra={
                'category': LogCategory.WORKFLOW.value,
                'workflow_id': workflow_id,
                'metadata': {
                    'exception_type': error_type,
                    'exception_message': str(exception),
                    'context': context or {},
                    'stack_trace': traceback.format_exc()
                }
            },
            exc_info=True
        )
    
    def log_performance(self, component: str, operation: str, duration: float,
                       workflow_id: Optional[str] = None, metadata: Dict[str, Any] = None):
        """
        Log performance metrics
        
        Args:
            component: System component
            operation: Operation being measured
            duration: Operation duration in seconds
            workflow_id: Associated workflow ID
            metadata: Additional performance metadata
        """
        logger = self.get_logger("performance", LogCategory.PERFORMANCE)
        
        logger.info(
            f"{component}.{operation} completed in {duration:.3f}s",
            extra={
                'workflow_id': workflow_id,
                'metadata': {
                    'component': component,
                    'operation': operation,
                    'duration': duration,
                    'performance_data': metadata or {}
                }
            }
        )
    
    def get_error_summary(self) -> Dict[str, Any]:
        """
        Get summary of recent errors for monitoring
        
        Returns:
            Error summary statistics
        """
        return {
            'error_counts': self.error_counts,
            'recent_errors_count': len(self.recent_errors),
            'most_common_error': max(self.error_counts, key=self.error_counts.get) if self.error_counts else None,
            'error_rate_last_hour': len([
                error for error in self.recent_errors
                if time.time() - error['timestamp'] < 3600
            ])
        }
    
    def create_workflow_logger(self, workflow_id: str) -> logging.LoggerAdapter:
        """
        Create a workflow-specific logger adapter
        
        Args:
            workflow_id: Workflow identifier
            
        Returns:
            Logger adapter with workflow context
        """
        base_logger = self.get_logger("workflow", LogCategory.WORKFLOW)
        
        return logging.LoggerAdapter(base_logger, {'workflow_id': workflow_id})
    
    def flush_logs(self):
        """
        Flush all log handlers
        """
        for handler in logging.getLogger().handlers:
            handler.flush()
    
    def rotate_logs(self):
        """
        Manually rotate log files
        """
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.handlers.RotatingFileHandler):
                handler.doRollover()
    
    def get_log_stats(self) -> Dict[str, Any]:
        """
        Get logging system statistics
        
        Returns:
            Logging statistics
        """
        log_files = list(self.log_dir.glob("*.log*"))
        
        total_size = sum(f.stat().st_size for f in log_files if f.exists())
        
        return {
            'log_directory': str(self.log_dir),
            'log_files_count': len(log_files),
            'total_log_size_mb': total_size / (1024 * 1024),
            'component_loggers': list(self.component_loggers.keys()),
            'error_summary': self.get_error_summary()
        }


# Global logging manager instance
logging_manager = LoggingManager()


# Convenience functions for common logging patterns
def get_logger(name: str, category: LogCategory = None) -> logging.Logger:
    """Get a logger instance"""
    return logging_manager.get_logger(name, category)


def log_exception(exception: Exception, context: Dict[str, Any] = None,
                 workflow_id: Optional[str] = None):
    """Log an exception with context"""
    logging_manager.log_exception(exception, context, workflow_id)


def log_performance(component: str, operation: str, duration: float,
                   workflow_id: Optional[str] = None, metadata: Dict[str, Any] = None):
    """Log performance metrics"""
    logging_manager.log_performance(component, operation, duration, workflow_id, metadata)


def get_audit_logger() -> AuditLogger:
    """Get the audit logger instance"""
    return logging_manager.audit_logger