#!/usr/bin/env python3
"""
PXRD Analysis Workflow - Main Entry Point
Command-line interface for the automated PXRD analysis system
"""
import asyncio
import argparse
import sys
import json
from pathlib import Path
from typing import List, Optional

from core import WorkflowOrchestrator, WorkflowInput, get_logger
from config import settings
from outputs import ReportGenerator, ReportType, ReportFormat


def create_argument_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser"""
    parser = argparse.ArgumentParser(
        description="PXRD Analysis Workflow - Automated analysis of powder X-ray diffraction data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --pdf paper.pdf --image pattern.tif
  %(prog)s --pdf-dir papers/ --image-dir patterns/ --batch
  %(prog)s --pdf paper.pdf --report-formats html pdf json
  %(prog)s --config custom_config.json --pdf paper.pdf
        """
    )
    
    # Input files
    input_group = parser.add_argument_group('Input files')
    input_group.add_argument(
        '--pdf', '--pdf-file', 
        type=Path, 
        action='append', 
        dest='pdf_files',
        help='PDF file(s) to analyze (can specify multiple times)'
    )
    input_group.add_argument(
        '--image', '--tif', '--image-file',
        type=Path,
        action='append',
        dest='image_files', 
        help='Image file(s) to analyze (can specify multiple times)'
    )
    input_group.add_argument(
        '--pdf-dir',
        type=Path,
        help='Directory containing PDF files'
    )
    input_group.add_argument(
        '--image-dir', '--tif-dir',
        type=Path,
        help='Directory containing image files'
    )
    input_group.add_argument(
        '--input-list',
        type=Path,
        help='JSON file containing list of input files'
    )
    
    # Processing options
    process_group = parser.add_argument_group('Processing options')
    process_group.add_argument(
        '--batch', 
        action='store_true',
        help='Enable batch processing mode'
    )
    process_group.add_argument(
        '--parallel',
        action='store_true',
        default=True,
        help='Enable parallel processing (default: True)'
    )
    process_group.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Number of parallel workers (default: 4)'
    )
    process_group.add_argument(
        '--workflow-id',
        type=str,
        help='Custom workflow identifier'
    )
    
    # Configuration
    config_group = parser.add_argument_group('Configuration')
    config_group.add_argument(
        '--config',
        type=Path,
        help='Custom configuration file (JSON)'
    )
    config_group.add_argument(
        '--confidence-threshold',
        type=float,
        help='Minimum confidence threshold for auto-approval'
    )
    config_group.add_argument(
        '--require-validation',
        action='store_true',
        help='Always require human validation'
    )
    config_group.add_argument(
        '--max-cost',
        type=float,
        help='Maximum daily cost limit for LLM usage'
    )
    
    # Output options
    output_group = parser.add_argument_group('Output options')
    output_group.add_argument(
        '--output-dir', '-o',
        type=Path,
        default=Path('./outputs'),
        help='Output directory for results (default: ./outputs)'
    )
    output_group.add_argument(
        '--report-type',
        choices=['summary', 'detailed', 'scientific', 'validation'],
        default='detailed',
        help='Type of report to generate (default: detailed)'
    )
    output_group.add_argument(
        '--report-formats',
        nargs='+',
        choices=['html', 'pdf', 'json', 'markdown', 'csv'],
        default=['html', 'json'],
        help='Report formats to generate (default: html json)'
    )
    output_group.add_argument(
        '--save-intermediate',
        action='store_true',
        help='Save intermediate processing results'
    )
    
    # Logging and debugging
    debug_group = parser.add_argument_group('Logging and debugging')
    debug_group.add_argument(
        '--verbose', '-v',
        action='count',
        default=0,
        help='Increase verbosity (use -v, -vv, or -vvv)'
    )
    debug_group.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress non-error output'
    )
    debug_group.add_argument(
        '--log-file',
        type=Path,
        help='Log file path (default: logs/pxrd_analysis.log)'
    )
    debug_group.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode with detailed logging'
    )
    
    # Utility commands
    utility_group = parser.add_argument_group('Utility commands')
    utility_group.add_argument(
        '--validate-config',
        action='store_true',
        help='Validate configuration and exit'
    )
    utility_group.add_argument(
        '--list-models',
        action='store_true',
        help='List available LLM models and exit'
    )
    utility_group.add_argument(
        '--check-environment',
        action='store_true',
        help='Check environment setup and exit'
    )
    utility_group.add_argument(
        '--version',
        action='version',
        version='PXRD Analysis Workflow v1.0.0'
    )
    
    return parser


def setup_logging(args) -> None:
    """Configure logging based on command line arguments"""
    import logging
    
    if args.debug:
        log_level = logging.DEBUG
    elif args.verbose >= 3:
        log_level = logging.DEBUG
    elif args.verbose >= 2:
        log_level = 5  # TRACE level
    elif args.verbose >= 1:
        log_level = logging.INFO
    elif args.quiet:
        log_level = logging.ERROR
    else:
        log_level = logging.INFO
    
    # Configure root logger
    logging.getLogger().setLevel(log_level)
    
    # Configure console handler
    console = logging.StreamHandler()
    if args.quiet:
        console.setLevel(logging.ERROR)
    else:
        console.setLevel(log_level)
    
    # Simple format for console
    formatter = logging.Formatter('%(levelname)s - %(name)s - %(message)s')
    console.setFormatter(formatter)


def load_custom_config(config_file: Path) -> None:
    """Load custom configuration from file"""
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")
    
    try:
        with open(config_file, 'r') as f:
            config_data = json.load(f)
        
        # Update settings
        # This is a simplified version - the real implementation would be more robust
        for section, values in config_data.items():
            if hasattr(settings, section):
                config_obj = getattr(settings, section)
                for key, value in values.items():
                    if hasattr(config_obj, key):
                        setattr(config_obj, key, value)
        
        print(f"✓ Loaded custom configuration from {config_file}")
        
    except Exception as e:
        raise ValueError(f"Error loading configuration file: {e}")


def collect_input_files(args) -> WorkflowInput:
    """Collect and validate input files from arguments"""
    pdf_files = []
    image_files = []
    
    # Direct file arguments
    if args.pdf_files:
        pdf_files.extend(args.pdf_files)
    
    if args.image_files:
        image_files.extend(args.image_files)
    
    # Directory scanning
    if args.pdf_dir:
        if not args.pdf_dir.exists():
            raise FileNotFoundError(f"PDF directory not found: {args.pdf_dir}")
        pdf_files.extend(args.pdf_dir.glob("*.pdf"))
        print(f"Found {len(list(args.pdf_dir.glob('*.pdf')))} PDF files in {args.pdf_dir}")
    
    if args.image_dir:
        if not args.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {args.image_dir}")
        
        # Collect all supported image formats
        for pattern in settings.processing.supported_formats:
            image_files.extend(args.image_dir.glob(f"*{pattern}"))
        
        image_count = sum(len(list(args.image_dir.glob(f"*{pattern}"))) 
                         for pattern in settings.processing.supported_formats)
        print(f"Found {image_count} image files in {args.image_dir}")
    
    # Input list file
    if args.input_list:
        if not args.input_list.exists():
            raise FileNotFoundError(f"Input list file not found: {args.input_list}")
        
        try:
            with open(args.input_list, 'r') as f:
                input_data = json.load(f)
            
            pdf_files.extend(Path(p) for p in input_data.get('pdf_files', []))
            image_files.extend(Path(i) for i in input_data.get('image_files', []))
            
            print(f"Loaded file list from {args.input_list}")
            
        except Exception as e:
            raise ValueError(f"Error reading input list file: {e}")
    
    # Validate files exist
    missing_files = []
    for pdf_file in pdf_files:
        if not pdf_file.exists():
            missing_files.append(str(pdf_file))
    
    for image_file in image_files:
        if not image_file.exists():
            missing_files.append(str(image_file))
    
    if missing_files:
        print("⚠️  Warning: The following files were not found:")
        for missing in missing_files[:5]:  # Show first 5
            print(f"   • {missing}")
        if len(missing_files) > 5:
            print(f"   ... and {len(missing_files) - 5} more")
    
    # Remove missing files
    pdf_files = [f for f in pdf_files if f.exists()]
    image_files = [f for f in image_files if f.exists()]
    
    if not pdf_files and not image_files:
        raise ValueError("No valid input files found")
    
    print(f"📁 Input files: {len(pdf_files)} PDFs, {len(image_files)} images")
    
    return WorkflowInput(
        pdf_files=pdf_files,
        image_files=image_files,
        metadata={
            "command_line_args": vars(args),
            "input_source": "command_line"
        }
    )


def apply_command_line_overrides(args) -> None:
    """Apply command-line configuration overrides"""
    if args.confidence_threshold is not None:
        settings.validation.auto_approve_confidence = args.confidence_threshold
        print(f"✓ Set confidence threshold to {args.confidence_threshold}")
    
    if args.require_validation:
        settings.validation.require_peer_review = True
        print("✓ Enabled required human validation")
    
    if args.max_cost is not None:
        settings.llm.max_daily_cost = args.max_cost
        print(f"✓ Set maximum daily cost to ${args.max_cost}")
    
    if args.batch:
        settings.workflow.batch_processing = True
        print("✓ Enabled batch processing mode")
    
    if args.parallel:
        settings.workflow.parallel_processing = True
        settings.workflow.max_workers = args.workers
        print(f"✓ Enabled parallel processing with {args.workers} workers")
    
    if args.save_intermediate:
        settings.workflow.save_intermediate_results = True
        print("✓ Enabled intermediate results saving")


def check_environment() -> bool:
    """Check if the environment is properly set up"""
    print("🔍 Environment Check")
    print("=" * 20)
    
    issues = []
    
    # Check API keys
    import os
    if not os.getenv('ANTHROPIC_API_KEY'):
        issues.append("Missing ANTHROPIC_API_KEY environment variable")
    else:
        print("✅ Anthropic API key configured")
    
    if not os.getenv('OPENAI_API_KEY'):
        issues.append("Missing OPENAI_API_KEY environment variable") 
    else:
        print("✅ OpenAI API key configured")
    
    # Check configuration
    config_issues = settings.validate()
    issues.extend(config_issues)
    
    if not config_issues:
        print("✅ Configuration valid")
    
    # Check directories
    directories = settings.get_directories()
    for name, path in directories.items():
        if not path.exists():
            try:
                path.mkdir(parents=True, exist_ok=True)
                print(f"📁 Created directory: {path}")
            except Exception as e:
                issues.append(f"Cannot create directory {path}: {e}")
        else:
            print(f"✅ Directory exists: {path}")
    
    if issues:
        print("\n❌ Issues found:")
        for issue in issues:
            print(f"   • {issue}")
        return False
    
    print("\n✅ Environment check passed!")
    return True


def validate_configuration() -> bool:
    """Validate the current configuration"""
    print("🔧 Configuration Validation")
    print("=" * 27)
    
    issues = settings.validate()
    
    if not issues:
        print("✅ Configuration is valid")
        
        # Display key settings
        print("\n📋 Current Configuration:")
        print(f"   • Primary LLM: {settings.llm.primary_model}")
        print(f"   • Secondary LLM: {settings.llm.secondary_model}")
        print(f"   • Max daily cost: ${settings.llm.max_daily_cost}")
        print(f"   • Auto-approve confidence: {settings.validation.auto_approve_confidence}")
        print(f"   • Max workers: {settings.workflow.max_workers}")
        print(f"   • Min image resolution: {settings.processing.min_image_resolution}")
        
        return True
    else:
        print("❌ Configuration issues found:")
        for issue in issues:
            print(f"   • {issue}")
        return False


def list_available_models() -> None:
    """List available LLM models"""
    print("🤖 Available LLM Models")
    print("=" * 24)
    
    print("Anthropic Models:")
    print("   • claude-3-opus-20240229")
    print("   • claude-3-sonnet-20240229")
    print("   • claude-3-haiku-20240307")
    
    print("\nOpenAI Models:")
    print("   • gpt-4-turbo-preview")
    print("   • gpt-4-vision-preview")
    print("   • gpt-3.5-turbo")
    print("   • gpt-3.5-turbo-16k")
    
    print(f"\nCurrent Configuration:")
    print(f"   • Primary: {settings.llm.primary_model}")
    print(f"   • Secondary: {settings.llm.secondary_model}")
    print(f"   • Fallback: {settings.llm.fallback_model}")


async def run_analysis(args, workflow_input: WorkflowInput) -> None:
    """Run the main analysis workflow"""
    logger = get_logger("main")
    
    # Initialize workflow orchestrator
    orchestrator = WorkflowOrchestrator(args.workflow_id)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n🚀 Starting PXRD Analysis")
    print(f"   Workflow ID: {orchestrator.workflow_id}")
    print(f"   Output directory: {args.output_dir}")
    print()
    
    try:
        # Run the analysis
        result = await orchestrator.process_documents(workflow_input)
        
        # Display results
        print("✅ Analysis completed successfully!")
        print(f"   Processing time: {result.processing_time:.2f} seconds")
        print(f"   Overall confidence: {result.confidence:.2f}")
        print(f"   Quality score: {result.quality_score:.2f}")
        
        if result.issues:
            print(f"   Issues identified: {len(result.issues)}")
        
        # Generate reports
        print("\n📊 Generating reports...")
        
        report_generator = ReportGenerator()
        
        # Map string formats to enum
        format_mapping = {
            'html': ReportFormat.HTML,
            'pdf': ReportFormat.PDF,
            'json': ReportFormat.JSON,
            'markdown': ReportFormat.MARKDOWN,
            'csv': ReportFormat.CSV
        }
        
        report_formats = [format_mapping[f] for f in args.report_formats]
        report_type = {
            'summary': ReportType.SUMMARY,
            'detailed': ReportType.DETAILED,
            'scientific': ReportType.SCIENTIFIC,
            'validation': ReportType.VALIDATION
        }[args.report_type]
        
        reports = report_generator.generate_report(
            result.final_analysis,
            report_type=report_type,
            formats=report_formats,
            output_dir=args.output_dir
        )
        
        print("✅ Reports generated:")
        for report in reports:
            print(f"   • {report.format.value.upper()}: {report.file_path}")
            print(f"     Size: {report.file_size / 1024:.1f} KB")
        
        # Final summary
        scientific_findings = result.final_analysis.get("scientific_findings", {})
        phase_count = len(scientific_findings.get("phase_identifications", []))
        
        print(f"\n🔬 Analysis Summary:")
        print(f"   • Workflow: {result.workflow_id}")
        print(f"   • Phases identified: {phase_count}")
        print(f"   • Confidence: {result.confidence:.2f}")
        print(f"   • Quality: {result.quality_score:.2f}")
        
        if result.human_validations:
            print(f"   • Human validations: {len(result.human_validations)}")
        
        logger.info(f"Analysis completed successfully: {orchestrator.workflow_id}")
        
    except Exception as e:
        print(f"❌ Analysis failed: {str(e)}")
        logger.error(f"Analysis failed: {str(e)}", exc_info=True)
        sys.exit(1)


async def main() -> None:
    """Main entry point"""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Setup logging early
    setup_logging(args)
    
    # Handle utility commands first
    if args.check_environment:
        success = check_environment()
        sys.exit(0 if success else 1)
    
    if args.validate_config:
        success = validate_configuration()
        sys.exit(0 if success else 1)
    
    if args.list_models:
        list_available_models()
        sys.exit(0)
    
    # Load custom configuration if provided
    if args.config:
        try:
            load_custom_config(args.config)
        except Exception as e:
            print(f"❌ Configuration error: {e}")
            sys.exit(1)
    
    # Apply command-line overrides
    apply_command_line_overrides(args)
    
    # Check environment
    if not check_environment():
        print("\n❌ Environment check failed. Please resolve the issues above.")
        sys.exit(1)
    
    # Collect input files
    try:
        workflow_input = collect_input_files(args)
    except Exception as e:
        print(f"❌ Input file error: {e}")
        sys.exit(1)
    
    # Run the analysis
    await run_analysis(args, workflow_input)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n⏹️  Analysis interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)