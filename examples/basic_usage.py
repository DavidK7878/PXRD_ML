"""
Basic Usage Example for PXRD Analysis Workflow
This example demonstrates the fundamental usage patterns of the system
"""
import asyncio
import sys
import os
from pathlib import Path

# Add the parent directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import WorkflowOrchestrator, WorkflowInput
from config import settings
from outputs import ReportGenerator, ReportType, ReportFormat


async def basic_pxrd_analysis():
    """
    Basic example: Analyze a single PDF and TIF file
    """
    print("🔬 PXRD Analysis Workflow - Basic Usage Example")
    print("=" * 50)
    
    # Initialize the workflow orchestrator
    orchestrator = WorkflowOrchestrator(workflow_id="basic_example")
    
    # Prepare input data
    # Note: Replace these paths with actual files for real usage
    input_data = WorkflowInput(
        pdf_files=[
            Path("sample_data/research_paper.pdf")  # Replace with actual path
        ],
        image_files=[
            Path("sample_data/diffraction_pattern.tif")  # Replace with actual path
        ],
        metadata={
            "experiment_id": "EXP_001",
            "researcher": "Dr. Example",
            "date": "2024-08-31",
            "sample_description": "Unknown crystalline material"
        }
    )
    
    print(f"📁 Input files prepared:")
    print(f"   PDFs: {len(input_data.pdf_files)}")
    print(f"   Images: {len(input_data.image_files)}")
    print()
    
    try:
        # Run the complete analysis pipeline
        print("🚀 Starting analysis pipeline...")
        result = await orchestrator.process_documents(input_data)
        
        # Display results summary
        print("✅ Analysis completed successfully!")
        print(f"   Workflow ID: {result.workflow_id}")
        print(f"   Processing time: {result.processing_time:.2f} seconds")
        print(f"   Overall confidence: {result.confidence:.2f}")
        print(f"   Quality score: {result.quality_score:.2f}")
        print(f"   Issues found: {len(result.issues)}")
        print()
        
        # Show key findings
        final_analysis = result.final_analysis
        content_analysis = final_analysis.get("content_analysis_summary", {})
        scientific_findings = final_analysis.get("scientific_findings", {})
        
        print("🔍 Key Findings:")
        print(f"   PXRD content detected: {content_analysis.get('pxrd_content_found', False)}")
        
        phase_count = len(scientific_findings.get("phase_identifications", []))
        print(f"   Phases identified: {phase_count}")
        
        if phase_count > 0:
            print("   Identified phases:")
            for i, phase_id in enumerate(scientific_findings.get("phase_identifications", [])[:3]):
                analysis = phase_id.get("analysis", {})
                if hasattr(analysis, 'content'):
                    # Parse LLM response if it's a string
                    import json
                    try:
                        parsed = json.loads(analysis.content)
                        phase_info = parsed.get("phase_identification", {})
                        if phase_info.get("possible_phases"):
                            top_phase = phase_info["possible_phases"][0]
                            print(f"     {i+1}. {top_phase.get('phase_name', 'Unknown')} "
                                  f"(confidence: {top_phase.get('confidence', 0):.2f})")
                    except:
                        print(f"     {i+1}. Phase analysis available")
        
        print()
        
        # Show quality assessment
        quality_assessment = final_analysis.get("quality_assessment", {})
        if quality_assessment.get("issues_identified"):
            print("⚠️  Issues identified:")
            for issue in quality_assessment["issues_identified"][:3]:  # Show first 3
                print(f"   • {issue}")
            if len(quality_assessment["issues_identified"]) > 3:
                print(f"   ... and {len(quality_assessment['issues_identified']) - 3} more")
            print()
        
        # Show recommendations
        recommendations = final_analysis.get("recommendations", [])
        if recommendations:
            print("💡 Recommendations:")
            for rec in recommendations[:3]:  # Show first 3
                print(f"   • {rec}")
            if len(recommendations) > 3:
                print(f"   ... and {len(recommendations) - 3} more")
            print()
        
        # Generate reports
        print("📊 Generating reports...")
        report_generator = ReportGenerator()
        
        try:
            reports = report_generator.generate_report(
                result.final_analysis,
                report_type=ReportType.DETAILED,
                formats=[ReportFormat.HTML, ReportFormat.JSON, ReportFormat.MARKDOWN]
            )
            
            print("✅ Reports generated:")
            for report in reports:
                print(f"   • {report.format.value.upper()}: {report.file_path}")
                print(f"     Size: {report.file_size / 1024:.1f} KB")
            
        except Exception as e:
            print(f"⚠️  Report generation encountered issues: {e}")
            print("   Raw results are still available in the workflow result object")
        
        return result
        
    except Exception as e:
        print(f"❌ Analysis failed: {str(e)}")
        print(f"   Error type: {type(e).__name__}")
        
        # Show some debugging information
        if hasattr(e, 'category'):
            print(f"   Error category: {e.category.value}")
        if hasattr(e, 'severity'):
            print(f"   Error severity: {e.severity.value}")
        
        return None


async def configuration_example():
    """
    Example of customizing system configuration
    """
    print("\n🔧 Configuration Example")
    print("=" * 30)
    
    # Show current settings
    print("📋 Current configuration:")
    print(f"   Max PDF pages: {settings.processing.max_pdf_pages}")
    print(f"   Min image resolution: {settings.processing.min_image_resolution}")
    print(f"   Auto-approve confidence: {settings.validation.auto_approve_confidence}")
    print(f"   Primary LLM model: {settings.llm.primary_model}")
    print()
    
    # Customize settings for this analysis
    print("⚙️  Customizing settings for high-quality analysis:")
    original_confidence = settings.validation.auto_approve_confidence
    original_peak_height = settings.analysis.min_peak_height
    
    # Increase quality thresholds
    settings.validation.auto_approve_confidence = 0.9
    settings.analysis.min_peak_height = 0.03
    
    print(f"   • Raised auto-approve confidence to {settings.validation.auto_approve_confidence}")
    print(f"   • Lowered min peak height to {settings.analysis.min_peak_height}")
    
    # You could run analysis here with these settings
    # result = await orchestrator.process_documents(input_data)
    
    # Restore original settings
    settings.validation.auto_approve_confidence = original_confidence
    settings.analysis.min_peak_height = original_peak_height
    
    print("   • Settings restored to defaults")


def validate_environment():
    """
    Check if the environment is properly configured
    """
    print("🔍 Environment Validation")
    print("=" * 25)
    
    issues = []
    
    # Check API keys
    if not os.getenv('ANTHROPIC_API_KEY'):
        issues.append("Missing ANTHROPIC_API_KEY environment variable")
    else:
        print("✅ Anthropic API key found")
    
    if not os.getenv('OPENAI_API_KEY'):
        issues.append("Missing OPENAI_API_KEY environment variable")
    else:
        print("✅ OpenAI API key found")
    
    # Check configuration
    config_issues = settings.validate()
    if config_issues:
        issues.extend(config_issues)
    else:
        print("✅ Configuration valid")
    
    # Check directories
    directories = settings.get_directories()
    for name, path in directories.items():
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            print(f"📁 Created directory: {name} -> {path}")
        else:
            print(f"✅ Directory exists: {name} -> {path}")
    
    if issues:
        print("\n⚠️  Issues found:")
        for issue in issues:
            print(f"   • {issue}")
        print("\n🛠️  Please resolve these issues before running the analysis.")
        return False
    
    print("\n✅ Environment validation passed!")
    return True


async def main():
    """
    Main example function
    """
    print("🧪 PXRD Analysis Workflow - Complete Example")
    print("=" * 45)
    print()
    
    # Validate environment first
    if not validate_environment():
        return
    
    print()
    
    # Show configuration example
    await configuration_example()
    
    print()
    
    # Check if sample data exists
    sample_pdf = Path("sample_data/research_paper.pdf")
    sample_tif = Path("sample_data/diffraction_pattern.tif")
    
    if not sample_pdf.exists() or not sample_tif.exists():
        print("📝 Note: Sample data files not found.")
        print("   To run the full example, provide:")
        print(f"   • PDF file at: {sample_pdf}")
        print(f"   • TIF file at: {sample_tif}")
        print()
        print("   For now, the workflow will demonstrate with the provided file paths")
        print("   (though actual processing will fail without real files)")
        print()
        
        # Create sample data directory
        sample_pdf.parent.mkdir(exist_ok=True)
    
    # Run basic analysis (will show error handling if files don't exist)
    result = await basic_pxrd_analysis()
    
    print()
    print("🎉 Example completed!")
    
    if result:
        print("   The workflow executed successfully and generated comprehensive results.")
        print("   Check the generated reports for detailed analysis.")
    else:
        print("   The workflow encountered issues, but demonstrated error handling.")
        print("   Provide real PXRD data files to see the complete functionality.")


if __name__ == "__main__":
    # Run the example
    asyncio.run(main())