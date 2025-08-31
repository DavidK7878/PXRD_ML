"""
Report Generation Module for PXRD Analysis Workflow
Creates comprehensive reports in multiple formats with scientific formatting
"""
import logging
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
import base64

# Note: These would be installed via pip
# import matplotlib.pyplot as plt
# import matplotlib
# import numpy as np
# from jinja2 import Template, Environment, FileSystemLoader
# import markdown
# from weasyprint import HTML, CSS

from config import settings


class ReportFormat(Enum):
    """Available report formats"""
    JSON = "json"
    HTML = "html"
    PDF = "pdf"
    MARKDOWN = "markdown"
    CSV = "csv"
    EXCEL = "excel"


class ReportType(Enum):
    """Types of reports"""
    SUMMARY = "summary"
    DETAILED = "detailed"
    SCIENTIFIC = "scientific"
    VALIDATION = "validation"
    COMPARISON = "comparison"


@dataclass
class ReportSection:
    """Container for report section data"""
    title: str
    content: Any
    section_type: str
    metadata: Dict[str, Any]
    order: int = 0


@dataclass
class GeneratedReport:
    """Container for generated report"""
    report_id: str
    report_type: ReportType
    format: ReportFormat
    file_path: str
    generation_time: float
    metadata: Dict[str, Any]
    file_size: int


class ReportGenerator:
    """
    Advanced report generator for PXRD analysis results
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize template environment
        self.template_dir = Path(__file__).parent / "templates"
        self.template_dir.mkdir(exist_ok=True)
        
        # Create default templates if they don't exist
        self._create_default_templates()
        
        # Report configuration
        self.default_style = {
            "font_family": "Arial, sans-serif",
            "font_size": "12px",
            "heading_color": "#2c3e50",
            "table_border": "1px solid #ddd",
            "plot_dpi": 300,
            "plot_style": "seaborn-v0_8"
        }
    
    def generate_report(self, workflow_result: Dict[str, Any],
                       report_type: ReportType = ReportType.DETAILED,
                       formats: List[ReportFormat] = None,
                       output_dir: Optional[Path] = None) -> List[GeneratedReport]:
        """
        Generate comprehensive reports from workflow results
        
        Args:
            workflow_result: Complete workflow analysis results
            report_type: Type of report to generate
            formats: List of formats to generate (default: [HTML, JSON])
            output_dir: Output directory for reports
            
        Returns:
            List of GeneratedReport objects
        """
        if formats is None:
            formats = [ReportFormat.HTML, ReportFormat.JSON]
        
        if output_dir is None:
            output_dir = settings.get_directories()['outputs']
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Generating {report_type.value} report in {len(formats)} formats")
        
        generated_reports = []
        
        try:
            # Process workflow results into report sections
            report_sections = self._process_workflow_results(workflow_result, report_type)
            
            # Generate each requested format
            for format_type in formats:
                try:
                    report = self._generate_format_specific_report(
                        workflow_result, report_sections, report_type, format_type, output_dir
                    )
                    generated_reports.append(report)
                    
                except Exception as e:
                    self.logger.error(f"Failed to generate {format_type.value} report: {e}")
                    continue
            
            self.logger.info(f"Successfully generated {len(generated_reports)} reports")
            return generated_reports
            
        except Exception as e:
            self.logger.error(f"Report generation failed: {e}")
            raise
    
    def _process_workflow_results(self, workflow_result: Dict[str, Any],
                                report_type: ReportType) -> List[ReportSection]:
        """
        Process workflow results into structured report sections
        """
        sections = []
        
        # Executive Summary (always included)
        sections.append(self._create_executive_summary_section(workflow_result))
        
        # Input Files Summary
        sections.append(self._create_input_summary_section(workflow_result))
        
        # Processing Summary
        sections.append(self._create_processing_summary_section(workflow_result))
        
        if report_type in [ReportType.DETAILED, ReportType.SCIENTIFIC]:
            # Detailed analysis sections
            sections.extend(self._create_detailed_analysis_sections(workflow_result))
        
        if report_type == ReportType.SCIENTIFIC:
            # Scientific analysis sections
            sections.extend(self._create_scientific_sections(workflow_result))
        
        if report_type == ReportType.VALIDATION:
            # Validation-specific sections
            sections.extend(self._create_validation_sections(workflow_result))
        
        # Quality Assessment (always included)
        sections.append(self._create_quality_assessment_section(workflow_result))
        
        # Recommendations
        sections.append(self._create_recommendations_section(workflow_result))
        
        # Sort sections by order
        sections.sort(key=lambda x: x.order)
        
        return sections
    
    def _create_executive_summary_section(self, workflow_result: Dict[str, Any]) -> ReportSection:
        """Create executive summary section"""
        
        final_analysis = workflow_result.get("final_analysis", {})
        workflow_summary = final_analysis.get("workflow_summary", {})
        quality_assessment = final_analysis.get("quality_assessment", {})
        
        summary_content = {
            "workflow_id": workflow_result.get("workflow_id", "Unknown"),
            "processing_date": time.strftime("%Y-%m-%d %H:%M:%S", 
                                           time.localtime(workflow_summary.get("processing_date", time.time()))),
            "total_processing_time": f"{workflow_summary.get('total_processing_time', 0):.2f} seconds",
            "input_files": workflow_summary.get("input_files", {}),
            "overall_confidence": f"{quality_assessment.get('overall_confidence', 0):.2f}",
            "issues_count": len(quality_assessment.get("issues_identified", [])),
            "pxrd_content_found": final_analysis.get("content_analysis_summary", {}).get("pxrd_content_found", False),
            "phases_identified": len(final_analysis.get("scientific_findings", {}).get("phase_identifications", [])),
            "key_findings": self._extract_key_findings(workflow_result)
        }
        
        return ReportSection(
            title="Executive Summary",
            content=summary_content,
            section_type="summary",
            metadata={"critical": True},
            order=1
        )
    
    def _create_input_summary_section(self, workflow_result: Dict[str, Any]) -> ReportSection:
        """Create input files summary section"""
        
        input_files = workflow_result.get("input_files", {})
        
        input_content = {
            "pdf_files": [str(f) for f in input_files.get("pdf_files", [])],
            "image_files": [str(f) for f in input_files.get("image_files", [])],
            "total_files": len(input_files.get("pdf_files", [])) + len(input_files.get("image_files", [])),
            "metadata": input_files.get("metadata", {})
        }
        
        return ReportSection(
            title="Input Files",
            content=input_content,
            section_type="input_summary",
            metadata={},
            order=2
        )
    
    def _create_processing_summary_section(self, workflow_result: Dict[str, Any]) -> ReportSection:
        """Create processing summary section"""
        
        final_analysis = workflow_result.get("final_analysis", {})
        
        processing_content = {
            "stages_completed": final_analysis.get("workflow_summary", {}).get("stages_completed", []),
            "content_analysis": self._summarize_content_analysis(final_analysis.get("content_analysis_summary", {})),
            "data_extraction": self._summarize_data_extraction(final_analysis.get("data_extraction_summary", {})),
            "validation": self._summarize_validation(final_analysis.get("validation_summary", {}))
        }
        
        return ReportSection(
            title="Processing Summary",
            content=processing_content,
            section_type="processing",
            metadata={},
            order=3
        )
    
    def _create_detailed_analysis_sections(self, workflow_result: Dict[str, Any]) -> List[ReportSection]:
        """Create detailed analysis sections"""
        sections = []
        
        final_analysis = workflow_result.get("final_analysis", {})
        
        # Document Analysis Details
        if "content_analysis_summary" in final_analysis:
            content = self._create_document_analysis_content(final_analysis["content_analysis_summary"])
            sections.append(ReportSection(
                title="Document Analysis Details",
                content=content,
                section_type="document_analysis",
                metadata={},
                order=10
            ))
        
        # Image Classification Details
        sections.append(ReportSection(
            title="Image Classification Details", 
            content=self._create_image_classification_content(final_analysis.get("content_analysis_summary", {})),
            section_type="image_classification",
            metadata={},
            order=11
        ))
        
        # Data Extraction Details
        if "data_extraction_summary" in final_analysis:
            content = self._create_data_extraction_content(final_analysis["data_extraction_summary"])
            sections.append(ReportSection(
                title="Data Extraction Details",
                content=content,
                section_type="data_extraction",
                metadata={},
                order=12
            ))
        
        return sections
    
    def _create_scientific_sections(self, workflow_result: Dict[str, Any]) -> List[ReportSection]:
        """Create scientific analysis sections"""
        sections = []
        
        final_analysis = workflow_result.get("final_analysis", {})
        scientific_findings = final_analysis.get("scientific_findings", {})
        
        # Phase Identification
        if "phase_identifications" in scientific_findings:
            content = self._create_phase_identification_content(scientific_findings["phase_identifications"])
            sections.append(ReportSection(
                title="Phase Identification Results",
                content=content,
                section_type="phase_identification",
                metadata={"scientific": True},
                order=20
            ))
        
        # Structural Analysis
        if "structural_analyses" in scientific_findings:
            content = self._create_structural_analysis_content(scientific_findings["structural_analyses"])
            sections.append(ReportSection(
                title="Structural Analysis",
                content=content,
                section_type="structural_analysis",
                metadata={"scientific": True},
                order=21
            ))
        
        # Literature Comparison
        if "literature_comparisons" in scientific_findings:
            content = self._create_literature_comparison_content(scientific_findings["literature_comparisons"])
            sections.append(ReportSection(
                title="Literature Comparison",
                content=content,
                section_type="literature_comparison",
                metadata={"scientific": True},
                order=22
            ))
        
        return sections
    
    def _create_validation_sections(self, workflow_result: Dict[str, Any]) -> List[ReportSection]:
        """Create validation-specific sections"""
        sections = []
        
        final_analysis = workflow_result.get("final_analysis", {})
        human_validations = final_analysis.get("quality_assessment", {}).get("human_validations", [])
        
        if human_validations:
            content = self._create_human_validation_content(human_validations)
            sections.append(ReportSection(
                title="Human Validation Results",
                content=content,
                section_type="human_validation",
                metadata={"validation": True},
                order=15
            ))
        
        return sections
    
    def _create_quality_assessment_section(self, workflow_result: Dict[str, Any]) -> ReportSection:
        """Create quality assessment section"""
        
        quality_assessment = workflow_result.get("final_analysis", {}).get("quality_assessment", {})
        
        quality_content = {
            "overall_confidence": quality_assessment.get("overall_confidence", 0),
            "confidence_level": self._categorize_confidence(quality_assessment.get("overall_confidence", 0)),
            "issues_identified": quality_assessment.get("issues_identified", []),
            "issue_count": len(quality_assessment.get("issues_identified", [])),
            "processing_quality": workflow_result.get("quality_score", 0),
            "data_reliability": self._assess_data_reliability(workflow_result)
        }
        
        return ReportSection(
            title="Quality Assessment",
            content=quality_content,
            section_type="quality",
            metadata={"critical": True},
            order=90
        )
    
    def _create_recommendations_section(self, workflow_result: Dict[str, Any]) -> ReportSection:
        """Create recommendations section"""
        
        recommendations = workflow_result.get("final_analysis", {}).get("recommendations", [])
        
        recommendations_content = {
            "primary_recommendations": recommendations,
            "next_steps": self._generate_next_steps(workflow_result),
            "data_improvement_suggestions": self._generate_improvement_suggestions(workflow_result),
            "follow_up_analyses": self._suggest_follow_up_analyses(workflow_result)
        }
        
        return ReportSection(
            title="Recommendations & Next Steps",
            content=recommendations_content,
            section_type="recommendations",
            metadata={},
            order=95
        )
    
    def _generate_format_specific_report(self, workflow_result: Dict[str, Any],
                                       sections: List[ReportSection],
                                       report_type: ReportType,
                                       format_type: ReportFormat,
                                       output_dir: Path) -> GeneratedReport:
        """
        Generate report in specific format
        """
        workflow_id = workflow_result.get("workflow_id", "unknown")
        timestamp = int(time.time())
        
        if format_type == ReportFormat.JSON:
            return self._generate_json_report(workflow_result, sections, report_type, output_dir, workflow_id, timestamp)
        elif format_type == ReportFormat.HTML:
            return self._generate_html_report(sections, report_type, output_dir, workflow_id, timestamp)
        elif format_type == ReportFormat.PDF:
            return self._generate_pdf_report(sections, report_type, output_dir, workflow_id, timestamp)
        elif format_type == ReportFormat.MARKDOWN:
            return self._generate_markdown_report(sections, report_type, output_dir, workflow_id, timestamp)
        elif format_type == ReportFormat.CSV:
            return self._generate_csv_report(workflow_result, sections, report_type, output_dir, workflow_id, timestamp)
        else:
            raise ValueError(f"Unsupported report format: {format_type}")
    
    def _generate_json_report(self, workflow_result: Dict[str, Any], sections: List[ReportSection],
                            report_type: ReportType, output_dir: Path, workflow_id: str, timestamp: int) -> GeneratedReport:
        """Generate JSON format report"""
        
        filename = f"pxrd_analysis_{report_type.value}_{workflow_id}_{timestamp}.json"
        file_path = output_dir / filename
        
        report_data = {
            "report_metadata": {
                "report_id": f"{workflow_id}_{timestamp}",
                "report_type": report_type.value,
                "generation_time": timestamp,
                "workflow_id": workflow_id
            },
            "sections": [
                {
                    "title": section.title,
                    "content": section.content,
                    "section_type": section.section_type,
                    "metadata": section.metadata,
                    "order": section.order
                }
                for section in sections
            ],
            "raw_workflow_result": workflow_result
        }
        
        with open(file_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        return GeneratedReport(
            report_id=f"{workflow_id}_{timestamp}",
            report_type=report_type,
            format=ReportFormat.JSON,
            file_path=str(file_path),
            generation_time=time.time() - timestamp,
            metadata={"sections_count": len(sections)},
            file_size=file_path.stat().st_size
        )
    
    def _generate_html_report(self, sections: List[ReportSection], report_type: ReportType,
                            output_dir: Path, workflow_id: str, timestamp: int) -> GeneratedReport:
        """Generate HTML format report"""
        
        filename = f"pxrd_analysis_{report_type.value}_{workflow_id}_{timestamp}.html"
        file_path = output_dir / filename
        
        # Generate HTML content
        html_content = self._create_html_content(sections, report_type, workflow_id)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return GeneratedReport(
            report_id=f"{workflow_id}_{timestamp}",
            report_type=report_type,
            format=ReportFormat.HTML,
            file_path=str(file_path),
            generation_time=time.time() - timestamp,
            metadata={"sections_count": len(sections)},
            file_size=file_path.stat().st_size
        )
    
    def _generate_pdf_report(self, sections: List[ReportSection], report_type: ReportType,
                           output_dir: Path, workflow_id: str, timestamp: int) -> GeneratedReport:
        """Generate PDF format report"""
        
        filename = f"pxrd_analysis_{report_type.value}_{workflow_id}_{timestamp}.pdf"
        file_path = output_dir / filename
        
        # First generate HTML, then convert to PDF
        html_content = self._create_html_content(sections, report_type, workflow_id)
        
        # Mock PDF generation (would use weasyprint in real implementation)
        with open(file_path.with_suffix('.html'), 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        # Create a placeholder PDF file
        with open(file_path, 'w') as f:
            f.write("PDF Report Placeholder - Use weasyprint to convert HTML to PDF")
        
        return GeneratedReport(
            report_id=f"{workflow_id}_{timestamp}",
            report_type=report_type,
            format=ReportFormat.PDF,
            file_path=str(file_path),
            generation_time=time.time() - timestamp,
            metadata={"sections_count": len(sections), "note": "PDF conversion requires weasyprint"},
            file_size=file_path.stat().st_size
        )
    
    def _generate_markdown_report(self, sections: List[ReportSection], report_type: ReportType,
                                output_dir: Path, workflow_id: str, timestamp: int) -> GeneratedReport:
        """Generate Markdown format report"""
        
        filename = f"pxrd_analysis_{report_type.value}_{workflow_id}_{timestamp}.md"
        file_path = output_dir / filename
        
        markdown_content = self._create_markdown_content(sections, report_type, workflow_id)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        return GeneratedReport(
            report_id=f"{workflow_id}_{timestamp}",
            report_type=report_type,
            format=ReportFormat.MARKDOWN,
            file_path=str(file_path),
            generation_time=time.time() - timestamp,
            metadata={"sections_count": len(sections)},
            file_size=file_path.stat().st_size
        )
    
    def _generate_csv_report(self, workflow_result: Dict[str, Any], sections: List[ReportSection],
                           report_type: ReportType, output_dir: Path, workflow_id: str, timestamp: int) -> GeneratedReport:
        """Generate CSV format report (tabular data only)"""
        
        filename = f"pxrd_analysis_{report_type.value}_{workflow_id}_{timestamp}.csv"
        file_path = output_dir / filename
        
        # Extract tabular data from sections
        csv_content = self._create_csv_content(workflow_result, sections)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(csv_content)
        
        return GeneratedReport(
            report_id=f"{workflow_id}_{timestamp}",
            report_type=report_type,
            format=ReportFormat.CSV,
            file_path=str(file_path),
            generation_time=time.time() - timestamp,
            metadata={"sections_count": len(sections), "note": "Contains only tabular data"},
            file_size=file_path.stat().st_size
        )
    
    def _create_html_content(self, sections: List[ReportSection], report_type: ReportType, workflow_id: str) -> str:
        """Create HTML report content"""
        
        html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PXRD Analysis Report - {workflow_id}</title>
    <style>
        body {{ font-family: {font_family}; font-size: {font_size}; line-height: 1.6; margin: 20px; }}
        h1, h2, h3 {{ color: {heading_color}; }}
        h1 {{ border-bottom: 3px solid {heading_color}; padding-bottom: 10px; }}
        h2 {{ border-bottom: 1px solid #ccc; padding-bottom: 5px; }}
        .section {{ margin-bottom: 30px; padding: 20px; border: 1px solid #e0e0e0; border-radius: 5px; }}
        .critical {{ border-left: 5px solid #e74c3c; }}
        .scientific {{ border-left: 5px solid #3498db; }}
        .validation {{ border-left: 5px solid #f39c12; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ border: {table_border}; padding: 8px 12px; text-align: left; }}
        th {{ background-color: #f8f9fa; font-weight: bold; }}
        .metric {{ display: inline-block; margin: 10px; padding: 15px; background-color: #f8f9fa; border-radius: 5px; text-align: center; }}
        .metric-value {{ font-size: 1.5em; font-weight: bold; color: {heading_color}; }}
        .metric-label {{ font-size: 0.9em; color: #666; }}
        .issue-list {{ background-color: #fff3cd; padding: 10px; border-radius: 5px; }}
        .recommendation {{ background-color: #e8f5e8; padding: 15px; border-radius: 5px; margin: 10px 0; }}
    </style>
</head>
<body>
    <h1>PXRD Analysis Report</h1>
    <div class="report-info">
        <p><strong>Workflow ID:</strong> {workflow_id}</p>
        <p><strong>Report Type:</strong> {report_type}</p>
        <p><strong>Generated:</strong> {generation_time}</p>
    </div>
    
    {sections_html}
    
    <footer style="margin-top: 50px; padding-top: 20px; border-top: 1px solid #ccc; text-align: center; color: #666;">
        <p>Generated by PXRD Analysis Workflow System</p>
    </footer>
</body>
</html>
        """.format(
            workflow_id=workflow_id,
            report_type=report_type.value.title(),
            generation_time=time.strftime("%Y-%m-%d %H:%M:%S"),
            sections_html=self._render_html_sections(sections),
            **self.default_style
        )
        
        return html_template
    
    def _render_html_sections(self, sections: List[ReportSection]) -> str:
        """Render sections as HTML"""
        
        html_sections = []
        
        for section in sections:
            section_class = "section"
            if section.metadata.get("critical"):
                section_class += " critical"
            elif section.metadata.get("scientific"):
                section_class += " scientific"
            elif section.metadata.get("validation"):
                section_class += " validation"
            
            section_html = f'<div class="{section_class}"><h2>{section.title}</h2>'
            section_html += self._render_section_content_html(section)
            section_html += '</div>'
            
            html_sections.append(section_html)
        
        return '\n'.join(html_sections)
    
    def _render_section_content_html(self, section: ReportSection) -> str:
        """Render section content as HTML"""
        
        if section.section_type == "summary":
            return self._render_summary_html(section.content)
        elif section.section_type == "quality":
            return self._render_quality_html(section.content)
        elif section.section_type == "recommendations":
            return self._render_recommendations_html(section.content)
        else:
            # Generic content rendering
            return self._render_generic_content_html(section.content)
    
    def _render_summary_html(self, content: Dict[str, Any]) -> str:
        """Render summary content as HTML"""
        
        html = f"""
        <div class="metric">
            <div class="metric-value">{content.get('overall_confidence', 'N/A')}</div>
            <div class="metric-label">Overall Confidence</div>
        </div>
        <div class="metric">
            <div class="metric-value">{content.get('phases_identified', 0)}</div>
            <div class="metric-label">Phases Identified</div>
        </div>
        <div class="metric">
            <div class="metric-value">{content.get('total_processing_time', 'N/A')}</div>
            <div class="metric-label">Processing Time</div>
        </div>
        
        <h3>Key Findings</h3>
        <ul>
        """
        
        for finding in content.get('key_findings', []):
            html += f"<li>{finding}</li>"
        
        html += "</ul>"
        
        return html
    
    def _render_quality_html(self, content: Dict[str, Any]) -> str:
        """Render quality assessment as HTML"""
        
        confidence_level = content.get('confidence_level', 'Unknown')
        color_map = {
            'High': '#27ae60',
            'Medium': '#f39c12', 
            'Low': '#e74c3c'
        }
        color = color_map.get(confidence_level, '#95a5a6')
        
        html = f"""
        <div class="metric">
            <div class="metric-value" style="color: {color};">{confidence_level}</div>
            <div class="metric-label">Confidence Level</div>
        </div>
        """
        
        if content.get('issues_identified'):
            html += '<div class="issue-list"><h3>Issues Identified</h3><ul>'
            for issue in content['issues_identified']:
                html += f"<li>{issue}</li>"
            html += '</ul></div>'
        
        return html
    
    def _render_recommendations_html(self, content: Dict[str, Any]) -> str:
        """Render recommendations as HTML"""
        
        html = "<h3>Primary Recommendations</h3>"
        
        for rec in content.get('primary_recommendations', []):
            html += f'<div class="recommendation">{rec}</div>'
        
        if content.get('next_steps'):
            html += "<h3>Next Steps</h3><ul>"
            for step in content['next_steps']:
                html += f"<li>{step}</li>"
            html += "</ul>"
        
        return html
    
    def _render_generic_content_html(self, content: Any) -> str:
        """Render generic content as HTML"""
        
        if isinstance(content, dict):
            html = "<dl>"
            for key, value in content.items():
                html += f"<dt><strong>{key.replace('_', ' ').title()}:</strong></dt>"
                html += f"<dd>{value}</dd>"
            html += "</dl>"
            return html
        elif isinstance(content, list):
            html = "<ul>"
            for item in content:
                html += f"<li>{item}</li>"
            html += "</ul>"
            return html
        else:
            return f"<p>{content}</p>"
    
    def _create_markdown_content(self, sections: List[ReportSection], report_type: ReportType, workflow_id: str) -> str:
        """Create Markdown report content"""
        
        markdown_lines = [
            f"# PXRD Analysis Report",
            f"",
            f"**Workflow ID:** {workflow_id}",
            f"**Report Type:** {report_type.value.title()}",
            f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"",
            f"---",
            f""
        ]
        
        for section in sections:
            markdown_lines.append(f"## {section.title}")
            markdown_lines.append("")
            
            # Render section content as markdown
            content_md = self._render_section_content_markdown(section)
            markdown_lines.append(content_md)
            markdown_lines.append("")
        
        return "\n".join(markdown_lines)
    
    def _render_section_content_markdown(self, section: ReportSection) -> str:
        """Render section content as Markdown"""
        
        content = section.content
        
        if isinstance(content, dict):
            lines = []
            for key, value in content.items():
                lines.append(f"**{key.replace('_', ' ').title()}:** {value}")
            return "\n".join(lines)
        elif isinstance(content, list):
            return "\n".join(f"- {item}" for item in content)
        else:
            return str(content)
    
    def _create_csv_content(self, workflow_result: Dict[str, Any], sections: List[ReportSection]) -> str:
        """Create CSV report content (extract tabular data)"""
        
        csv_lines = ["Section,Key,Value"]
        
        for section in sections:
            if isinstance(section.content, dict):
                for key, value in section.content.items():
                    # Clean value for CSV
                    csv_value = str(value).replace(',', ';').replace('\n', ' ')
                    csv_lines.append(f'"{section.title}","{key}","{csv_value}"')
        
        return "\n".join(csv_lines)
    
    def _create_default_templates(self):
        """Create default report templates"""
        # This would create Jinja2 templates for different report types
        pass
    
    # Helper methods for content creation
    def _extract_key_findings(self, workflow_result: Dict[str, Any]) -> List[str]:
        """Extract key findings from workflow results"""
        findings = []
        
        final_analysis = workflow_result.get("final_analysis", {})
        
        # PXRD content detection
        if final_analysis.get("content_analysis_summary", {}).get("pxrd_content_found"):
            findings.append("PXRD content successfully detected in input materials")
        
        # Phase identification
        phase_count = len(final_analysis.get("scientific_findings", {}).get("phase_identifications", []))
        if phase_count > 0:
            findings.append(f"{phase_count} crystalline phase(s) identified")
        
        # Quality assessment
        quality_score = workflow_result.get("quality_score", 0)
        if quality_score > 0.8:
            findings.append("High-quality data with reliable analysis results")
        elif quality_score < 0.5:
            findings.append("Analysis quality concerns identified - manual review recommended")
        
        # Issues
        issues_count = len(workflow_result.get("issues", []))
        if issues_count == 0:
            findings.append("No significant processing issues encountered")
        
        return findings if findings else ["Analysis completed with standard results"]
    
    def _summarize_content_analysis(self, content_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize content analysis results"""
        return {
            "pxrd_content_found": content_analysis.get("pxrd_content_found", False),
            "documents_analyzed": len(content_analysis.get("document_analysis", [])),
            "images_classified": len(content_analysis.get("image_classifications", [])),
            "average_confidence": np.mean(content_analysis.get("confidence_scores", [0])) if content_analysis.get("confidence_scores") else 0
        }
    
    def _summarize_data_extraction(self, data_extraction: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize data extraction results"""
        return {
            "datasets_extracted": len(data_extraction.get("extracted_datasets", [])),
            "extraction_issues": len(data_extraction.get("extraction_issues", [])),
            "average_confidence": np.mean(data_extraction.get("confidence_scores", [0])) if data_extraction.get("confidence_scores") else 0
        }
    
    def _summarize_validation(self, validation: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize validation results"""
        return {
            "datasets_validated": len(validation.get("validated_datasets", [])),
            "validation_issues": len(validation.get("validation_issues", [])),
            "overall_confidence": validation.get("overall_confidence", 0),
            "requires_human_review": validation.get("requires_human_review", False)
        }
    
    def _categorize_confidence(self, confidence: float) -> str:
        """Categorize confidence score"""
        if confidence >= 0.8:
            return "High"
        elif confidence >= 0.6:
            return "Medium"
        else:
            return "Low"
    
    def _assess_data_reliability(self, workflow_result: Dict[str, Any]) -> str:
        """Assess overall data reliability"""
        quality_score = workflow_result.get("quality_score", 0)
        confidence = workflow_result.get("confidence", 0)
        issues_count = len(workflow_result.get("issues", []))
        
        if quality_score > 0.8 and confidence > 0.8 and issues_count == 0:
            return "Highly Reliable"
        elif quality_score > 0.6 and confidence > 0.6 and issues_count <= 2:
            return "Reliable"
        elif quality_score > 0.4 and confidence > 0.4:
            return "Moderately Reliable"
        else:
            return "Questionable Reliability"
    
    def _generate_next_steps(self, workflow_result: Dict[str, Any]) -> List[str]:
        """Generate next steps recommendations"""
        steps = []
        
        confidence = workflow_result.get("confidence", 0)
        quality_score = workflow_result.get("quality_score", 0)
        
        if confidence < 0.7:
            steps.append("Consider manual review of results due to low confidence")
        
        if quality_score < 0.6:
            steps.append("Re-examine input data quality and preprocessing parameters")
        
        final_analysis = workflow_result.get("final_analysis", {})
        if not final_analysis.get("content_analysis_summary", {}).get("pxrd_content_found"):
            steps.append("Verify that input documents contain X-ray diffraction data")
        
        if not steps:
            steps.append("Results are ready for scientific interpretation and publication")
        
        return steps
    
    def _generate_improvement_suggestions(self, workflow_result: Dict[str, Any]) -> List[str]:
        """Generate data improvement suggestions"""
        suggestions = []
        
        issues = workflow_result.get("issues", [])
        
        for issue in issues:
            if "resolution" in issue.lower():
                suggestions.append("Consider higher resolution imaging for better peak definition")
            elif "noise" in issue.lower():
                suggestions.append("Improve signal-to-noise ratio through longer measurement times")
            elif "background" in issue.lower():
                suggestions.append("Optimize sample preparation to reduce background scatter")
        
        return suggestions
    
    def _suggest_follow_up_analyses(self, workflow_result: Dict[str, Any]) -> List[str]:
        """Suggest follow-up analyses"""
        suggestions = []
        
        final_analysis = workflow_result.get("final_analysis", {})
        phase_count = len(final_analysis.get("scientific_findings", {}).get("phase_identifications", []))
        
        if phase_count > 1:
            suggestions.append("Quantitative phase analysis to determine phase fractions")
        
        if phase_count >= 1:
            suggestions.append("Rietveld refinement for precise structural parameters")
            suggestions.append("Texture analysis if preferred orientation is suspected")
        
        return suggestions
    
    # Content creation helper methods (placeholders for specific sections)
    def _create_document_analysis_content(self, content_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Create document analysis content section"""
        return {
            "summary": "Document analysis results",
            "documents_processed": len(content_analysis.get("document_analysis", [])),
            "analysis_details": content_analysis
        }
    
    def _create_image_classification_content(self, content_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Create image classification content section"""
        return {
            "summary": "Image classification results", 
            "images_processed": len(content_analysis.get("image_classifications", [])),
            "classification_details": content_analysis
        }
    
    def _create_data_extraction_content(self, data_extraction: Dict[str, Any]) -> Dict[str, Any]:
        """Create data extraction content section"""
        return {
            "summary": "Data extraction results",
            "datasets_extracted": len(data_extraction.get("extracted_datasets", [])),
            "extraction_details": data_extraction
        }
    
    def _create_phase_identification_content(self, phase_identifications: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create phase identification content section"""
        return {
            "phases_found": len(phase_identifications),
            "identification_results": phase_identifications
        }
    
    def _create_structural_analysis_content(self, structural_analyses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create structural analysis content section"""
        return {
            "analyses_performed": len(structural_analyses),
            "structural_results": structural_analyses
        }
    
    def _create_literature_comparison_content(self, literature_comparisons: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create literature comparison content section"""
        return {
            "comparisons_made": len(literature_comparisons),
            "comparison_results": literature_comparisons
        }
    
    def _create_human_validation_content(self, human_validations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create human validation content section"""
        return {
            "validations_completed": len(human_validations),
            "validation_results": human_validations
        }