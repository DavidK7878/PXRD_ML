#!/usr/bin/env python3
"""
Simple report opener and viewer for PXRD analysis results
"""

import json
import os
from pathlib import Path
import webbrowser
from datetime import datetime

def find_latest_reports():
    """Find the most recent report files"""
    outputs_dir = Path("outputs")
    
    if not outputs_dir.exists():
        print("❌ No outputs directory found")
        return None, None
    
    # Find latest HTML and JSON files
    html_files = list(outputs_dir.glob("*.html"))
    json_files = list(outputs_dir.glob("*.json"))
    
    if not html_files and not json_files:
        print("❌ No report files found")
        return None, None
    
    # Sort by modification time (most recent first)
    if html_files:
        latest_html = sorted(html_files, key=lambda x: x.stat().st_mtime, reverse=True)[0]
    else:
        latest_html = None
        
    if json_files:
        latest_json = sorted(json_files, key=lambda x: x.stat().st_mtime, reverse=True)[0]
    else:
        latest_json = None
    
    return latest_html, latest_json

def display_json_summary(json_file):
    """Display a nice summary of the JSON results"""
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        print("=" * 70)
        print("📊 PXRD ANALYSIS RESULTS SUMMARY")
        print("=" * 70)
        
        # Get report metadata
        metadata = data.get('report_metadata', {})
        print(f"📄 Report ID: {metadata.get('report_id', 'Unknown')}")
        print(f"📅 Generated: {metadata.get('generation_time', 'Unknown')}")
        print(f"🔬 Report Type: {metadata.get('report_type', 'Unknown')}")
        
        # Find executive summary section
        sections = data.get('sections', [])
        exec_summary = None
        for section in sections:
            if section.get('title') == 'Executive Summary':
                exec_summary = section.get('content', {})
                break
        
        if exec_summary:
            print("\n" + "=" * 40)
            print("📋 EXECUTIVE SUMMARY")
            print("=" * 40)
            print(f"⏱️  Processing Time: {exec_summary.get('total_processing_time', 'Unknown')}")
            print(f"🎯 Overall Confidence: {exec_summary.get('overall_confidence', 'Unknown')}")
            print(f"🔍 PXRD Content Found: {exec_summary.get('pxrd_content_found', 'Unknown')}")
            print(f"🧪 Phases Identified: {exec_summary.get('phases_identified', 'Unknown')}")
            print(f"⚠️  Issues Count: {exec_summary.get('issues_count', 'Unknown')}")
            
            # Key findings
            key_findings = exec_summary.get('key_findings', [])
            if key_findings:
                print(f"\n💡 Key Findings:")
                for i, finding in enumerate(key_findings, 1):
                    print(f"   {i}. {finding}")
        
        # Look for raw workflow results
        raw_results = data.get('raw_workflow_result', {})
        if raw_results:
            print("\n" + "=" * 40)
            print("🔬 DETAILED ANALYSIS")
            print("=" * 40)
            
            # Workflow summary
            workflow_summary = raw_results.get('workflow_summary', {})
            if workflow_summary:
                print(f"🆔 Workflow ID: {workflow_summary.get('workflow_id', 'Unknown')}")
                stages = workflow_summary.get('stages_completed', [])
                print(f"✅ Stages Completed: {len(stages)}")
                for stage in stages[:5]:  # Show first 5 stages
                    print(f"   • {stage.replace('WorkflowStage.', '')}")
            
            # Content analysis
            content_analysis = raw_results.get('content_analysis_summary', {})
            if content_analysis:
                print(f"\n📖 Document Analysis:")
                doc_analysis = content_analysis.get('document_analysis', [])
                for i, doc in enumerate(doc_analysis[:2]):  # Show first 2 docs
                    print(f"   📄 Document {i+1}: {doc.get('file_path', 'Unknown')}")
                    print(f"      Quality Score: {doc.get('quality_score', 0):.3f}")
                    
                    # Check if this has real LLM response (not mock)
                    llm_response = doc.get('llm_response', '')
                    if 'mock' in llm_response.lower():
                        print("      🚨 Status: MOCK RESPONSE (not real analysis)")
                    else:
                        print("      ✅ Status: REAL LLM ANALYSIS")
            
            # Scientific findings
            scientific = raw_results.get('scientific_findings', {})
            if scientific:
                print(f"\n🧪 Scientific Findings:")
                phase_ids = scientific.get('phase_identifications', [])
                struct_analyses = scientific.get('structural_analyses', [])
                print(f"   🔍 Phase Identifications: {len(phase_ids)}")
                print(f"   📐 Structural Analyses: {len(struct_analyses)}")
            
            # Human validations
            human_vals = raw_results.get('quality_assessment', {}).get('human_validations', [])
            if human_vals:
                print(f"\n👥 Human Validations: {len(human_vals)}")
                for val in human_vals[:2]:
                    print(f"   👤 Reviewer: {val.get('reviewer', 'Unknown')}")
                    print(f"   ✅ Approved: {val.get('approved', 'Unknown')}")
                    print(f"   🎯 Confidence: {val.get('confidence', 'Unknown')}")
                    print(f"   💬 Comments: {val.get('comments', 'None')}")
        
        print("\n" + "=" * 70)
        
    except Exception as e:
        print(f"❌ Error reading JSON file: {e}")

def open_html_report(html_file):
    """Try to open HTML report in various ways"""
    if not html_file:
        print("❌ No HTML file to open")
        return False
    
    print(f"🌐 Attempting to open HTML report: {html_file.name}")
    
    # Method 1: Try webbrowser module
    try:
        file_url = f"file://{html_file.absolute()}"
        webbrowser.open(file_url)
        print("✅ Opened in default browser using webbrowser module")
        return True
    except Exception as e:
        print(f"⚠️  Method 1 failed: {e}")
    
    # Method 2: Try os.system with open command (macOS)
    try:
        os.system(f'open "{html_file.absolute()}"')
        print("✅ Opened using macOS 'open' command")
        return True
    except Exception as e:
        print(f"⚠️  Method 2 failed: {e}")
    
    # Method 3: Create a simple HTTP server
    try:
        import http.server
        import socketserver
        import threading
        import time
        
        print("🚀 Starting local HTTP server to view report...")
        
        # Change to outputs directory
        os.chdir(html_file.parent)
        
        PORT = 8000
        Handler = http.server.SimpleHTTPRequestHandler
        
        with socketserver.TCPServer(("", PORT), Handler) as httpd:
            def serve():
                httpd.serve_forever()
            
            # Start server in background thread
            server_thread = threading.Thread(target=serve)
            server_thread.daemon = True
            server_thread.start()
            
            # Open browser
            url = f"http://localhost:{PORT}/{html_file.name}"
            webbrowser.open(url)
            
            print(f"✅ Report available at: {url}")
            print("📖 Report opened in browser!")
            print("🛑 Press Enter to stop the server...")
            input()
            
            httpd.shutdown()
            return True
            
    except Exception as e:
        print(f"⚠️  Method 3 failed: {e}")
    
    # Method 4: Just show the file path
    print(f"📁 HTML file location: {html_file.absolute()}")
    print("💡 Try opening this file manually in your browser")
    return False

def main():
    """Main function"""
    print("🔬 PXRD Analysis Report Opener")
    print("=" * 50)
    
    # Change to script directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    # Find latest reports
    html_file, json_file = find_latest_reports()
    
    if not html_file and not json_file:
        print("❌ No reports found. Run the analysis first!")
        return
    
    print(f"📄 Found reports:")
    if html_file:
        print(f"   🌐 HTML: {html_file.name}")
    if json_file:
        print(f"   📊 JSON: {json_file.name}")
    
    print("\n" + "=" * 50)
    print("Choose what to do:")
    print("1. 🌐 Open HTML report in browser")
    print("2. 📊 Display JSON summary in terminal")
    print("3. 🔍 Both (HTML + JSON summary)")
    print("4. 📋 List all available reports")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == '1' or choice == '3':
        if html_file:
            open_html_report(html_file)
        else:
            print("❌ No HTML file found")
    
    if choice == '2' or choice == '3':
        if json_file:
            display_json_summary(json_file)
        else:
            print("❌ No JSON file found")
    
    if choice == '4':
        outputs_dir = Path("outputs")
        if outputs_dir.exists():
            print("\n📁 All available reports:")
            for file in sorted(outputs_dir.glob("*.html"), key=lambda x: x.stat().st_mtime, reverse=True):
                mtime = datetime.fromtimestamp(file.stat().st_mtime)
                print(f"   🌐 {file.name} ({mtime.strftime('%Y-%m-%d %H:%M:%S')})")
            for file in sorted(outputs_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                mtime = datetime.fromtimestamp(file.stat().st_mtime)
                print(f"   📊 {file.name} ({mtime.strftime('%Y-%m-%d %H:%M:%S')})")

if __name__ == "__main__":
    main()