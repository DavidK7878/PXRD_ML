#!/usr/bin/env python3
"""
Direct PXRD Analysis - Bypasses the complex workflow and directly analyzes your PDFs
"""

import json
import os
import asyncio
from pathlib import Path
import anthropic
from config.settings import load_env_file

async def analyze_pxrd_directly():
    """Directly analyze PXRD data using Anthropic Claude"""
    
    # Load environment variables
    load_env_file()
    
    # Initialize Anthropic client
    api_key = os.environ.get('ANTHROPIC_API_KEY')
    if not api_key:
        print("❌ ANTHROPIC_API_KEY not found in environment")
        return
    
    client = anthropic.Anthropic(api_key=api_key)
    
    print("🔬 DIRECT PXRD ANALYSIS")
    print("=" * 50)
    
    # Load the processed PDF data
    processed_files = list(Path("data/processed").glob("*.json"))
    
    if not processed_files:
        print("❌ No processed PDF files found. Run the PDF processing first.")
        return
    
    for processed_file in processed_files:
        print(f"\n📄 Analyzing: {processed_file.name}")
        print("-" * 40)
        
        try:
            # Load extracted text
            with open(processed_file, 'r') as f:
                data = json.load(f)
            
            file_name = data.get('file_name', 'Unknown')
            extracted_texts = data.get('extracted_texts', [])
            
            # Combine all text content
            full_text = ""
            for text_block in extracted_texts:
                content = text_block.get('content', '')
                if content:
                    full_text += content + "\n\n"
            
            if not full_text.strip():
                print("❌ No text content found")
                continue
            
            print(f"📝 Extracted {len(full_text)} characters of text")
            
            # Create specialized PXRD analysis prompt
            prompt = f"""You are a world-class expert in Powder X-Ray Diffraction (PXRD) analysis and crystallography. 

Analyze the following scientific document that contains PXRD data and provide a comprehensive analysis.

DOCUMENT CONTENT:
{full_text[:8000]}  # Limit to first 8000 chars to avoid token limits

REQUIRED ANALYSIS:
1. **Equipment & Methods Detection:**
   - Identify X-ray diffractometer model and manufacturer
   - Extract radiation source details (wavelength, filters)
   - Note sample preparation methods
   
2. **PXRD Data Analysis:**
   - Identify peak positions (2θ values)
   - Extract d-spacing calculations 
   - Note intensity patterns and relative intensities
   - Assess peak sharpness and crystallinity
   
3. **Phase Identification:**
   - Identify crystalline phases present
   - Extract lattice parameters if given
   - Note crystal systems and space groups
   - Identify any impurity phases
   
4. **Structural Analysis:**
   - Extract unit cell dimensions
   - Note coordination environments
   - Identify structural motifs (MOF, COF, etc.)
   - Comment on framework stability
   
5. **Scientific Context:**
   - Summarize the research objectives
   - Note any temperature studies or environmental effects
   - Extract key conclusions about the materials

RESPONSE FORMAT:
Provide a structured JSON response with the following fields:
{{
  "equipment_detected": {{"instrument": "", "radiation": "", "details": ""}},
  "pxrd_data_found": true/false,
  "peak_positions": ["list of 2θ values if found"],
  "phases_identified": ["list of identified phases"],
  "lattice_parameters": {{"system": "", "a": "", "b": "", "c": ""}},
  "research_context": "summary of the research",
  "key_findings": ["list of main conclusions"],
  "confidence": 0.0-1.0,
  "assumptions": ["list of assumptions made"],
  "detailed_analysis": "comprehensive analysis text"
}}

Focus on extracting quantitative PXRD information and providing scientific insights about the crystalline materials studied."""
            
            print("🤖 Calling Anthropic Claude for analysis...")
            
            # Call Claude API
            message = client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=4000,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}]
            )
            
            response_content = message.content[0].text
            
            print("✅ Analysis completed!")
            print(f"📊 Tokens used: {message.usage.input_tokens} in, {message.usage.output_tokens} out")
            print(f"💰 Cost estimate: ${(message.usage.input_tokens * 0.003 + message.usage.output_tokens * 0.015) / 1000:.4f}")
            
            # Try to parse JSON response
            try:
                analysis = json.loads(response_content)
                
                print(f"\n🎯 ANALYSIS RESULTS FOR {file_name}:")
                print("=" * 60)
                
                # Equipment
                equipment = analysis.get('equipment_detected', {})
                if equipment:
                    print(f"🔬 Equipment: {equipment.get('instrument', 'Not specified')}")
                    print(f"☢️ Radiation: {equipment.get('radiation', 'Not specified')}")
                
                # PXRD Data
                print(f"📊 PXRD Data Found: {analysis.get('pxrd_data_found', False)}")
                print(f"🎯 Analysis Confidence: {analysis.get('confidence', 0):.2f}")
                
                # Peak positions
                peaks = analysis.get('peak_positions', [])
                if peaks:
                    print(f"📈 Peak Positions (2θ): {', '.join(map(str, peaks[:10]))}{'...' if len(peaks) > 10 else ''}")
                
                # Phases
                phases = analysis.get('phases_identified', [])
                if phases:
                    print(f"🧪 Phases Identified: {', '.join(phases)}")
                
                # Lattice parameters
                lattice = analysis.get('lattice_parameters', {})
                if lattice and lattice.get('system'):
                    print(f"📐 Crystal System: {lattice.get('system')}")
                    if lattice.get('a'):
                        print(f"📏 Lattice Parameters: a={lattice.get('a')}, b={lattice.get('b', 'N/A')}, c={lattice.get('c', 'N/A')}")
                
                # Key findings
                findings = analysis.get('key_findings', [])
                if findings:
                    print(f"\n💡 Key Findings:")
                    for i, finding in enumerate(findings[:5], 1):
                        print(f"   {i}. {finding}")
                
                # Research context
                context = analysis.get('research_context', '')
                if context:
                    print(f"\n📝 Research Context:")
                    print(f"   {context[:300]}{'...' if len(context) > 300 else ''}")
                
                # Detailed analysis
                detailed = analysis.get('detailed_analysis', '')
                if detailed:
                    print(f"\n🔬 Detailed Analysis:")
                    print(f"   {detailed[:500]}{'...' if len(detailed) > 500 else ''}")
                
                # Assumptions
                assumptions = analysis.get('assumptions', [])
                if assumptions:
                    print(f"\n🤔 Assumptions Made:")
                    for assumption in assumptions[:3]:
                        print(f"   • {assumption}")
                
                print("\n" + "=" * 60)
                
                # Save analysis result
                output_file = f"direct_analysis_{processed_file.stem}.json"
                with open(output_file, 'w') as f:
                    json.dump({
                        'source_file': file_name,
                        'analysis_timestamp': str(asyncio.get_event_loop().time()),
                        'llm_analysis': analysis,
                        'raw_response': response_content,
                        'token_usage': {
                            'input': message.usage.input_tokens,
                            'output': message.usage.output_tokens
                        }
                    }, f, indent=2)
                
                print(f"💾 Full analysis saved to: {output_file}")
                
            except json.JSONDecodeError:
                print("⚠️  Could not parse JSON response. Raw response:")
                print(response_content[:1000] + "..." if len(response_content) > 1000 else response_content)
                
                # Save raw response anyway
                with open(f"raw_analysis_{processed_file.stem}.txt", 'w') as f:
                    f.write(response_content)
                
        except Exception as e:
            print(f"❌ Error analyzing {processed_file}: {e}")
    
    print("\n🎉 Direct PXRD analysis completed!")

def main():
    """Main function"""
    print("🔬 DIRECT PXRD ANALYSIS TOOL")
    print("This bypasses the workflow and directly analyzes your PXRD data")
    print("=" * 60)
    
    # Change to script directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    # Check if processed files exist
    if not Path("data/processed").exists():
        print("❌ No processed data found.")
        print("💡 First run: python main.py --pdf-dir data/input")
        return
    
    # Run the analysis
    asyncio.run(analyze_pxrd_directly())

if __name__ == "__main__":
    main()