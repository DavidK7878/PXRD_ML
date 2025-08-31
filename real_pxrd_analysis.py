#!/usr/bin/env python3
"""
REAL PXRD Analysis - Properly analyzes the extracted detailed PXRD content
"""

import json
import os
import asyncio
from pathlib import Path
import anthropic
from config.settings import load_env_file

async def analyze_pxrd_with_full_content():
    """Analyze PXRD data with ALL extracted content properly formatted"""
    
    # Load environment variables
    load_env_file()
    
    # Initialize Anthropic client
    api_key = os.environ.get('ANTHROPIC_API_KEY')
    if not api_key:
        print("❌ ANTHROPIC_API_KEY not found in environment")
        return
    
    client = anthropic.Anthropic(api_key=api_key)
    
    print("🔬 REAL PXRD ANALYSIS WITH FULL CONTENT")
    print("=" * 60)
    
    # Load ONLY the PXRD1.pdf processed data
    pxrd1_file = Path("data/processed/pdf_processing_597e7826.json")  # This is PXRD1.pdf
    
    if not pxrd1_file.exists():
        print("❌ PXRD1.pdf processed file not found.")
        print("💡 Expected file: data/processed/pdf_processing_597e7826.json")
        return
    
    processed_files = [pxrd1_file]
    print(f"🎯 Focusing analysis on PXRD1.pdf only")
    
    for processed_file in processed_files:
        print(f"\n📄 Analyzing: {processed_file.name}")
        print("-" * 50)
        
        try:
            # Load extracted text
            with open(processed_file, 'r') as f:
                data = json.load(f)
            
            file_name = data.get('file_name', 'Unknown')
            extracted_texts = data.get('extracted_texts', [])
            
            print(f"📝 Found {len(extracted_texts)} text blocks")
            
            # Find PXRD-specific content
            pxrd_content = []
            crystal_data = []
            equipment_data = []
            
            for i, text_block in enumerate(extracted_texts):
                content = text_block.get('content', '').strip()
                page_num = text_block.get('page_number', 'Unknown')
                
                if not content:
                    continue
                
                # Check for PXRD equipment and methods
                if any(keyword in content.lower() for keyword in ['bruker', 'diffractometer', 'cu k', 'powder x-ray', 'pxrd']):
                    equipment_data.append(f"Page {page_num}: {content}")
                    print(f"✅ Found equipment data on page {page_num}")
                
                # Check for crystallographic data
                if any(keyword in content.lower() for keyword in ['crystal system', 'lattice', 'space group', 'unit cell', 'å', 'angstrom', '2θ', 'reflection']):
                    crystal_data.append(f"Page {page_num}: {content}")
                    print(f"✅ Found crystal data on page {page_num}")
                
                # General PXRD content
                if any(keyword in content.lower() for keyword in ['diffraction', 'peak', 'pattern', 'crystalline', 'phase']):
                    pxrd_content.append(f"Page {page_num}: {content[:500]}...")
            
            if not pxrd_content and not crystal_data and not equipment_data:
                print("❌ No PXRD-related content found")
                continue
            
            print(f"📊 Found {len(equipment_data)} equipment sections")
            print(f"📐 Found {len(crystal_data)} crystallographic sections")
            print(f"🔍 Found {len(pxrd_content)} PXRD content sections")
            
            # Combine all relevant content
            full_analysis_text = "\n\n".join([
                "=== EQUIPMENT AND METHODS ===",
                "\n\n".join(equipment_data[:5]),  # Top 5 equipment sections
                "\n\n=== CRYSTALLOGRAPHIC DATA ===",
                "\n\n".join(crystal_data[:5]),    # Top 5 crystal data sections
                "\n\n=== ADDITIONAL PXRD CONTENT ===",
                "\n\n".join(pxrd_content[:3])     # Top 3 general PXRD sections
            ])
            
            print(f"📝 Prepared {len(full_analysis_text)} characters for analysis")
            
            # Create specialized PXRD analysis prompt with detailed peak analysis
            prompt = f"""You are a world-class expert in Powder X-Ray Diffraction (PXRD) analysis and crystallography. 

I have extracted detailed content from a scientific paper containing PXRD data. Please provide a comprehensive analysis with special focus on PXRD pattern features.

EXTRACTED PXRD CONTENT:
{full_analysis_text}

REQUIRED COMPREHENSIVE ANALYSIS:

1. **Equipment & Instrumentation:**
   - Extract exact diffractometer model, manufacturer
   - Identify radiation source with precise wavelengths
   - Note detector types, measurement conditions, geometry
   - Document sample preparation methods and mounting

2. **PXRD Pattern Analysis (DETAILED):**
   - Calculate and identify major peak positions (2θ values) from lattice parameters
   - Convert peak positions to d-spacings using Bragg's law (λ = 2d sinθ)
   - Identify Miller indices (hkl) for major reflections
   - Predict strongest reflections based on crystal structure and space group
   - Calculate theoretical peak positions for comparison
   - Assess peak intensity patterns and structure factors
   - Comment on peak broadening and crystallite size effects

3. **Crystallographic Parameters & Peak Predictions:**
   - Extract exact lattice parameters (a, b, c, α, β, γ)
   - Identify crystal system and space group
   - Calculate unit cell volume and theoretical density
   - Predict allowed reflections from space group systematic absences
   - For cubic system with a=34.785 Å, calculate major d-spacings:
     * (100): d = a = 34.785 Å → 2θ ≈ 2.54° 
     * (110): d = a/√2 = 24.59 Å → 2θ ≈ 3.59°
     * (111): d = a/√3 = 20.09 Å → 2θ ≈ 4.40°
     * (200): d = a/2 = 17.39 Å → 2θ ≈ 5.08°

4. **Diffraction Analysis & Quality Assessment:**
   - Identify 2θ ranges measured and resolution
   - Extract peak positions, intensities, and widths if mentioned
   - Note reflection conditions and systematic absences
   - Comment on data quality metrics (R-factors, refinement statistics)
   - Assess peak sharpness, background, and signal-to-noise ratio
   - Identify any preferred orientation effects

5. **Phase Analysis & Pattern Interpretation:**
   - List all crystalline phases identified in patterns
   - Compare experimental vs. calculated patterns if mentioned
   - Note phase purity assessments and impurity peaks
   - Identify any peak assignments to specific reflections
   - Comment on pattern quality and indexing success

6. **Structural Insights from PXRD:**
   - Relate diffraction features to crystal structure
   - Comment on framework topology and pore structure
   - Identify characteristic reflections for MOF/porous materials
   - Note any temperature-dependent or environmental effects
   - Assess structural stability from pattern changes

7. **Advanced PXRD Features:**
   - Comment on any Rietveld refinement results
   - Note texture analysis or microstructure effects  
   - Identify peak asymmetry or splitting
   - Comment on anomalous scattering or special conditions
   - Note any in-situ or variable-temperature measurements

8. **Scientific Context & Applications:**
   - Summarize research objectives and materials studied
   - Note structure-property relationships
   - Extract conclusions about crystalline quality
   - Identify applications and significance

CRITICAL INSTRUCTIONS:
- Calculate specific 2θ values for major reflections from given lattice parameters
- Use Bragg's law: nλ = 2d sinθ with Cu Kα λ = 1.5406 Å
- For cubic systems, d_hkl = a/√(h²+k²+l²)
- Predict peak intensities based on structure factors and multiplicity
- Be quantitative with all angles, d-spacings, and Miller indices
- Focus extensively on pattern interpretation and peak analysis"""
            
            print("🤖 Calling Claude for detailed PXRD analysis...")
            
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
            
            # Display the analysis results
            print(f"\n" + "="*80)
            print(f"🎯 DETAILED PXRD ANALYSIS FOR {file_name}")
            print("="*80)
            print(response_content)
            print("="*80)
            
            # Save complete analysis
            output_file = f"detailed_pxrd_analysis_{processed_file.stem}.txt"
            with open(output_file, 'w') as f:
                f.write(f"DETAILED PXRD ANALYSIS FOR {file_name}\n")
                f.write("="*80 + "\n\n")
                f.write("EXTRACTED CONTENT:\n")
                f.write("-"*40 + "\n")
                f.write(full_analysis_text)
                f.write("\n\n" + "="*80 + "\n")
                f.write("CLAUDE ANALYSIS:\n")
                f.write("-"*40 + "\n")
                f.write(response_content)
                f.write("\n\n")
                f.write(f"Analysis Date: {asyncio.get_event_loop().time()}\n")
                f.write(f"Token Usage: {message.usage.input_tokens} in, {message.usage.output_tokens} out\n")
                f.write(f"Cost: ${(message.usage.input_tokens * 0.003 + message.usage.output_tokens * 0.015) / 1000:.4f}\n")
            
            print(f"💾 Complete analysis saved to: {output_file}")
            print(f"📁 File contains both extracted content and Claude's detailed analysis")
            
        except Exception as e:
            print(f"❌ Error analyzing {processed_file}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n🎉 Real PXRD analysis completed!")
    print("🔍 Check the generated .txt files for complete detailed analysis!")

def main():
    """Main function"""
    print("🔬 REAL PXRD ANALYSIS TOOL")
    print("Extracts and analyzes ALL PXRD technical content from your papers")
    print("=" * 70)
    
    # Change to script directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    # Check if processed files exist
    if not Path("data/processed").exists():
        print("❌ No processed data found.")
        print("💡 First run: python main.py --pdf-dir data/input")
        return
    
    # Run the analysis
    asyncio.run(analyze_pxrd_with_full_content())

if __name__ == "__main__":
    main()