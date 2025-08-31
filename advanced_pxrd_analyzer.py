#!/usr/bin/env python3
"""
Advanced PXRD Pattern Analyzer - Detects multiple patterns and analyzes individual peaks
"""

import json
import os
import asyncio
from pathlib import Path
import anthropic
import openai
from config.settings import load_env_file
import re

class AdvancedPXRDAnalyzer:
    def __init__(self):
        load_env_file()
        self.anthropic_key = os.environ.get('ANTHROPIC_API_KEY')
        self.openai_key = os.environ.get('OPENAI_API_KEY')
        
        # Initialize clients with latest models
        if self.anthropic_key:
            self.claude_client = anthropic.Anthropic(api_key=self.anthropic_key)
            self.claude_model = "claude-3-5-sonnet-20241022"  # Latest available
            
        if self.openai_key:
            self.openai_client = openai.OpenAI(api_key=self.openai_key)
            self.gpt_model = "gpt-4o"  # Latest GPT-4 model
    
    async def detect_pxrd_patterns(self, content_blocks):
        """Use LLM to detect and extract individual PXRD patterns from content"""
        
        # Combine relevant content for pattern detection
        full_content = "\n\n".join([block for block in content_blocks[:10]])  # First 10 blocks
        
        detection_prompt = f"""You are an expert in PXRD analysis. Analyze this scientific content to identify DISTINCT PXRD patterns/measurements.

CONTENT TO ANALYZE:
{full_content}

TASK: Identify all separate PXRD patterns mentioned in this content. Look for:
1. Different compounds/materials measured (e.g., Y6HOTP2, Eu6HOTP2, compound 1, compound 2)
2. Different experimental conditions (e.g., as-made vs aged, different temperatures)
3. References to specific figures (e.g., Figure S4, Figure S8, Figure S9)
4. Calculated vs experimental patterns
5. Different sample treatments or preparations

For EACH pattern found, provide:
- Pattern ID (unique identifier)
- Material/compound name
- Experimental conditions
- Figure reference if mentioned
- Any specific peak information mentioned
- Sample description

Respond in JSON format:
{{
  "patterns_found": [
    {{
      "pattern_id": "pattern_1",
      "material": "compound name",
      "conditions": "experimental conditions",
      "figure_reference": "figure number if mentioned",
      "description": "detailed description",
      "peak_info": "any specific peak data mentioned"
    }}
  ]
}}"""

        print("🔍 Using LLM to detect individual PXRD patterns...")
        
        try:
            # Use Claude for pattern detection
            message = await asyncio.to_thread(
                self.claude_client.messages.create,
                model=self.claude_model,
                max_tokens=2000,
                temperature=0.1,
                messages=[{"role": "user", "content": detection_prompt}]
            )
            
            response = message.content[0].text
            print(f"📊 Pattern detection tokens: {message.usage.input_tokens} in, {message.usage.output_tokens} out")
            
            # Try to parse JSON response
            try:
                patterns_data = json.loads(response)
                return patterns_data.get("patterns_found", [])
            except json.JSONDecodeError:
                print("⚠️ Could not parse JSON, extracting patterns manually...")
                return self._extract_patterns_manually(response)
                
        except Exception as e:
            print(f"❌ Error in pattern detection: {e}")
            return []
    
    def _extract_patterns_manually(self, response_text):
        """Fallback manual pattern extraction"""
        patterns = []
        lines = response_text.split('\n')
        current_pattern = {}
        
        for line in lines:
            if 'pattern_id' in line.lower() or 'material' in line.lower():
                if current_pattern:
                    patterns.append(current_pattern)
                    current_pattern = {}
                current_pattern['pattern_id'] = f"pattern_{len(patterns) + 1}"
                current_pattern['description'] = line.strip()
        
        if current_pattern:
            patterns.append(current_pattern)
            
        return patterns[:5]  # Limit to 5 patterns max
    
    async def analyze_individual_pattern(self, pattern_info, relevant_content):
        """Analyze individual PXRD pattern with detailed peak analysis"""
        
        pattern_id = pattern_info.get('pattern_id', 'unknown')
        material = pattern_info.get('material', 'unknown material')
        
        analysis_prompt = f"""You are a world-class PXRD crystallographer. Analyze this specific PXRD pattern in detail.

PATTERN INFORMATION:
- Pattern ID: {pattern_id}
- Material: {material}
- Conditions: {pattern_info.get('conditions', 'Not specified')}
- Figure Reference: {pattern_info.get('figure_reference', 'Not specified')}

RELEVANT CONTENT:
{relevant_content}

REQUIRED DETAILED ANALYSIS:

1. **Pattern Identification & Experimental Details:**
   - Confirm the material/compound name
   - Extract experimental conditions (temperature, atmosphere, etc.)
   - Identify measurement parameters (2θ range, step size, time per step)
   - Note any special sample preparation

2. **Peak Position Analysis:**
   - Extract ALL specific 2θ values mentioned or calculable
   - Calculate corresponding d-spacings using Bragg's law (nλ = 2d sinθ, λ = 1.5406 Å for Cu Kα₁)
   - Assign Miller indices (hkl) to peaks if possible
   - Identify the strongest/most intense peaks
   - Note any peak shifts compared to reference patterns

3. **Peak Characteristics:**
   - Comment on peak sharpness/broadening (FWHM)
   - Assess peak symmetry and shape
   - Identify any peak splitting or shoulders
   - Calculate crystallite size if peak broadening data available
   - Note any preferred orientation effects

4. **Phase Analysis:**
   - Confirm phase identification and purity
   - Identify any impurity peaks or secondary phases
   - Compare with calculated/simulated patterns if mentioned
   - Assess pattern quality and indexing success

5. **Quantitative Crystallographic Analysis:**
   - Extract lattice parameters if provided
   - Calculate unit cell volume
   - Determine crystal system and space group
   - Note any systematic absences observed

6. **Pattern Quality & Technical Assessment:**
   - Assess signal-to-noise ratio
   - Comment on background characteristics
   - Note data collection quality
   - Identify any instrumental artifacts

7. **Structural and Scientific Insights:**
   - Relate pattern features to crystal structure
   - Comment on structural stability or changes
   - Note any environmental effects (air exposure, heating)
   - Connect findings to material properties

Be extremely specific with numerical values. For example:
- "Major peak at 2θ = 4.40° (d = 20.09 Å) corresponding to (111) reflection"
- "Peak broadening indicates crystallite size of ~50 nm using Scherrer equation"
- "Lattice parameter a = 34.785(3) Å refined from peak positions"

Focus on THIS SPECIFIC PATTERN only. Extract ALL quantitative PXRD data available."""

        print(f"🔬 Analyzing pattern: {pattern_id} - {material}")
        
        try:
            # Use GPT-4 for detailed pattern analysis
            response = await asyncio.to_thread(
                self.openai_client.chat.completions.create,
                model=self.gpt_model,
                messages=[{"role": "user", "content": analysis_prompt}],
                max_tokens=3000,
                temperature=0.1
            )
            
            analysis = response.choices[0].message.content
            tokens_used = response.usage.total_tokens
            cost = (response.usage.prompt_tokens * 0.005 + response.usage.completion_tokens * 0.015) / 1000
            
            print(f"✅ Analysis complete - Tokens: {tokens_used}, Cost: ${cost:.4f}")
            
            return {
                'pattern_info': pattern_info,
                'analysis': analysis,
                'tokens_used': tokens_used,
                'cost': cost
            }
            
        except Exception as e:
            print(f"❌ Error analyzing pattern {pattern_id}: {e}")
            return None
    
    async def analyze_pxrd_document(self, processed_file_path):
        """Main analysis function - detects patterns and analyzes each individually"""
        
        print("🔬 ADVANCED PXRD PATTERN ANALYZER")
        print("=" * 60)
        print("📄 Detecting individual PXRD patterns and analyzing each...")
        
        # Load processed data
        with open(processed_file_path, 'r') as f:
            data = json.load(f)
        
        file_name = data.get('file_name', 'Unknown')
        extracted_texts = data.get('extracted_texts', [])
        
        print(f"📝 Loaded {len(extracted_texts)} text blocks from {file_name}")
        
        # Filter PXRD-related content
        pxrd_blocks = []
        for text_block in extracted_texts:
            content = text_block.get('content', '')
            if any(keyword in content.lower() for keyword in 
                   ['pxrd', 'diffraction', 'pattern', 'peak', '2θ', 'theta', 'bragg', 
                    'crystal', 'lattice', 'reflection', 'figure s', 'table s']):
                pxrd_blocks.append(content)
        
        print(f"🔍 Found {len(pxrd_blocks)} PXRD-related content blocks")
        
        if not pxrd_blocks:
            print("❌ No PXRD content found")
            return
        
        # Step 1: Detect individual patterns
        patterns = await self.detect_pxrd_patterns(pxrd_blocks)
        print(f"📊 Detected {len(patterns)} individual PXRD patterns")
        
        if not patterns:
            print("❌ No patterns detected")
            return
        
        # Display detected patterns
        print("\n🎯 DETECTED PATTERNS:")
        for i, pattern in enumerate(patterns, 1):
            print(f"   {i}. {pattern.get('pattern_id', f'pattern_{i}')}: {pattern.get('material', 'Unknown')}")
            if pattern.get('conditions'):
                print(f"      Conditions: {pattern.get('conditions')}")
            if pattern.get('figure_reference'):
                print(f"      Figure: {pattern.get('figure_reference')}")
        
        # Step 2: Analyze each pattern individually
        all_analyses = []
        total_cost = 0
        
        for i, pattern in enumerate(patterns):
            print(f"\n{'='*80}")
            print(f"🔬 PATTERN {i+1} ANALYSIS")
            print(f"{'='*80}")
            
            # Get relevant content for this pattern
            pattern_material = pattern.get('material', '').lower()
            relevant_content = []
            
            for content in pxrd_blocks:
                # Include content that mentions this specific material or pattern
                if (pattern_material in content.lower() or 
                    pattern.get('figure_reference', '').lower() in content.lower() or
                    any(keyword in content.lower() for keyword in ['table', 'figure', 'pattern', 'peak'])):
                    relevant_content.append(content)
            
            combined_content = '\n\n'.join(relevant_content[:5])  # Top 5 most relevant
            
            # Analyze this specific pattern
            analysis_result = await self.analyze_individual_pattern(pattern, combined_content)
            
            if analysis_result:
                all_analyses.append(analysis_result)
                total_cost += analysis_result['cost']
                
                print("\n" + "="*60)
                print(f"📊 DETAILED ANALYSIS - {pattern.get('material', 'Unknown Material')}")
                print("="*60)
                print(analysis_result['analysis'])
                print("="*60)
        
        # Step 3: Save all results
        output_file = f"advanced_pxrd_analysis_{Path(processed_file_path).stem}.txt"
        
        with open(output_file, 'w') as f:
            f.write(f"ADVANCED PXRD PATTERN ANALYSIS\n")
            f.write(f"Source: {file_name}\n")
            f.write(f"Analysis Date: {asyncio.get_event_loop().time()}\n")
            f.write(f"Total Cost: ${total_cost:.4f}\n")
            f.write(f"Patterns Analyzed: {len(all_analyses)}\n")
            f.write("="*100 + "\n\n")
            
            for i, result in enumerate(all_analyses, 1):
                pattern_info = result['pattern_info']
                f.write(f"PATTERN {i}: {pattern_info.get('material', 'Unknown')}\n")
                f.write(f"ID: {pattern_info.get('pattern_id', 'unknown')}\n")
                f.write(f"Conditions: {pattern_info.get('conditions', 'Not specified')}\n")
                f.write(f"Figure: {pattern_info.get('figure_reference', 'Not specified')}\n")
                f.write("-"*80 + "\n")
                f.write(result['analysis'])
                f.write("\n" + "="*100 + "\n\n")
        
        print(f"\n💾 Complete analysis saved to: {output_file}")
        print(f"💰 Total analysis cost: ${total_cost:.4f}")
        print(f"🎯 {len(all_analyses)} patterns analyzed individually")

async def main():
    """Main function"""
    print("🔬 ADVANCED PXRD PATTERN ANALYZER")
    print("Detects multiple patterns and analyzes each individually")
    print("=" * 70)
    
    # Change to script directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    # Focus on PXRD1.pdf
    pxrd1_file = Path("data/processed/pdf_processing_597e7826.json")
    
    if not pxrd1_file.exists():
        print("❌ PXRD1.pdf processed file not found.")
        return
    
    analyzer = AdvancedPXRDAnalyzer()
    await analyzer.analyze_pxrd_document(pxrd1_file)

if __name__ == "__main__":
    asyncio.run(main())