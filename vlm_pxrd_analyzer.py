#!/usr/bin/env python3
"""
VLM PXRD Analyzer - Uses Vision Language Models to analyze actual PXRD pattern images
"""

import json
import os
import asyncio
from pathlib import Path
import anthropic
import openai
from config.settings import load_env_file
import base64
import fitz  # PyMuPDF for image extraction
from PIL import Image
import io

class VLMPXRDAnalyzer:
    def __init__(self, anthropic_api_key=None, openai_api_key=None):
        load_env_file()
        
        # Try to get API keys from multiple sources in order of preference:
        # 1. Direct parameter
        # 2. Environment variable
        # 3. Hardcoded fallback (you can add your keys here)
        self.anthropic_key = (
            anthropic_api_key or 
            os.environ.get('ANTHROPIC_API_KEY') or
            None  # Add your Anthropic API key here if needed: "sk-ant-..."
        )
        
        self.openai_key = (
            openai_api_key or 
            os.environ.get('OPENAI_API_KEY') or
            None  # Add your OpenAI API key here if needed: "sk-proj-..."
        )
        
        # Initialize clients with latest vision models
        self.claude_client = None
        self.openai_client = None
        
        if self.anthropic_key and self.anthropic_key != "your_anthropic_api_key_here":
            self.claude_client = anthropic.Anthropic(api_key=self.anthropic_key)
            self.claude_model = "claude-3-5-sonnet-20241022"
            print("✅ Anthropic/Claude client initialized")
            
        if self.openai_key and self.openai_key != "your_openai_api_key_here":
            self.openai_client = openai.OpenAI(api_key=self.openai_key)
            self.gpt_vision_model = "gpt-4o"  # Latest GPT-4 with vision
            print("✅ OpenAI client initialized")
            
        # Show status
        if not self.claude_client and not self.openai_client:
            print("\n❌ No API keys configured!")
            print("To use this analyzer, you need to add your API keys:")
            print("1. Edit the .env file and add your keys")
            print("2. Or pass keys directly: VLMPXRDAnalyzer(anthropic_api_key='sk-ant-...', openai_api_key='sk-proj-...')")
            print("3. Or edit this file and add keys in the __init__ method\n")
    
    def extract_images_from_pdf(self, pdf_path):
        """Extract all images from PDF, especially PXRD pattern figures"""
        
        print(f"🖼️ Extracting images from {pdf_path}")
        
        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            image_list = page.get_images()
            
            print(f"📄 Page {page_num + 1}: Found {len(image_list)} images")
            
            for img_index, img in enumerate(image_list):
                try:
                    # Extract image
                    xref = img[0]
                    pix = fitz.Pixmap(doc, xref)
                    
                    # Skip small images (likely logos/decorations)
                    if pix.width < 200 or pix.height < 200:
                        pix = None
                        continue
                    
                    # Convert to PIL Image
                    img_data = pix.tobytes("png")
                    pil_image = Image.open(io.BytesIO(img_data))
                    
                    # Save image temporarily
                    image_filename = f"page_{page_num + 1}_img_{img_index}_{xref}.png"
                    image_path = Path("temp_images") / image_filename
                    image_path.parent.mkdir(exist_ok=True)
                    pil_image.save(image_path)
                    
                    # Convert to base64 for API
                    img_base64 = base64.b64encode(img_data).decode('utf-8')
                    
                    images.append({
                        'page': page_num + 1,
                        'index': img_index,
                        'xref': xref,
                        'width': pix.width,
                        'height': pix.height,
                        'filename': image_filename,
                        'path': str(image_path),
                        'base64': img_base64,
                        'size_mb': len(img_data) / (1024 * 1024)
                    })
                    
                    print(f"  ✅ Extracted: {image_filename} ({pix.width}x{pix.height}, {len(img_data)/1024:.1f} KB)")
                    
                    pix = None  # Clean up
                    
                except Exception as e:
                    print(f"  ❌ Error extracting image {img_index}: {e}")
                    continue
        
        doc.close()
        print(f"📊 Total images extracted: {len(images)}")
        return images
    
    async def classify_images(self, images):
        """Use VLM to classify which images are PXRD patterns"""
        
        pxrd_images = []
        
        for img in images:
            print(f"🔍 Classifying {img['filename']}...")
            
            classification_prompt = """You are an expert in X-ray diffraction analysis. Look at this image and determine:

1. Is this a PXRD (Powder X-Ray Diffraction) pattern?
2. If yes, describe what you see:
   - Number of diffraction peaks visible
   - Approximate 2θ range shown
   - Peak characteristics (sharp, broad, intense)
   - Any labels or annotations visible
   - Figure quality and readability

3. If not PXRD, what type of image is it?

Respond in JSON format:
{
  "is_pxrd_pattern": true/false,
  "confidence": 0.0-1.0,
  "description": "detailed description",
  "peak_count": "estimated number if PXRD",
  "theta_range": "approximate 2θ range if visible",
  "image_type": "PXRD pattern/structure diagram/photo/other"
}"""

            try:
                classification = None
                
                # Try OpenAI first, fallback to Claude
                if self.openai_client:
                    # Use GPT-4 Vision for classification
                    response = await asyncio.to_thread(
                        self.openai_client.chat.completions.create,
                        model=self.gpt_vision_model,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": classification_prompt},
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:image/png;base64,{img['base64']}"}
                                    }
                                ]
                            }
                        ],
                        max_tokens=500,
                        temperature=0.1
                    )
                    classification = response.choices[0].message.content
                    
                elif self.claude_client:
                    # Fallback to Claude for classification
                    print(f"  🔄 Using Claude for classification (OpenAI not available)")
                    message = await asyncio.to_thread(
                        self.claude_client.messages.create,
                        model=self.claude_model,
                        max_tokens=500,
                        temperature=0.1,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": classification_prompt},
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": img['base64']
                                        }
                                    }
                                ]
                            }
                        ]
                    )
                    classification = message.content[0].text
                    
                else:
                    print(f"  ⚠️ No API keys available, skipping classification")
                    continue
                
                try:
                    class_data = json.loads(classification)
                    if class_data.get('is_pxrd_pattern', False):
                        img['classification'] = class_data
                        pxrd_images.append(img)
                        print(f"  ✅ PXRD pattern detected! Confidence: {class_data.get('confidence', 0):.2f}")
                        print(f"     Description: {class_data.get('description', 'No description')[:100]}...")
                    else:
                        print(f"  ❌ Not PXRD pattern: {class_data.get('image_type', 'unknown')}")
                
                except json.JSONDecodeError:
                    print(f"  ⚠️ Could not parse classification response")
                    if 'pxrd' in classification.lower() or 'diffraction' in classification.lower():
                        img['classification'] = {'is_pxrd_pattern': True, 'confidence': 0.7, 'description': classification}
                        pxrd_images.append(img)
                        print(f"  ✅ PXRD pattern detected (manual parsing)")
                
            except Exception as e:
                print(f"  ❌ Classification error: {e}")
                continue
        
        print(f"🎯 Found {len(pxrd_images)} PXRD pattern images")
        return pxrd_images
    
    async def analyze_pxrd_image(self, img_data):
        """Detailed analysis of individual PXRD pattern image"""
        
        filename = img_data['filename']
        print(f"🔬 Analyzing PXRD pattern: {filename}")
        
        analysis_prompt = """You are a world-class PXRD crystallographer. Analyze this powder X-ray diffraction pattern in extreme detail.

REQUIRED COMPREHENSIVE ANALYSIS:

1. **Pattern Overview:**
   - Identify the 2θ range displayed (x-axis)
   - Estimate intensity scale (y-axis) 
   - Count total number of visible peaks
   - Assess overall pattern quality and noise level

2. **Detailed Peak Analysis:**
   - List ALL visible peaks with approximate 2θ positions
   - Estimate relative intensities (strongest = 100%)
   - Describe peak shapes (sharp, broad, asymmetric)
   - Note any peak shoulders or splitting
   - Calculate d-spacings for major peaks (d = λ/(2sinθ), λ = 1.5406 Å for Cu Kα)

3. **Pattern Characteristics:**
   - Identify the strongest (most intense) peak
   - Note characteristic low-angle reflections (if any)
   - Assess peak broadening and crystallinity
   - Comment on background level and baseline
   - Identify any systematic peak patterns

4. **Sample Identification:**
   - Read any sample labels or legends visible
   - Note experimental conditions shown
   - Identify if multiple patterns are overlaid
   - Extract any figure captions or annotations

5. **Crystallographic Interpretation:**
   - Estimate crystal system from peak pattern
   - Comment on unit cell size from low-angle peaks
   - Assess phase purity (single vs multiple phases)
   - Note any impurity peaks or artifacts

6. **Technical Assessment:**
   - Comment on data quality and resolution
   - Note any instrumental artifacts
   - Assess statistical significance of peaks
   - Comment on measurement conditions visible

Be extremely quantitative. For example:
- "Major peak at 2θ ≈ 4.4° with d-spacing = 20.1 Å"
- "Strongest reflection at 2θ ≈ 8.7° (intensity = 100%)"
- "Peak FWHM ≈ 0.2° indicating crystallite size ~40 nm"
- "2θ range: 3° to 50° with step size ~0.02°"

Extract ALL numerical data visible in the image."""

        try:
            # Check if Claude client is available
            if not self.claude_client:
                print(f"  ❌ Claude API key not available, cannot analyze PXRD pattern")
                return None
                
            # Use Claude Vision for detailed analysis
            message = await asyncio.to_thread(
                self.claude_client.messages.create,
                model=self.claude_model,
                max_tokens=4000,
                temperature=0.1,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": analysis_prompt},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": img_data['base64']
                                }
                            }
                        ]
                    }
                ]
            )
            
            analysis = message.content[0].text
            tokens_used = message.usage.input_tokens + message.usage.output_tokens
            cost = (message.usage.input_tokens * 0.003 + message.usage.output_tokens * 0.015) / 1000
            
            print(f"  ✅ Analysis complete - Tokens: {tokens_used}, Cost: ${cost:.4f}")
            
            return {
                'image_info': img_data,
                'analysis': analysis,
                'tokens_used': tokens_used,
                'cost': cost
            }
            
        except Exception as e:
            print(f"  ❌ Analysis error: {e}")
            return None
    
    async def analyze_pdf_pxrd_images(self, pdf_path):
        """Main function - extract images and analyze PXRD patterns"""
        
        print("🔬 VLM PXRD PATTERN ANALYZER")
        print("=" * 60)
        print("📄 Extracting and analyzing actual PXRD pattern images")
        
        # Step 1: Extract all images from PDF
        all_images = self.extract_images_from_pdf(pdf_path)
        
        if not all_images:
            print("❌ No images found in PDF")
            return
        
        # Step 2: Classify which images are PXRD patterns
        pxrd_images = await self.classify_images(all_images)
        
        if not pxrd_images:
            print("❌ No PXRD pattern images detected")
            return
        
        # Step 3: Analyze each PXRD pattern in detail
        analyses = []
        total_cost = 0
        
        for i, pxrd_img in enumerate(pxrd_images):
            print(f"\n{'='*80}")
            print(f"🔬 ANALYZING PXRD PATTERN {i+1}/{len(pxrd_images)}")
            print(f"Image: {pxrd_img['filename']}")
            print(f"Classification: {pxrd_img['classification'].get('description', 'No description')[:100]}...")
            print(f"{'='*80}")
            
            analysis_result = await self.analyze_pxrd_image(pxrd_img)
            
            if analysis_result:
                analyses.append(analysis_result)
                total_cost += analysis_result['cost']
                
                print("\n" + "="*60)
                print(f"📊 DETAILED PATTERN ANALYSIS")
                print("="*60)
                print(analysis_result['analysis'])
                print("="*60)
        
        # Step 4: Save all results
        output_file = f"vlm_pxrd_analysis_{Path(pdf_path).stem}.txt"
        
        with open(output_file, 'w') as f:
            f.write(f"VLM PXRD PATTERN ANALYSIS\n")
            f.write(f"Source PDF: {pdf_path}\n")
            f.write(f"Images Analyzed: {len(analyses)}\n")
            f.write(f"Total Cost: ${total_cost:.4f}\n")
            f.write("="*100 + "\n\n")
            
            for i, result in enumerate(analyses, 1):
                img_info = result['image_info']
                f.write(f"PATTERN {i}: {img_info['filename']}\n")
                f.write(f"Page: {img_info['page']}\n")
                f.write(f"Size: {img_info['width']}x{img_info['height']}\n")
                f.write(f"Classification: {img_info['classification'].get('description', 'No description')}\n")
                f.write("-"*80 + "\n")
                f.write(result['analysis'])
                f.write("\n" + "="*100 + "\n\n")
        
        print(f"\n💾 Complete VLM analysis saved to: {output_file}")
        print(f"💰 Total analysis cost: ${total_cost:.4f}")
        print(f"🎯 {len(analyses)} PXRD patterns analyzed from images")
        print(f"🖼️ Image files saved in: temp_images/")

def main():
    """Main function"""
    import sys
    
    print("🔬 VLM PXRD PATTERN ANALYZER")
    print("Extracts and analyzes actual PXRD pattern images using Vision AI")
    print("=" * 70)
    
    # Change to script directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    # Check for API keys as command line arguments
    anthropic_key = None
    openai_key = None
    
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            if arg.startswith('--anthropic='):
                anthropic_key = arg.split('=', 1)[1]
            elif arg.startswith('--openai='):
                openai_key = arg.split('=', 1)[1]
            elif arg in ['--help', '-h']:
                print("\nUsage:")
                print("python vlm_pxrd_analyzer.py [--anthropic=sk-ant-...] [--openai=sk-proj-...]")
                print("\nOr edit the .env file with your API keys")
                print("Or add keys directly in the VLMPXRDAnalyzer.__init__ method")
                return
    
    # Analyze PXRD1.pdf
    pdf_path = Path("data/input/PXRD1.pdf")
    
    if not pdf_path.exists():
        print(f"❌ PDF not found: {pdf_path}")
        return
    
    analyzer = VLMPXRDAnalyzer(anthropic_api_key=anthropic_key, openai_api_key=openai_key)
    asyncio.run(analyzer.analyze_pdf_pxrd_images(pdf_path))

if __name__ == "__main__":
    main()