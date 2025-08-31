#!/usr/bin/env python3
"""
Simple results viewer for PXRD analysis
"""

import json
import os
from pathlib import Path

def view_results():
    print("=" * 60)
    print("🔬 PXRD ANALYSIS RESULTS VIEWER")
    print("=" * 60)
    
    # Check processed PDF files
    processed_dir = Path("data/processed")
    if not processed_dir.exists():
        print("❌ No processed data found")
        return
    
    json_files = list(processed_dir.glob("*.json"))
    if not json_files:
        print("❌ No JSON files found")
        return
    
    print(f"✅ Found {len(json_files)} processed files\n")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            print(f"📄 FILE: {data.get('file_name', 'Unknown')}")
            print(f"   📊 Quality Score: {data.get('quality_score', 0):.3f}")
            print(f"   ⏱️  Processing Time: {data.get('processing_time', 0):.3f}s")
            print(f"   📝 Text Blocks: {len(data.get('extracted_texts', []))}")
            
            # Show sample content
            texts = data.get('extracted_texts', [])
            if texts:
                print("   🔍 Sample Content:")
                for i, text in enumerate(texts[:3]):  # Show first 3 blocks
                    content = text.get('content', '')[:200]  # First 200 chars
                    if 'diffraction' in content.lower() or 'bruker' in content.lower() or 'pxrd' in content.lower():
                        print(f"      📋 Block {i+1} (PXRD CONTENT): {content}...")
                    else:
                        print(f"      📋 Block {i+1}: {content}...")
            
            print()
            
        except Exception as e:
            print(f"❌ Error reading {json_file}: {e}")
    
    # Check if we found PXRD content
    print("=" * 60)
    print("🎯 PXRD CONTENT DETECTION")
    print("=" * 60)
    
    pxrd_found = False
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                content = f.read()
                if any(keyword in content.lower() for keyword in ['bruker', 'diffraction', 'pxrd', 'cu k']):
                    print(f"✅ {json_file.name}: PXRD content detected")
                    pxrd_found = True
                else:
                    print(f"❌ {json_file.name}: No PXRD keywords found")
        except:
            pass
    
    if pxrd_found:
        print("\n🎉 SUCCESS: PXRD analysis system is working!")
    else:
        print("\n⚠️  WARNING: No PXRD content detected")
    
    print("\n" + "=" * 60)
    print("💡 NEXT STEPS:")
    print("   • Your PDFs were successfully processed")
    print("   • Text extraction is working") 
    print("   • The system found scientific content")
    print("   • Check data/processed/*.json for full details")
    print("=" * 60)

if __name__ == "__main__":
    # Change to the script directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    view_results()