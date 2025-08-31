#!/usr/bin/env python3
"""
Minimal test script to verify PXRD analysis functionality
"""

import sys
import os
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, os.getcwd())

def test_imports():
    """Test if we can import the core modules"""
    try:
        print("Testing imports...")
        
        # Test core Python packages
        import json
        print("✓ json")
        
        # Test essential external packages
        try:
            import PyPDF2
            print("✓ PyPDF2")
        except ImportError:
            print("✗ PyPDF2 missing - install with: pip install PyPDF2")
            
        try:
            import anthropic
            print("✓ anthropic")
        except ImportError:
            print("✗ anthropic missing - install with: pip install anthropic")
            
        try:
            import openai
            print("✓ openai")
        except ImportError:
            print("✗ openai missing - install with: pip install openai")
            
        # Test our modules
        try:
            from config.settings import settings
            print("✓ config.settings")
        except ImportError as e:
            print(f"✗ config.settings: {e}")
            
        try:
            from processors.pdf_processor import PDFProcessor
            print("✓ processors.pdf_processor")
        except ImportError as e:
            print(f"✗ processors.pdf_processor: {e}")
            
        return True
        
    except Exception as e:
        print(f"Import test failed: {e}")
        return False

def test_pdf_processing():
    """Test basic PDF processing"""
    try:
        print("\nTesting PDF processing...")
        
        from processors.pdf_processor import PDFProcessor
        
        pdf_path = Path("data/input/PXRD1.pdf")
        if not pdf_path.exists():
            print(f"✗ PDF file not found: {pdf_path}")
            return False
            
        processor = PDFProcessor()
        result = processor.process_pdf(pdf_path)
        
        print(f"✓ Processed PDF: {result.file_path}")
        print(f"✓ Extracted {len(result.extracted_texts)} text blocks")
        print(f"✓ Quality score: {result.quality_score:.2f}")
        print(f"✓ Processing time: {result.processing_time:.2f}s")
        
        # Check if we found PXRD content
        pxrd_keywords = ['diffraction', 'PXRD', 'Bruker', 'Cu K']
        found_keywords = []
        for text_block in result.extracted_texts:
            for keyword in pxrd_keywords:
                if keyword.lower() in text_block.content.lower():
                    found_keywords.append(keyword)
                    
        if found_keywords:
            print(f"✓ Found PXRD keywords: {list(set(found_keywords))}")
        else:
            print("⚠ No PXRD keywords found in extracted text")
            
        return True
        
    except Exception as e:
        print(f"PDF processing test failed: {e}")
        return False

def test_environment():
    """Test environment variables"""
    try:
        print("\nTesting environment...")
        
        from config.settings import load_env_file
        load_env_file()
        
        anthropic_key = os.environ.get('ANTHROPIC_API_KEY')
        openai_key = os.environ.get('OPENAI_API_KEY')
        
        if anthropic_key:
            print(f"✓ Anthropic API key loaded: {anthropic_key[:20]}...")
        else:
            print("✗ Anthropic API key not found")
            
        if openai_key:
            print(f"✓ OpenAI API key loaded: {openai_key[:20]}...")
        else:
            print("✗ OpenAI API key not found")
            
        return bool(anthropic_key and openai_key)
        
    except Exception as e:
        print(f"Environment test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=== PXRD Analysis System Test ===\n")
    
    success = True
    
    # Test imports
    if not test_imports():
        success = False
        
    # Test environment
    if not test_environment():
        success = False
        
    # Test PDF processing
    if not test_pdf_processing():
        success = False
        
    print(f"\n=== Test Results ===")
    if success:
        print("✅ All tests passed! System appears to be working.")
        print("\nNext steps:")
        print("1. Run: python main.py --pdf-file data/input/PXRD1.pdf --verbose")
        print("2. Check outputs/ directory for results")
    else:
        print("❌ Some tests failed. Please fix the issues above.")
        
if __name__ == "__main__":
    main()