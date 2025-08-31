"""
PDF Processing Module for PXRD Analysis Workflow
Handles PDF text extraction, image extraction, and quality validation
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import hashlib
import json

# Note: These imports would be installed via pip
# import PyPDF2
# import pdfplumber
# import fitz  # PyMuPDF
# from PIL import Image
# import pytesseract

from config import settings


@dataclass
class ExtractedText:
    """Container for extracted text data"""
    content: str
    page_number: int
    confidence: float
    metadata: Dict[str, Any]
    bounding_boxes: Optional[List] = None


@dataclass
class ExtractedImage:
    """Container for extracted image data"""
    image_data: bytes
    page_number: int
    image_index: int
    format: str
    dimensions: Tuple[int, int]
    dpi: Optional[int] = None
    metadata: Dict[str, Any] = None


@dataclass
class PDFProcessingResult:
    """Complete result of PDF processing"""
    file_path: str
    file_hash: str
    total_pages: int
    extracted_texts: List[ExtractedText]
    extracted_images: List[ExtractedImage]
    processing_metadata: Dict[str, Any]
    quality_score: float
    issues: List[str]
    processing_time: float


class PDFProcessor:
    """
    Advanced PDF processor with multiple extraction methods and quality control
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.supported_formats = ['.pdf']
        
    def process_pdf(self, file_path: Path) -> PDFProcessingResult:
        """
        Main entry point for PDF processing
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            PDFProcessingResult with all extracted data
        """
        import time
        start_time = time.time()
        
        self.logger.info(f"Starting PDF processing for {file_path}")
        
        # Validate input
        if not self._validate_pdf_file(file_path):
            raise ValueError(f"Invalid PDF file: {file_path}")
        
        # Calculate file hash for deduplication
        file_hash = self._calculate_file_hash(file_path)
        
        try:
            # Extract text using multiple methods
            extracted_texts = self._extract_text_multi_method(file_path)
            
            # Extract images if enabled
            extracted_images = []
            if settings.processing.extract_images_from_pdf:
                extracted_images = self._extract_images(file_path)
            
            # Calculate quality score
            quality_score, issues = self._assess_quality(extracted_texts, extracted_images)
            
            processing_time = time.time() - start_time
            
            # Get PDF metadata
            pdf_metadata = self._get_pdf_metadata(file_path)
            
            result = PDFProcessingResult(
                file_path=str(file_path),
                file_hash=file_hash,
                total_pages=pdf_metadata.get('page_count', 0),
                extracted_texts=extracted_texts,
                extracted_images=extracted_images,
                processing_metadata=pdf_metadata,
                quality_score=quality_score,
                issues=issues,
                processing_time=processing_time
            )
            
            self.logger.info(f"PDF processing completed in {processing_time:.2f}s with quality score {quality_score:.2f}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing PDF {file_path}: {str(e)}")
            raise
    
    def _validate_pdf_file(self, file_path: Path) -> bool:
        """
        Validate PDF file before processing
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            bool: True if valid
        """
        if not file_path.exists():
            self.logger.error(f"File not found: {file_path}")
            return False
            
        if file_path.suffix.lower() != '.pdf':
            self.logger.error(f"Not a PDF file: {file_path}")
            return False
            
        # Check file size
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        if file_size_mb > 500:  # 500MB limit
            self.logger.warning(f"Large PDF file: {file_size_mb:.1f}MB")
            
        # Try to open with PyPDF2 for basic validation
        try:
            # with open(file_path, 'rb') as file:
            #     reader = PyPDF2.PdfReader(file)
            #     if len(reader.pages) == 0:
            #         return False
            pass  # Placeholder for actual validation
        except Exception as e:
            self.logger.error(f"PDF validation failed: {e}")
            return False
            
        return True
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA-256 hash of file for deduplication"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def _extract_text_multi_method(self, file_path: Path) -> List[ExtractedText]:
        """
        Extract text using multiple methods for best results
        
        Methods used:
        1. pdfplumber (best for tables and layout)
        2. PyMuPDF (good for general text)
        3. OCR fallback for scanned documents
        """
        extracted_texts = []
        
        try:
            # Method 1: pdfplumber
            pdfplumber_texts = self._extract_with_pdfplumber(file_path)
            extracted_texts.extend(pdfplumber_texts)
            
            # Method 2: PyMuPDF for pages with low confidence
            low_confidence_pages = [
                text.page_number for text in pdfplumber_texts 
                if text.confidence < settings.processing.ocr_confidence_threshold
            ]
            
            if low_confidence_pages:
                pymupdf_texts = self._extract_with_pymupdf(file_path, low_confidence_pages)
                # Replace low confidence extractions
                for new_text in pymupdf_texts:
                    # Remove old extraction for this page
                    extracted_texts = [
                        t for t in extracted_texts 
                        if t.page_number != new_text.page_number
                    ]
                    extracted_texts.append(new_text)
            
            # Method 3: OCR fallback for still problematic pages
            still_low_confidence = [
                text.page_number for text in extracted_texts 
                if text.confidence < settings.processing.ocr_confidence_threshold
            ]
            
            if still_low_confidence:
                ocr_texts = self._extract_with_ocr(file_path, still_low_confidence)
                for new_text in ocr_texts:
                    extracted_texts = [
                        t for t in extracted_texts 
                        if t.page_number != new_text.page_number
                    ]
                    extracted_texts.append(new_text)
            
        except Exception as e:
            self.logger.error(f"Text extraction failed: {e}")
            raise
        
        # Sort by page number
        extracted_texts.sort(key=lambda x: x.page_number)
        return extracted_texts
    
    def _extract_with_pdfplumber(self, file_path: Path) -> List[ExtractedText]:
        """Extract text using simple PDF reading approach"""
        texts = []
        
        try:
            # Try using PyPDF2 for basic text extraction
            import PyPDF2
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    if page_num > settings.processing.max_pdf_pages:
                        break
                        
                    try:
                        text = page.extract_text()
                        if text and text.strip():
                            confidence = self._estimate_text_confidence(text)
                            texts.append(ExtractedText(
                                content=text.strip(),
                                page_number=page_num,
                                confidence=confidence,
                                metadata={'method': 'PyPDF2'}
                            ))
                        else:
                            # Empty or whitespace-only text
                            texts.append(ExtractedText(
                                content="[No readable text found on this page]",
                                page_number=page_num,
                                confidence=0.1,
                                metadata={'method': 'PyPDF2', 'issue': 'empty_text'}
                            ))
                    except Exception as e:
                        # Page extraction failed
                        texts.append(ExtractedText(
                            content=f"[Text extraction failed: {str(e)}]",
                            page_number=page_num,
                            confidence=0.0,
                            metadata={'method': 'PyPDF2', 'error': str(e)}
                        ))
                        
        except ImportError:
            # Fall back to a basic approach if PyPDF2 not available
            self.logger.warning("PyPDF2 not available, using basic text extraction")
            try:
                # Very basic PDF text extraction using pdftotext command if available
                import subprocess
                result = subprocess.run(['pdftotext', str(file_path), '-'], 
                                      capture_output=True, text=True, timeout=30)
                if result.returncode == 0 and result.stdout.strip():
                    text = result.stdout.strip()
                    confidence = self._estimate_text_confidence(text)
                    texts.append(ExtractedText(
                        content=text,
                        page_number=1,
                        confidence=confidence,
                        metadata={'method': 'pdftotext_command'}
                    ))
                else:
                    raise Exception("pdftotext command failed")
            except:
                # Final fallback - return placeholder but indicate it's a limitation
                texts.append(ExtractedText(
                    content=f"[PDF text extraction not available - install PyPDF2 or pdftotext. File: {file_path.name}]",
                    page_number=1,
                    confidence=0.0,
                    metadata={'method': 'none', 'limitation': 'no_extraction_tools'}
                ))
        
        return texts
    
    def _extract_with_pymupdf(self, file_path: Path, page_numbers: List[int]) -> List[ExtractedText]:
        """Extract text using PyMuPDF for specific pages"""
        texts = []
        
        # Placeholder implementation
        # doc = fitz.open(file_path)
        # for page_num in page_numbers:
        #     if page_num <= len(doc):
        #         page = doc[page_num - 1]  # 0-indexed
        #         text = page.get_text()
        #         if text:
        #             confidence = self._estimate_text_confidence(text)
        #             texts.append(ExtractedText(
        #                 content=text,
        #                 page_number=page_num,
        #                 confidence=confidence,
        #                 metadata={'method': 'pymupdf'}
        #             ))
        
        return texts
    
    def _extract_with_ocr(self, file_path: Path, page_numbers: List[int]) -> List[ExtractedText]:
        """Extract text using OCR for specific pages"""
        texts = []
        
        # Placeholder implementation
        # This would convert PDF pages to images and run OCR
        # doc = fitz.open(file_path)
        # for page_num in page_numbers:
        #     if page_num <= len(doc):
        #         page = doc[page_num - 1]
        #         pix = page.get_pixmap()
        #         img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        #         
        #         # Run OCR
        #         ocr_data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        #         text = pytesseract.image_to_string(img)
        #         
        #         # Calculate confidence from OCR data
        #         confidences = [int(conf) for conf in ocr_data['conf'] if int(conf) > 0]
        #         avg_confidence = sum(confidences) / len(confidences) / 100 if confidences else 0
        #         
        #         texts.append(ExtractedText(
        #             content=text,
        #             page_number=page_num,
        #             confidence=avg_confidence,
        #             metadata={'method': 'ocr', 'ocr_confidences': confidences}
        #         ))
        
        return texts
    
    def _extract_images(self, file_path: Path) -> List[ExtractedImage]:
        """Extract images from PDF"""
        images = []
        
        # Placeholder implementation
        # doc = fitz.open(file_path)
        # for page_num, page in enumerate(doc, 1):
        #     if page_num > settings.processing.max_pdf_pages:
        #         break
        #         
        #     image_list = page.get_images()
        #     for img_index, img in enumerate(image_list):
        #         xref = img[0]
        #         pix = fitz.Pixmap(doc, xref)
        #         
        #         if pix.n < 5:  # GRAY or RGB
        #             img_data = pix.tobytes("png")
        #             images.append(ExtractedImage(
        #                 image_data=img_data,
        #                 page_number=page_num,
        #                 image_index=img_index,
        #                 format="png",
        #                 dimensions=(pix.width, pix.height),
        #                 metadata={'xref': xref}
        #             ))
        #         pix = None
        
        return images
    
    def _get_pdf_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract PDF metadata"""
        metadata = {
            'file_size': file_path.stat().st_size,
            'file_name': file_path.name
        }
        
        # Placeholder for actual metadata extraction
        # with open(file_path, 'rb') as file:
        #     reader = PyPDF2.PdfReader(file)
        #     metadata.update({
        #         'page_count': len(reader.pages),
        #         'title': reader.metadata.get('/Title', ''),
        #         'author': reader.metadata.get('/Author', ''),
        #         'creator': reader.metadata.get('/Creator', ''),
        #         'creation_date': reader.metadata.get('/CreationDate', ''),
        #     })
        
        metadata['page_count'] = 1  # Mock
        return metadata
    
    def _estimate_text_confidence(self, text: str) -> float:
        """
        Estimate confidence of extracted text based on various factors
        """
        if not text or not text.strip():
            return 0.0
        
        # Basic heuristics
        score = 0.5  # Base score
        
        # Check for reasonable character distribution
        alpha_ratio = sum(c.isalpha() for c in text) / len(text)
        if alpha_ratio > 0.6:
            score += 0.2
        elif alpha_ratio < 0.3:
            score -= 0.2
        
        # Check for scientific/technical content indicators
        scientific_terms = ['diffraction', 'crystal', 'peak', 'intensity', '2θ', 'theta', 'Å', 'angstrom']
        if any(term.lower() in text.lower() for term in scientific_terms):
            score += 0.2
        
        # Check for excessive special characters (corruption indicator)
        special_char_ratio = sum(not c.isalnum() and not c.isspace() for c in text) / len(text)
        if special_char_ratio > 0.3:
            score -= 0.3
        
        # Check for repeated characters (another corruption indicator)
        max_repeat = max(len(list(g)) for k, g in __import__('itertools').groupby(text)) if text else 0
        if max_repeat > 10:
            score -= 0.2
        
        return max(0.0, min(1.0, score))
    
    def _assess_quality(self, texts: List[ExtractedText], images: List[ExtractedImage]) -> Tuple[float, List[str]]:
        """
        Assess overall quality of PDF processing results
        
        Returns:
            Tuple of (quality_score, list_of_issues)
        """
        issues = []
        quality_factors = []
        
        # Text quality assessment
        if texts:
            avg_text_confidence = sum(t.confidence for t in texts) / len(texts)
            quality_factors.append(avg_text_confidence)
            
            if avg_text_confidence < 0.7:
                issues.append("Low average text extraction confidence")
            
            # Check for scientific content
            all_text = ' '.join(t.content for t in texts)
            scientific_keywords = ['diffraction', 'xrd', 'crystal', 'peak', 'pattern', '2theta']
            found_keywords = sum(1 for kw in scientific_keywords if kw.lower() in all_text.lower())
            
            if found_keywords == 0:
                issues.append("No PXRD-related keywords found in text")
                quality_factors.append(0.3)
            else:
                quality_factors.append(min(1.0, found_keywords / len(scientific_keywords) + 0.5))
        else:
            issues.append("No text extracted from PDF")
            quality_factors.append(0.0)
        
        # Image quality assessment
        if settings.processing.extract_images_from_pdf:
            if images:
                # Check image dimensions
                good_size_images = [
                    img for img in images 
                    if (img.dimensions[0] >= settings.processing.min_image_resolution[0] and 
                        img.dimensions[1] >= settings.processing.min_image_resolution[1])
                ]
                
                if good_size_images:
                    quality_factors.append(0.8)
                else:
                    issues.append("No images meet minimum resolution requirements")
                    quality_factors.append(0.3)
            else:
                issues.append("No images extracted from PDF")
                quality_factors.append(0.4)  # Not necessarily bad for text-only papers
        
        # Calculate overall quality score
        if quality_factors:
            quality_score = sum(quality_factors) / len(quality_factors)
        else:
            quality_score = 0.0
        
        return quality_score, issues
    
    def save_processing_result(self, result: PDFProcessingResult, output_dir: Path) -> Path:
        """
        Save processing results to structured format
        
        Args:
            result: Processing result to save
            output_dir: Directory to save results
            
        Returns:
            Path to saved result file
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename based on hash
        filename = f"pdf_processing_{result.file_hash[:8]}.json"
        output_path = output_dir / filename
        
        # Convert to serializable format
        result_dict = {
            'file_path': result.file_path,
            'file_hash': result.file_hash,
            'total_pages': result.total_pages,
            'extracted_texts': [
                {
                    'content': text.content,
                    'page_number': text.page_number,
                    'confidence': text.confidence,
                    'metadata': text.metadata
                }
                for text in result.extracted_texts
            ],
            'extracted_images': [
                {
                    'page_number': img.page_number,
                    'image_index': img.image_index,
                    'format': img.format,
                    'dimensions': img.dimensions,
                    'dpi': img.dpi,
                    'metadata': img.metadata,
                    # Note: image_data is not serialized to JSON
                    'has_image_data': bool(img.image_data)
                }
                for img in result.extracted_images
            ],
            'processing_metadata': result.processing_metadata,
            'quality_score': result.quality_score,
            'issues': result.issues,
            'processing_time': result.processing_time
        }
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(result_dict, f, indent=2)
        
        # Save images separately
        if result.extracted_images:
            image_dir = output_dir / f"images_{result.file_hash[:8]}"
            image_dir.mkdir(exist_ok=True)
            
            for img in result.extracted_images:
                img_filename = f"page_{img.page_number}_img_{img.image_index}.{img.format}"
                img_path = image_dir / img_filename
                with open(img_path, 'wb') as f:
                    f.write(img.image_data)
        
        self.logger.info(f"Processing results saved to {output_path}")
        return output_path