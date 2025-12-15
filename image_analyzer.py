import os
import base64
import json
import traceback
import io
import re
from typing import Dict, Optional, List
from PIL import Image
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
import httpx

VL_API_KEY = "dummy"
VL_BASE_URL = "http://localhost:8000/v1"
# VL_MODEL = "/data/gsj/test/lora-merge"
VL_MODEL = "/data/gsj/test/quant/Qwen2.5-VL-32B-LoRA-w8a8"
# VL_MODEL = "/data/gsj/test/quant/Qwen2.5-VL-32B-LoRA-awq"


class ImageAnalyzer:
    """Image analysis utility class using local Qwen2.5-VL-72B-Instruct model"""
    
    def __init__(self):
        """Initialize image analyzer"""
        # Create HTTP/1.1 client
        http_client = httpx.Client(
            http2=False,  # Disable HTTP/2, use HTTP/1.1
            timeout=30.0
        )
        
        self.client = OpenAI(
            api_key=VL_API_KEY,
            base_url=VL_BASE_URL,
            http_client=http_client
        )
        self.model = VL_MODEL
        self.http_client = http_client
    
    def close(self):
        """Close HTTP client connection"""
        if hasattr(self, 'http_client') and self.http_client:
            self.http_client.close()
    
    def _validate_and_compress_image(self, image_path: str) -> Optional[bytes]:
        """
        Validate image dimensions and size, compress if necessary
        
        Args:
            image_path (str): Image file path
            
        Returns:
            bytes: Compressed image data, returns None if validation fails
        """
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                print(f"Image file does not exist: {image_path}")
                return None
            
            # Get file size (MB)
            file_size_mb = os.path.getsize(image_path) / (1024 * 1024)
            print(f"Original image size: {file_size_mb:.2f} MB")
            
            # Open image to get dimension information
            with Image.open(image_path) as img:
                width, height = img.size
                print(f"Image dimensions: {width} x {height}")
                
                # If file size exceeds 6MB, compress it
                if file_size_mb > 6:
                    print(f"Image size exceeds 6MB, starting compression...")
                    
                    # Force convert to RGB mode (maintain color)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    # Gradually compress until file size approaches 6MB
                    quality = 95
                    min_quality = 50
                    
                    while quality >= min_quality:
                        # Save image to memory
                        buffer = io.BytesIO()
                        img.save(buffer, format='JPEG', quality=quality, optimize=True)
                        compressed_size_mb = len(buffer.getvalue()) / (1024 * 1024)
                        
                        print(f"Compression quality {quality}%, size: {compressed_size_mb:.2f} MB")
                        
                        # Stop if compressed to around 6MB
                        if compressed_size_mb <= 6:
                            print(f"Compression successful, final size: {compressed_size_mb:.2f} MB")
                            return buffer.getvalue()
                        
                        quality -= 5
                    
                    print("Unable to compress below 6MB, returning None")
                    return None
                else:
                    # File size already meets requirements, read directly
                    print("Image size meets requirements, no compression needed")
                    with open(image_path, 'rb') as f:
                        return f.read()
                        
        except Exception as e:
            print(f"Error occurred during image validation and compression: {e}")
            traceback.print_exc()
            return None
    
    def analyze_image_to_json(self, image_path: str, prompt: str, validate_and_compress: bool = True) -> Dict:
        """
        Analyze image and return JSON format result
        
        Args:
            image_path (str): Image path
            prompt (str): Analysis prompt
            
        Returns:
            Dict: Dictionary containing analysis results
        """
        try:
            # Validate and compress image
            if validate_and_compress:
                image_data = self._validate_and_compress_image(image_path)
            else:
                image_data = open(image_path, 'rb').read()
            if image_data is None:
                return {
                    "success": False,
                    "error": "Image processing failed or file does not exist",
                    "data": None
                }
            
            # Encode image to base64
            image_base64 = base64.b64encode(image_data).decode('utf-8')
            
            # Build message content
            messages: List[ChatCompletionMessageParam] = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
            
            # Send request to model
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1000,
                temperature=0.1
            )
            
            # Get response content
            response_content = completion.choices[0].message.content
            
            # Try to parse JSON response
            try:
                # Clean response content, remove possible markdown code block markers
                # cleaned_response = response_content.strip() if response_content else ""
                # if cleaned_response.startswith('```json'):
                #     cleaned_response = cleaned_response[7:]
                # if cleaned_response.endswith('```'):
                #     cleaned_response = cleaned_response[:-3]
                # cleaned_response = cleaned_response.strip()

                json_content_pattern = re.compile(r'```json\s*(\{[\s\S]*?\})\s*', re.DOTALL)  # Match JSON content in code blocks
                json_str_match = json_content_pattern.search(response_content)
                cleaned_response = json_str_match.group(1).strip()
                
                # Parse JSON
                json_data = json.loads(cleaned_response)
                return {
                    "success": True,
                    "data": json_data,
                    "raw_response": response_content
                }
            except json.JSONDecodeError:
                # If not JSON format, return original text
                return {
                    "success": True,
                    "data": {"result": response_content},
                    "raw_response": response_content
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Analysis failed: {str(e)}",
                "data": None,
                "traceback": traceback.format_exc()
            }
    
    def analyze_image_data_to_json(self, image_data: bytes, prompt: str) -> Dict:
        """
        Analyze image data and return JSON format result
        
        Args:
            image_data (bytes): Image binary data
            prompt (str): Analysis prompt
            
        Returns:
            Dict: Dictionary containing analysis results
        """
        try:
            # Encode image to base64
            image_base64 = base64.b64encode(image_data).decode('utf-8')
            
            # Build message content
            messages: List[ChatCompletionMessageParam] = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
            
            # Send request to model
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1000,
                temperature=0.1
            )
            
            # Get response content
            response_content = completion.choices[0].message.content
            
            # Try to parse JSON response
            try:
                # Clean response content, remove possible markdown code block markers
                # cleaned_response = response_content.strip() if response_content else ""
                # if cleaned_response.startswith('```json'):
                #     cleaned_response = cleaned_response[7:]
                # if cleaned_response.endswith('```'):
                #     cleaned_response = cleaned_response[:-3]
                # cleaned_response = cleaned_response.strip()

                json_content_pattern = re.compile(r'```json\s*(\{[\s\S]*?\})\s*', re.DOTALL)  # Match JSON content in code blocks
                json_str_match = json_content_pattern.search(response_content)
                cleaned_response = json_str_match.group(1).strip()
                
                # Parse JSON
                json_data = json.loads(cleaned_response)
                return {
                    "success": True,
                    "data": json_data,
                    "raw_response": response_content
                }
            except json.JSONDecodeError:
                return {
                    "success": True,
                    "data": {"result": response_content},
                    "raw_response": response_content
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Analysis failed: {str(e)}",
                "data": None,
                "traceback": traceback.format_exc()
            }


if __name__ == "__main__":
    # Test example
    analyzer = ImageAnalyzer()
    
    # Test image path (please replace with actual image path)
    test_image_path = "/data/gsj/data/data_pain_all/Pain_mild/img_00004.jpg"
    test_prompt = """You are an expert in facial symptom recognition. 
Analyze the image and output a JSON object with the following keys:

- "pain_status": one of ["no_pain", "pain"]  
- "facial_asymmetry": one of ["facial_asymmetry", "none"]  (mouth crooked or eyes squinting)  
- "gender": one of ["man", "woman"]  

Use this format:
{
  "pain_status": "...",
  "facial_asymmetry": "...",
  "gender": "..."
}
"""
    
    if os.path.exists(test_image_path):
        result = analyzer.analyze_image_to_json(test_image_path, test_prompt)
        print("Analysis result:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Test image does not exist: {test_image_path}")
        print("Please place test image in current directory, or modify test_image_path variable")