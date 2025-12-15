import json
import re
import time
import concurrent.futures
from typing import List, Dict

from image_analyzer import ImageAnalyzer


PROMPT = """You are an expert in facial symptom recognition. 
Analyze the image and output a JSON object with the following keys:

- "pain_status": one of ["no_pain", "pain"]  
- "facial_asymmetry": one of ["facial_asymmetry", "none"]  (mouth crooked or eyes squinting)  
- "gender": one of ["man", "woman"]  

No Explanation

Use this format:
{
  "pain_status": "...",
  "facial_asymmetry": "...",
  "gender": "..."
}
"""


class BatchImageAnalyzer:
    """Batch image analyzer"""
    
    def __init__(self, enable_compression: bool = False):
        """
        Initialize batch analyzer
        
        Args:
            enable_compression (bool): Whether to enable image compression, default False
        """
        self.analyzer = ImageAnalyzer()
        self.enable_compression = enable_compression
    
    def analyze_single_image(self, image_path: str, expected_label: Dict) -> Dict:
        """
        Analyze a single image
        
        Args:
            image_path (str): Image path
            expected_label (str): Expected label
            
        Returns:
            Dict: Analysis result
        """
        try:
            # Analyze image, call corresponding method based on whether compression is enabled
            if self.enable_compression:
                result = self.analyzer.analyze_image_to_json(image_path, PROMPT, validate_and_compress=True)
            else:
                result = self.analyzer.analyze_image_to_json(image_path, PROMPT, validate_and_compress=False)
            
            # Add additional information
            result.update({
                "image_path": image_path,
                "expected_label": expected_label,
                "timestamp": time.time()
            })
            
            return result
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Analysis failed: {str(e)}",
                "image_path": image_path,
                "expected_label": expected_label,
                "timestamp": time.time()
            }
    
    def batch_analyze(self, val_data: List, max_workers: int = 4) -> Dict:
        """
        Batch analyze images
        
        Args:
            val_data (List): Test dataset, format: [(img_path, result_json), ...]
            max_workers (int): Maximum number of parallel workers
            
        Returns:
            Dict: Batch analysis results
        """
        print(f"Starting batch analysis, compression enabled: {self.enable_compression}")
        print(f"Number of parallel workers: {max_workers}")
        print(f"Got {len(val_data)} test images")
        
        # Record start time
        start_time = time.time()
        
        # Execute analysis in parallel
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(self.analyze_single_image, img_path, label): (img_path, label)
                for img_path, label in val_data
            }
            
            # Collect results
            completed = 0
            total = len(val_data)
            
            for future in concurrent.futures.as_completed(future_to_task):
                result = future.result()
                results.append(result)
                completed += 1
                
                # Print progress
                if completed % 10 == 0:
                    print(f"Progress: {completed}/{total} ({completed/total*100:.1f}%)")
        
        # Record end time
        end_time = time.time()
        total_time = end_time - start_time
        
        # Statistics
        successful = sum(1 for r in results if r.get("success", False))
        failed = len(results) - successful
        
        # Analyze accuracy
        exact_match = 0
        pain_status_correct = 0
        facial_asymmetry_correct = 0
        gender_correct = 0
        
        for result in results:
            if result.get("success", False):
                expected = result.get("expected_label", {})
                data = result.get("data", {})

                flag1 = False
                flag2 = False
                flag3 = False

                if expected['pain_status'] == data['pain_status']:
                    pain_status_correct += 1
                    flag1 = True
                if expected['facial_asymmetry'] == data['facial_asymmetry']:
                    facial_asymmetry_correct += 1
                    flag2 = True
                if expected['gender'] == data['gender']:
                    gender_correct += 1
                    flag3 = True
                
                if flag1 and flag2 and flag3:
                    exact_match += 1
        
        # Generate report
        report = {
            "summary": {
                "total_images": len(results),
                "successful_analyses": successful,
                "failed_analyses": failed,
                "total_time_seconds": total_time,
                "average_time_per_image": total_time / len(results) if results else 0,
                "images_per_second": len(results) / total_time if total_time > 0 else 0
            },
            "accuracy": {
                "exact_match": exact_match / len(results) if results else 0,
                "pain_status_accuracy": pain_status_correct / len(results) if results else 0,
                "facial_asymmetry_accuracy": facial_asymmetry_correct / len(results) if results else 0,
                "gender_accuracy": gender_correct / len(results) if results else 0,
                "pain_status_correct": pain_status_correct,
                "facial_asymmetry_correct": facial_asymmetry_correct,
                "gender_correct": gender_correct
            },
            "detailed_results": results
        }
        
        return report
    
    def save_results(self, results: Dict, output_file: str = "batch_analysis_results.json"):
        """
        Save analysis results to file
        
        Args:
            results (Dict): Analysis results
            output_file (str): Output filename
        """
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to: {output_file}")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Batch image analysis test")
    parser.add_argument("--enable_compression", action="store_true", 
                       help="Enable image compression")
    parser.add_argument("--max_workers", type=int, default=16,
                       help="Maximum number of parallel workers")
    parser.add_argument("--eval_json", type=str, default="data_vl_all_face_val.json",
                       help="Test dataset JSON file path")
    parser.add_argument("--data_path_prefix", type=str, default="/data/bian/data",
                       help="Test dataset image path prefix")
    parser.add_argument("--output_file", type=str, default="batch_analysis_results.json",
                       help="Output filename")
    
    args = parser.parse_args()

    with open(args.eval_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Define regular expressions
    img_path_pattern = re.compile(r'<\|vision_start\|>(.*?)<\|vision_end\|>')  # Match image paths
    json_content_pattern = re.compile(r'```json\s*(.*?)\s*```', re.DOTALL)  # Match JSON content in code blocks

    # Extract test dataset information
    nums = 20
    count = 0
    val_data = []
    for item in data:
        # Extract user message (first conversation)
        user_msg = item['conversations'][0]['value']
        img_path_match = img_path_pattern.search(user_msg)
        if img_path_match is None:
            continue
        img_path = img_path_match.group(1).strip()
        img_path = args.data_path_prefix + img_path[11:]
        
        # Extract assistant reply (second conversation)
        assistant_msg= item['conversations'][1]['value']
        json_str_match = json_content_pattern.search(assistant_msg)
        if json_str_match is None:
            continue
        json_str = json_str_match.group(1).strip()
        assistant_json = json.loads(json_str)

        val_data.append((img_path, assistant_json))

        count += 1
        if count >= nums:
            break
    
    # Create analyzer
    analyzer = BatchImageAnalyzer(enable_compression=False)
    
    # Execute batch analysis
    print("=" * 50)
    print("Starting batch image analysis test")
    print("=" * 50)
    
    results = analyzer.batch_analyze(val_data, args.max_workers)
    
    # Print results summary
    print("\n" + "=" * 50)
    print("Analysis Results Summary")
    print("=" * 50)
    
    summary = results["summary"]
    accuracy = results["accuracy"]
    
    print(f"Total images: {summary['total_images']}")
    print(f"Successful analyses: {summary['successful_analyses']}")
    print(f"Failed analyses: {summary['failed_analyses']}")
    print(f"Total time: {summary['total_time_seconds']:.2f} seconds")
    print(f"Average time per image: {summary['average_time_per_image']:.2f} seconds")
    print(f"Processing speed: {summary['images_per_second']:.2f} images/second")
    
    print(f"\nAccuracy statistics:")
    print(f"Exact match rate: {accuracy['exact_match']:.2%}")
    print(f"Pain status recognition accuracy: {accuracy['pain_status_accuracy']:.2%} ({accuracy['pain_status_correct']}/{summary['total_images']})")
    print(f"Facial asymmetry recognition accuracy: {accuracy['facial_asymmetry_accuracy']:.2%} ({accuracy['facial_asymmetry_correct']}/{summary['total_images']})")
    print(f"Gender recognition accuracy: {accuracy['gender_accuracy']:.2%} ({accuracy['gender_correct']}/{summary['total_images']})")
    
    # Save results
    analyzer.save_results(results, args.output_file)
    
    print("\nTest completed!")


if __name__ == "__main__":
    main()