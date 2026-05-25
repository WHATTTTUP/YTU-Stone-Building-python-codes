import os
import cv2
import numpy as np
from pathlib import Path

def get_laplacian_variance(image):
    return cv2.Laplacian(image, cv2.CV_64F).var()

def extract_best_frames(video_path, output_dir, interval=5, threshold=50):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    cap = cv2.VideoCapture(str(video_path))
    count = 0
    saved_count = 0
    
    print(f"  > Processing: {video_path.name} (Sampling every {interval} frames, threshold {threshold})")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if count % interval == 0:
            variance = get_laplacian_variance(frame)
            if variance > threshold:
                filename = f"{video_path.stem}_f{count:06d}.jpg"
                cv2.imwrite(os.path.join(output_dir, filename), frame)
                saved_count += 1
        count += 1
    
    cap.release()
    print(f"  > Done! Extracted {saved_count} sharp frames to {output_dir}")

def main():
    base_dir = Path("E:/capstone-project")
    target_folder = base_dir / "19_10_2025"
    
    video_extensions = ['.mp4', '.mov', '.avi', '.mkv']
    
    if target_folder.exists() and target_folder.is_dir():
        print(f"\nScanning targeted folder: {target_folder.name}")
        videos = [v for v in target_folder.iterdir() if v.suffix.lower() in video_extensions]
        
        if videos:
            output_path = target_folder / "processed_frames"
            for video in videos:
                extract_best_frames(video, output_path)
        else:
            print(f"  No videos found in {target_folder.name}")
    else:
        print(f"Target folder {target_folder} does not exist.")

if __name__ == "__main__":
    main()
