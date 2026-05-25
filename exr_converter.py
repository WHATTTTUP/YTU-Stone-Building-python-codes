import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np
import shutil
path=''

source_dir = path
target_dir = path

def process_and_copy(src, dst):
    if not os.path.exists(dst):
        os.makedirs(dst)

    for filename in os.listdir(src):
        src_file = os.path.join(src, filename)
        dst_file = os.path.join(dst, filename)

        if not os.path.isfile(src_file):
            continue

        if filename.lower().endswith(".exr"):
            png_filename = filename.replace(".exr", ".png").replace(".EXR", ".png")
            png_path = os.path.join(dst, png_filename)
            
            print(f"Dönüştürülüyor: {filename}")
            # EXR dosyasını oku
            img = cv2.imread(src_file, cv2.IMREAD_UNCHANGED)
            
            if img is not None:
                # Gamma Düzeltmesi (Linear -> sRGB)
                img = np.clip(img, 0, 1)
                img = np.power(img, 1.0/2.2) 
                
                # 8-bit'e dönüştür
                img_8bit = (img * 255).astype(np.uint8)
                cv2.imwrite(png_path, img_8bit)
            else:
                print(f"Error in {filename}.")
            
        elif filename.lower().endswith(".mtl"):
            with open(src_file, 'r', encoding='utf-8') as f:
                content = f.read()
            # Uzantıları güncelle
            new_content = content.replace(".exr", ".png").replace(".EXR", ".png")
            with open(dst_file, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"MTL updated: {filename}")
                
        else:
            # OBJ ve diğer dosyaları doğrudan kopyala
            shutil.copy2(src_file, dst_file)

if __name__ == "__main__":
    process_and_copy(source_dir, target_dir)
    print(f"\nProcess Done. Files: {target_dir}")
