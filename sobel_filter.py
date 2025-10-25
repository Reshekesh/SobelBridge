# sobel_filter.py
from PIL import Image
import numpy as np
import os

def load_image_grayscale(path):
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.float32)

def save_image_from_array(arr, out_path):
    arr_uint8 = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr_uint8).save(out_path)
    print(f"✅ Output image saved as: {out_path}")

def sobel_filter(image_array):
    Kx = np.array([[ -1, 0, 1],
                   [ -2, 0, 2],
                   [ -1, 0, 1]], dtype=np.float32)
    Ky = np.array([[  1,  2,  1],
                   [  0,  0,  0],
                   [ -1, -2, -1]], dtype=np.float32)

    h, w = image_array.shape
    padded = np.pad(image_array, ((1,1),(1,1)), mode='edge')
    G = np.zeros_like(image_array, dtype=np.float32)

    for y in range(h):
        for x in range(w):
            region = padded[y:y+3, x:x+3]
            gx = np.sum(Kx * region)
            gy = np.sum(Ky * region)
            G[y, x] = np.hypot(gx, gy)

    G = (G / (G.max() + 1e-8)) * 255.0
    return G

def main():
    input_path = "bridge.jpg"
    output_path = "bridge_sobel.png"

    if not os.path.exists(input_path):
        print(f"❌ Error: '{input_path}' not found in the main folder.")
        return

    print("🔹 Applying Sobel Filter...")
    img_arr = load_image_grayscale(input_path)
    result = sobel_filter(img_arr)
    save_image_from_array(result, output_path)
    print("✅ Process complete! Check your main folder for 'bridge_sobel.png'.")

if __name__ == "__main__":
    main()
