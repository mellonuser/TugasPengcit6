import cv2
import numpy as np


# ============================
# LOAD ORIGINAL IMAGES (For MSE)
# ============================

img_color: np.ndarray | None = cv2.imread("gambar_asli.png")
img_gray: np.ndarray | None = cv2.imread("gambar_gray.png", cv2.IMREAD_GRAYSCALE)

if img_color is None:
    raise FileNotFoundError("gambar_asli.png tidak ditemukan!")

if img_gray is None:
    raise FileNotFoundError("gambar_gray.png tidak ditemukan!")

img_color = img_color.astype(np.float32)
img_gray = img_gray.astype(np.float32)


# ============================
# LOAD 4 NOISY GAUSSIAN IMAGES
# ============================

inputs: dict[str, np.ndarray] = {}

def load_image(path: str, mode=None):
    img: np.ndarray | None = cv2.imread(path, mode)
    if img is None:
        raise FileNotFoundError(f"{path} tidak ditemukan!")
    return img.astype(np.float32)

inputs["color_level1"] = load_image("Gaussian_color_level1.png")
inputs["color_level2"] = load_image("Gaussian_color_level2.png")
inputs["gray_level1"] = load_image("Gaussian_gray_level1.png", cv2.IMREAD_GRAYSCALE)
inputs["gray_level2"] = load_image("Gaussian_gray_level2.png", cv2.IMREAD_GRAYSCALE)


# ============================
# MANUAL FILTER IMPLEMENTATION
# ============================

def apply_filter(image: np.ndarray, ksize: int, mode: str) -> np.ndarray:
    pad = ksize // 2
    rows, cols = image.shape[:2]
    channels = 1 if len(image.shape) == 2 else image.shape[2]

    output = np.zeros_like(image)

    for ch in range(channels):
        img_ch = image if channels == 1 else image[:, :, ch]
        padded = np.pad(img_ch, pad, mode='edge')

        for i in range(rows):
            for j in range(cols):
                window = padded[i:i + ksize, j:j + ksize].flatten()

                if mode == "min":
                    value = np.min(window)
                elif mode == "max":
                    value = np.max(window)
                elif mode == "median":
                    value = np.median(window)
                elif mode == "mean":
                    value = np.mean(window)
                else:
                    raise ValueError("Filter tidak dikenal")

                if channels == 1:
                    output[i, j] = value
                else:
                    output[i, j, ch] = value

    return output


# ============================
# MSE FUNCTION
# ============================

def MSE(original: np.ndarray, processed: np.ndarray) -> float:
    return float(np.mean((original - processed) ** 2))


# ============================
# PROCESS FILTER + SAVE + MSE
# ============================

ksize = 3  # bebas: 3, 5, 7, dsb.

for name, noisy_img in inputs.items():

    print(f"\n=== Memproses {name} ===")

    # Tentukan file asli yang sesuai (color atau gray)
    original = img_color if "color" in name else img_gray

    # MIN FILTER
    out_min = apply_filter(noisy_img, ksize, "min")
    cv2.imwrite(f"{name}_min.png", out_min)
    print("MSE min     =", MSE(original, out_min))

    # MAX FILTER
    out_max = apply_filter(noisy_img, ksize, "max")
    cv2.imwrite(f"{name}_max.png", out_max)
    print("MSE max     =", MSE(original, out_max))

    # MEDIAN FILTER
    out_median = apply_filter(noisy_img, ksize, "median")
    cv2.imwrite(f"{name}_median.png", out_median)
    print("MSE median  =", MSE(original, out_median))

    # MEAN FILTER
    out_mean = apply_filter(noisy_img, ksize, "mean")
    cv2.imwrite(f"{name}_mean.png", out_mean)
    print("MSE mean    =", MSE(original, out_mean))


print("\n=== Semua proses selesai! ===")