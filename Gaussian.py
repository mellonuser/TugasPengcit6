import cv2
import numpy as np

# ==============================
# LOAD IMAGE (COLOR)
# ==============================

img_color: np.ndarray | None = cv2.imread("gambar_asli.png")

if img_color is None:
    raise FileNotFoundError(
        "Error: gambar_asli.png tidak ditemukan! "
        "Pastikan file berada di folder yang sama dengan script."
    )

img_color = img_color.astype(np.float32) / 255.0
rows_c, cols_c, ch_c = img_color.shape


# ==============================
# LOAD IMAGE (GRAYSCALE)
# ==============================

img_gray: np.ndarray | None = cv2.imread("gambar_gray.png", cv2.IMREAD_GRAYSCALE)

if img_gray is None:
    raise FileNotFoundError(
        "Error: gambar_gray.png tidak ditemukan! "
        "Pastikan file grayscale berada di folder yang sama dengan script."
    )

img_gray = img_gray.astype(np.float32) / 255.0
rows_g, cols_g = img_gray.shape


# ==============================
# NOISE PARAMETERS
# ==============================

meanN = 0.0
var1 = 0.01
var2 = 0.05


# =========================================================
# GAUSSIAN NOISE UNTUK CITRA COLOR (LEVEL 1 & LEVEL 2)
# =========================================================

noise_c1 = np.random.normal(meanN, np.sqrt(var1), (rows_c, cols_c, ch_c)).astype(np.float32)
noisy_color1 = np.clip(img_color + noise_c1, 0, 1)
cv2.imwrite("Gaussian_color_level1.png", (noisy_color1 * 255).astype(np.uint8))

noise_c2 = np.random.normal(meanN, np.sqrt(var2), (rows_c, cols_c, ch_c)).astype(np.float32)
noisy_color2 = np.clip(img_color + noise_c2, 0, 1)
cv2.imwrite("Gaussian_color_level2.png", (noisy_color2 * 255).astype(np.uint8))


# =========================================================
# GAUSSIAN NOISE UNTUK CITRA GRAYSCALE (LEVEL 1 & LEVEL 2)
# =========================================================

noise_g1 = np.random.normal(meanN, np.sqrt(var1), (rows_g, cols_g)).astype(np.float32)
noisy_gray1 = np.clip(img_gray + noise_g1, 0, 1)
cv2.imwrite("Gaussian_gray_level1.png", (noisy_gray1 * 255).astype(np.uint8))

noise_g2 = np.random.normal(meanN, np.sqrt(var2), (rows_g, cols_g)).astype(np.float32)
noisy_gray2 = np.clip(img_gray + noise_g2, 0, 1)
cv2.imwrite("Gaussian_gray_level2.png", (noisy_gray2 * 255).astype(np.uint8))


# ==============================
# EVALUASI MSE COLOR
# ==============================

mse_color1 = float(np.mean((img_color - noisy_color1) ** 2))
mse_color2 = float(np.mean((img_color - noisy_color2) ** 2))

# ==============================
# EVALUASI MSE GRAYSCALE
# ==============================

mse_gray1 = float(np.mean((img_gray - noisy_gray1) ** 2))
mse_gray2 = float(np.mean((img_gray - noisy_gray2) ** 2))


# ==============================
# PRINT OUTPUT
# ==============================

print("=== MSE CITRA COLOR ===")
print("MSE Gaussian Level 1 (Color) =", mse_color1)
print("MSE Gaussian Level 2 (Color) =", mse_color2)

print("\n=== MSE CITRA GRAYSCALE ===")
print("MSE Gaussian Level 1 (Gray)  =", mse_gray1)
print("MSE Gaussian Level 2 (Gray)  =", mse_gray2)