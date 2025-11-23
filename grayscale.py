print("Script dimulai")

import cv2

print("Modul cv2 terload")

img = cv2.imread("gambar_asli.png")
print("img =", img)

if img is None:
    print("Error: Gambar tidak ditemukan!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("Konversi grayscale sukses")

cv2.imwrite("gambar_gray.png", gray)
print("File grayscale disimpan.")