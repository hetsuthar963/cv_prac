# # Image Lab — CLI (OpenCV + robust loading)

A tiny command-line tool to run the exact image ops from your CV PDF practicals:
read/write & color conversions, intensity transforms (log/gamma/piecewise),
histogram ops (equalize/CLAHE/specification), spatial filters (LP/HP/edges),
and frequency-domain low-pass masks. Includes a robust loader for macOS
+iCloud and HEIC/HEIF fallback via Pillow.


# Features
	•	Robust file loading: OpenCV → Pillow fallback (HEIC/HEIF supported with pillow-heif)
	•	Basic ops: grayscale, HSV, negatives (gray & color)
	•	Intensity transforms: log, gamma (power-law), piecewise linear
	•	Histogram ops: original histogram, equalization, CLAHE, histogram specification (to reference      image)
	•	Spatial filters: average, Gaussian, median, Laplacian, Prewitt, Sobel, high-boost
	•	Frequency filters: ideal / Gaussian / Butterworth low-pass (DFT/IDFT with correct scaling)
	•	Nice CLI: choose ops, set parameters, verbose mode; output saved as PNGs in a folder

⸻

# Requirements

python 3.9+
pip install opencv-python numpy matplotlib
optional (recommended for HEIC/HEIF and exotic formats)
pip install pillow pillow-heif



# Usage

python opencv_prac.py --input /path/to/image.jpg --out out


# Common options

--ops basic,intensity,hist,filters,freq   # choose groups (default: all)
--gamma 0.6                               # gamma for power-law
--clip 3.0 --tiles 8 8                    # CLAHE parameters
--ref /path/to/reference.jpg              # for histogram specification
-v, --verbose                             # print what’s happening

# Examples

- Run everything
python opencv_prac.py --input "img.png" --out out -v

- Only histogram ops (plus CLAHE)
python opencv_prac.py --input "img.png" --out out --ops hist --clip 2.5 --tiles 8 8

- Intensity transforms with gamma 0.5
python opencv_prac.py --input "img.png" --out out --ops intensity --gamma 0.5

- Histogram specification to match a reference image
python opencv_prac.py --input "source.jpg" --ref "reference.jpg" --ops hist --out out

Outputs are saved as PNGs in the out/ directory with descriptive filenames, e.g.
photo_gray.png, photo_equalized.png, photo_hp_sobel.png,
photo_freq_lp_butterworth.png, etc., plus histogram plots *_hist.png.



Troubleshooting (macOS + iCloud)
	•	If you see: imread(...) can't open/read file or Could not read image:
	1.	Verify the path (quote it)
	2.	If the file is in iCloud Drive, right-click → Download Now (placeholders can be 0B)
	3.	For HEIC/HEIF, install: pip install pillow pillow-heif



Notes
	•	Frequency domain uses cv2.idft(..., DFT_SCALE) for proper inversion.
	•	We save PNG by default for lossless results; adjust the save() helper if you prefer JPG.



---

## Disclaimer

This project was created with the assistance of ChatGPT and is intended **only for personal learning and educational use**.  
No license has been applied, which means **all rights are reserved**.  
You may view and study the code, but you are **not permitted to copy, modify, or redistribute** it without explicit permission.