import argparse
import os
from pathlib import Path
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Optional HEIC support via Pillow (+ pillow-heif)
try:
    from PIL import Image
    try:
        import pillow_heif  # registers HEIF with Pillow if installed
        pillow_heif.register_heif_ops()
    except Exception:
        pass
    PIL_OK = True
except Exception:
    PIL_OK = False

# --------------------------
# Helpers
# --------------------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def vprint(verbose, *args):
    if verbose: print(*args)

def save(name, img, outdir: Path, ext=".png", verbose=False):
    p = outdir / f"{name}{ext}"
    ok = cv2.imwrite(str(p), img)
    if not ok:
        raise RuntimeError(f"Failed to save file: {p}")
    vprint(verbose, "Saved:", p)
    return p

def to_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def plot_hist(img_gray, title, outdir: Path, verbose=False):
    hist = cv2.calcHist([img_gray],[0],None,[256],[0,256]).ravel().astype(int)
    plt.figure(figsize=(8,3))
    plt.bar(np.arange(256), hist)
    plt.title(title); plt.xlabel("Pixel"); plt.ylabel("Count"); plt.tight_layout()
    fp = outdir / f"{title.lower().replace(' ','_')}_hist.png"
    plt.savefig(fp); plt.close()
    vprint(verbose, "Saved:", fp)
    return fp

def _load_with_pillow(path: Path):
    # Pillow reads many formats; pillow-heif enables HEIC/HEIF.
    img_pil = Image.open(path)
    if img_pil.mode not in ("RGB", "RGBA", "L"):
        img_pil = img_pil.convert("RGB")
    arr = np.array(img_pil)
    # Convert RGB(A) -> BGR for OpenCV
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr[:, :, ::-1]
    elif arr.ndim == 3 and arr.shape[2] == 4:
        # drop alpha for simplicity
        arr = arr[:, :, :3][:, :, ::-1]
    return arr

def load_image(path: Path, verbose=False):
    """
    Attempts:
      1) OpenCV imread
      2) Pillow(+pillow-heif) fallback (handles HEIC/HEIF)
    Raises a clear error if file is missing or an iCloud placeholder.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Path does not exist: {path}\n"
            "• Check typos and quoting.\n"
            "• If this is in iCloud Drive, right-click the file in Finder and choose "
            "'Download Now' / 'Always Keep on This Mac'."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Not a file: {path}")

    # Quick size check – iCloud placeholders can be 0B
    try:
        if path.stat().st_size == 0:
            raise IOError(
                f"File is zero-bytes (possibly an iCloud placeholder): {path}\n"
                "Open it once in Preview to force a local download, then retry."
            )
    except Exception:
        pass

    # 1) Try OpenCV
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is not None:
        return img

    # 2) Pillow fallback (HEIC, exotic encodings)
    if PIL_OK:
        try:
            img = _load_with_pillow(path)
            return img
        except Exception as e:
            raise IOError(
                f"Failed to read image with OpenCV and Pillow: {path}\n{e}\n"
                "If this is a HEIC/HEIF file, install:\n"
                "  pip install pillow-heif\n"
                "and try again."
            )
    else:
        raise IOError(
            f"OpenCV could not read the file: {path}\n"
            "Install Pillow (and pillow-heif for HEIC):\n"
            "  pip install pillow pillow-heif"
        )

# --------------------------
# BASIC OPS (Practical 3)
# --------------------------
def basic_ops(img, base, outdir: Path, verbose=False):
    save(f"{base}_original", img, outdir, verbose=verbose)

    gray = to_gray(img)
    save(f"{base}_gray", gray, outdir, verbose=verbose)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    save(f"{base}_hsv", hsv, outdir, verbose=verbose)

    neg_gray = 255 - gray
    save(f"{base}_negative_gray", neg_gray, outdir, verbose=verbose)

    neg_color = 255 - img
    save(f"{base}_negative_color", neg_color, outdir, verbose=verbose)

# --------------------------
# INTENSITY TRANSFORMS (Practical 4)
# --------------------------
def log_transform(gray, c=1.0):
    x = gray.astype(np.float32)/255.0
    y = c*np.log1p(x)
    y /= (y.max() + 1e-8)
    return (y*255).astype(np.uint8)

def gamma_transform(gray, c=1.0, gamma=1.0):
    x = gray.astype(np.float32)/255.0
    y = np.clip(c*np.power(x, gamma), 0, 1)
    return (y*255).astype(np.uint8)

def piecewise_linear(gray, r1=0.3, s1=0.1, r2=0.7, s2=0.9):
    x = gray.astype(np.float32)/255.0
    y = np.empty_like(x)
    m1 = x <= r1
    m2 = (x > r1) & (x <= r2)
    m3 = x > r2
    y[m1] = (s1/r1)*x[m1]
    y[m2] = s1 + (s2 - s1)/(r2 - r1)*(x[m2] - r1)
    y[m3] = s2 + (1 - s2)/(1 - r2)*(x[m3] - r2)
    return (np.clip(y,0,1)*255).astype(np.uint8)

def intensity_ops(img, base, outdir: Path, gamma=0.6, verbose=False):
    gray = to_gray(img)
    save(f"{base}_neg", 255-gray, outdir, verbose=verbose)
    save(f"{base}_log", log_transform(gray, c=1.0), outdir, verbose=verbose)
    save(f"{base}_gamma_{gamma}", gamma_transform(gray, c=1.0, gamma=gamma), outdir, verbose=verbose)
    save(f"{base}_piecewise", piecewise_linear(gray), outdir, verbose=verbose)

# --------------------------
# HISTOGRAM OPS (Practical 4)
# --------------------------
def hist_equalize(gray):
    return cv2.equalizeHist(gray)

def clahe(gray, clip=3.0, tiles=(8,8)):
    # per OpenCV docs/tutorial
    cla = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=tiles)
    return cla.apply(gray)

def histogram_specification(src_gray, ref_gray):
    # Classic CDF mapping
    src_hist = cv2.calcHist([src_gray],[0],None,[256],[0,256]).ravel()
    ref_hist = cv2.calcHist([ref_gray],[0],None,[256],[0,256]).ravel()
    src_cdf = np.cumsum(src_hist) / max(src_hist.sum(), 1)
    ref_cdf = np.cumsum(ref_hist) / max(ref_hist.sum(), 1)
    mapping = np.zeros(256, dtype=np.uint8)
    j = 0
    for i in range(256):
        while j < 255 and ref_cdf[j] < src_cdf[i]:
            j += 1
        mapping[i] = j
    return mapping[src_gray]

def histogram_ops(img, base, outdir: Path, ref_img=None, verbose=False):
    gray = to_gray(img)
    plot_hist(gray, f"{base}_original", outdir, verbose=verbose)

    eq = hist_equalize(gray)
    save(f"{base}_equalized", eq, outdir, verbose=verbose)
    plot_hist(eq, f"{base}_equalized", outdir, verbose=verbose)

    cl = clahe(gray)
    save(f"{base}_clahe", cl, outdir, verbose=verbose)
    plot_hist(cl, f"{base}_clahe", outdir, verbose=verbose)

    if ref_img is not None:
        ref_gray = to_gray(ref_img)
        spec = histogram_specification(gray, ref_gray)
        save(f"{base}_hist_specified", spec, outdir, verbose=verbose)
        plot_hist(spec, f"{base}_hist_specified", outdir, verbose=verbose)

# --------------------------
# SPATIAL FILTERS (Practical 5)
# --------------------------
def spatial_filters(img, base, outdir: Path, verbose=False):
    gray = to_gray(img)

    save(f"{base}_lp_average", cv2.blur(gray, (5,5)), outdir, verbose=verbose)
    save(f"{base}_lp_gaussian", cv2.GaussianBlur(gray, (5,5), 1), outdir, verbose=verbose)
    save(f"{base}_lp_median", cv2.medianBlur(gray, 5), outdir, verbose=verbose)

    # Laplacian (high-pass)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap = cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    save(f"{base}_hp_laplacian", lap, outdir, verbose=verbose)

    # Prewitt (via kernels)
    kx = np.array([[1,0,-1],[1,0,-1],[1,0,-1]], dtype=np.float32)
    ky = np.array([[1,1,1],[0,0,0],[-1,-1,-1]], dtype=np.float32)
    prewitt = cv2.filter2D(gray, -1, kx) + cv2.filter2D(gray, -1, ky)
    save(f"{base}_hp_prewitt", prewitt, outdir, verbose=verbose)

    # Sobel magnitude
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    sobel = cv2.magnitude(sx, sy)
    sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    save(f"{base}_hp_sobel", sobel, outdir, verbose=verbose)

    # High-boost = original + (original - lowpass)
    low = cv2.GaussianBlur(gray, (5,5), 1)
    mask = cv2.subtract(gray, low)
    highboost = cv2.add(gray, mask)
    save(f"{base}_highboost", highboost, outdir, verbose=verbose)

# --------------------------
# FREQUENCY FILTERS (Practical 5)
# --------------------------
def dft(img_gray):
    f = cv2.dft(np.float32(img_gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    return np.fft.fftshift(f)

def idft(dft_shift):
    ishift = np.fft.ifftshift(dft_shift)
    inv = cv2.idft(ishift, flags=cv2.DFT_SCALE)  # scale per OpenCV note
    mag = cv2.magnitude(inv[:,:,0], inv[:,:,1])
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return mag

def _radial(shape):
    r, c = shape[0]//2, shape[1]//2
    Y, X = np.ogrid[:shape[0], :shape[1]]
    return np.sqrt((Y-r)**2 + (X-c)**2)

def ideal_lowpass_mask(shape, cutoff):
    dist = _radial(shape)
    return (dist <= cutoff).astype(np.float32)

def gaussian_lowpass_mask(shape, cutoff):
    dist2 = _radial(shape)**2
    return np.exp(-dist2/(2.0*cutoff*cutoff)).astype(np.float32)

def butterworth_lowpass_mask(shape, cutoff, order=2):
    dist = _radial(shape)
    return (1.0 / (1.0 + (dist / float(cutoff))**(2*order))).astype(np.float32)

def apply_freq_mask(gray, mask):
    d = dft(gray)
    mask2 = np.repeat(mask[:, :, None], 2, axis=2)  # 2 channels (real, imag)
    filtered = d * mask2
    return idft(filtered)

def frequency_filters(img, base, outdir: Path, cutoff=50, verbose=False):
    gray = to_gray(img)
    save(f"{base}_freq_lp_ideal",        apply_freq_mask(gray, ideal_lowpass_mask(gray.shape, cutoff)), outdir, verbose=verbose)
    save(f"{base}_freq_lp_gaussian",     apply_freq_mask(gray, gaussian_lowpass_mask(gray.shape, cutoff)), outdir, verbose=verbose)
    save(f"{base}_freq_lp_butterworth",  apply_freq_mask(gray, butterworth_lowpass_mask(gray.shape, cutoff, order=2)), outdir, verbose=verbose)

# --------------------------
# MAIN
# --------------------------
def main():
    ap = argparse.ArgumentParser(description="Image ops from your PDF practicals (robust loader, HEIC support, better DFT, and clearer errors).")
    ap.add_argument("--input", required=True, help="Path to input image")
    ap.add_argument("--out", default="out", help="Output directory")
    ap.add_argument("--ops", default="basic,intensity,hist,filters,freq",
                    help="Comma list: basic,intensity,hist,filters,freq")
    ap.add_argument("--gamma", type=float, default=0.6, help="Gamma for power-law")
    ap.add_argument("--clip", type=float, default=3.0, help="CLAHE clip limit")
    ap.add_argument("--tiles", nargs=2, type=int, default=[8,8], help="CLAHE tiles (rows cols)")
    ap.add_argument("--ref", help="Reference image for histogram specification")
    ap.add_argument("-v","--verbose", action="store_true", help="Verbose logging")
    args = ap.parse_args()

    inpath = Path(args.input)
    outdir = Path(args.out)
    ensure_dir(outdir)

    # Load image with robust fallback / helpful errors
    img = load_image(inpath, verbose=args.verbose)

    base = inpath.stem
    ops = {o.strip().lower() for o in args.ops.split(",")}

    if "basic" in ops:
        basic_ops(img, base, outdir, verbose=args.verbose)

    if "intensity" in ops:
        intensity_ops(img, base, outdir, gamma=args.gamma, verbose=args.verbose)

    if "hist" in ops:
        ref_img = None
        if args.ref:
            ref_path = Path(args.ref)
            try:
                ref_img = load_image(ref_path, verbose=args.verbose)
            except Exception as e:
                print(f"[warn] Could not read reference image: {e}")
                ref_img = None
        histogram_ops(img, base, outdir, ref_img=ref_img, verbose=args.verbose)

    if "filters" in ops:
        spatial_filters(img, base, outdir, verbose=args.verbose)

    if "freq" in ops:
        frequency_filters(img, base, outdir, cutoff=50, verbose=args.verbose)

    print(f"Done. Results saved to: {outdir.resolve()}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nERROR:", e, file=sys.stderr)
        sys.exit(1)