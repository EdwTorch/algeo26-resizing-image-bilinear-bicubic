import time
import numpy as np
from PIL import Image



def load_image(path):
    img = Image.open(path)
    return np.asarray(img, dtype=np.float64)


def save_image(array, path):
    img_uint8 = np.clip(np.round(array), 0, 255).astype(np.uint8)
    Image.fromarray(img_uint8).save(path)


def inverse_mapping(H, W, sx, sy, px=0.0, py=0.0):
    H_out = int(round(H * sy))
    W_out = int(round(W * sx))

    # Matriks translasi dan skala homogen 3x3
    translasi_pusat = np.array([
        [1, 0, -px],
        [0, 1, -py],
        [0, 0,   1]
    ], dtype=np.float64)

    matriks_dilatasi = np.array([
        [sx,  0, 0],
        [ 0, sy, 0],
        [ 0,  0, 1]
    ], dtype=np.float64)

    translasi_origin_img = np.array([
        [1, 0, px],
        [0, 1, py],
        [0, 0,  1]
    ], dtype=np.float64)

    # Membentuk Matriks M dan inversnya M^(-1)
    M = translasi_origin_img  @ matriks_dilatasi @ translasi_pusat
    M_invers = np.linalg.inv(M)

    # Membuat kisi koordinat piksel keluaran (x', y')
    y_out, x_out = np.indices((H_out, W_out), dtype=np.float64)
    ones = np.ones_like(x_out)
    coords_out = np.stack([x_out, y_out, ones], axis=0).reshape(3, -1)

    # Inverse mapping: v = M^(-1) * v'
    coords_in = M_invers @ coords_out
    x_in = coords_in[0].reshape(H_out, W_out)
    y_in = coords_in[1].reshape(H_out, W_out)

    return x_in, y_in, H_out, W_out


def resize_bilinear(img, sx, sy, px=0.0, py=0.0):
    H, W = img.shape[:2]
    x, y, H_out, W_out = inverse_mapping(H, W, sx, sy, px, py)

    
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    alpha = x - x0
    beta = y - y0

    
    x0_c = np.clip(x0, 0, W - 1)
    x1_c = np.clip(x0 + 1, 0, W - 1)
    y0_c = np.clip(y0, 0, H - 1)
    y1_c = np.clip(y0 + 1, 0, H - 1)

    
    f00 = img[y0_c, x0_c]
    f10 = img[y0_c, x1_c]
    f01 = img[y1_c, x0_c]
    f11 = img[y1_c, x1_c]

    
    if img.ndim == 3:
        alpha = alpha[..., None]
        beta = beta[..., None]

    
    out = (
        (1 - alpha) * (1 - beta) * f00 +
        alpha * (1 - beta) * f10 +
        (1 - alpha) * beta * f01 +
        alpha * beta * f11
    )
    return out



def keys_kernel(d, a=-0.5):
    
    d = np.abs(d)
    w = np.zeros_like(d, dtype=np.float64)

    mask1 = (d <= 1.0)
    mask2 = (d > 1.0) & (d < 2.0)

    d1 = d[mask1]
    w[mask1] = (a + 2.0) * d1**3 - (a + 3.0) * d1**2 + 1.0

    d2 = d[mask2]
    w[mask2] = a * d2**3 - 5.0 * a * d2**2 + 8.0 * a * d2 - 4.0 * a

    return w


def resize_bicubic(img, sx, sy, px=0.0, py=0.0, a=-0.5):
    H, W = img.shape[:2]
    x, y, H_out, W_out = inverse_mapping(H, W, sx, sy, px, py)

    
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    alpha = x - x0
    beta = y - y0

    
    pad_width = ((2, 2), (2, 2)) + ((0, 0),) * (img.ndim - 2)
    img_pad = np.pad(img, pad_width, mode="edge")

    
    x0_c = np.clip(x0, 0, W - 1)
    y0_c = np.clip(y0, 0, H - 1)

    
    wx = [
        keys_kernel(1.0 + alpha, a),
        keys_kernel(alpha, a),
        keys_kernel(1.0 - alpha, a),
        keys_kernel(2.0 - alpha, a),
    ]
    wy = [
        keys_kernel(1.0 + beta, a),
        keys_kernel(beta, a),
        keys_kernel(1.0 - beta, a),
        keys_kernel(2.0 - beta, a),
    ]

    
    out_shape = (H_out, W_out) + img.shape[2:]
    out = np.zeros(out_shape, dtype=np.float64)

    for i in range(-1, 3):        
        for j in range(-1, 3):    
            piksel = img_pad[y0_c + j + 2, x0_c + i + 2]
            bobot = wx[i + 1] * wy[j + 1]
            if img.ndim == 3:
                bobot = bobot[..., None]
            out += bobot * piksel

    return out



if __name__ == "__main__":
    
    input_path = "image.png"    
    sx, sy = 2.0, 1.0           # Skala perbesaran x dan y
    px, py = 0.0, 0.0           # Titik Pusat / Anchor Point

    
    img = load_image(input_path)
    print(f"Ukuran asli: {img.shape[1]} x {img.shape[0]}")

    # Proses Bilinear
    t0 = time.perf_counter()
    res_bilinear = resize_bilinear(img, sx, sy, px, py)
    t_bilinear = time.perf_counter() - t0
    save_image(res_bilinear, "hasil_bilinear.png")
    print(f"Bilinear selesai dalam {t_bilinear:.4f} detik -> hasil_bilinear.png")

    # Proses Bikubik
    t0 = time.perf_counter()
    res_bicubic = resize_bicubic(img, sx, sy, px, py, a=-0.5)
    t_bicubic = time.perf_counter() - t0
    save_image(res_bicubic, "hasil_bicubic.png")
    print(f"Bikubik selesai dalam  {t_bicubic:.4f} detik -> hasil_bicubic.png")
    diff = np.abs(res_bicubic - res_bilinear)
    print("Selisih rata-rata (MAE):", np.mean(diff))
    print("Selisih maksimum piksel:", np.max(diff))