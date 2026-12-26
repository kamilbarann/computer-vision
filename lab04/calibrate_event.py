import cv2
import numpy as np
import glob
import json
import os

from panorama_lut import fit_vertical_range

# ==============================================================================
# STAŁE KONFIGURACYJNE
# ==============================================================================
CHESSBOARD_INTERNAL_CORNERS_X = 8  # 9 pól w rzędzie daje 8 wewnętrznych rogów
CHESSBOARD_INTERNAL_CORNERS_Y = 6  # 7 pól w kolumnie daje 6 wewnętrznych rogów
SQUARE_SIZE_METERS = 0.04          # Rozmiar boku kwadratu: 4 cm = 0.04 m

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
SENSOR_PIXEL_SIZE_MM = 0.00486     # Rozmiar piksela Sony IMX636 (4.86 um)
LENS_FOCAL_LENGTH_MM = 1.8         # Ogniskowa obiektywu Fujinon FE185C057HA-1

# Podfolder zawierający pliki sekwencji .csv
CSV_SUBFOLDER = 'csv'
OUTPUT_JSON = os.path.join('output', 'calibration.json')

# ==============================================================================

# 1. Definicja punktów idealnych 3D (Z=0, jednostki: metry)
pattern_size = (CHESSBOARD_INTERNAL_CORNERS_X, CHESSBOARD_INTERNAL_CORNERS_Y)
total_corners = CHESSBOARD_INTERNAL_CORNERS_X * CHESSBOARD_INTERNAL_CORNERS_Y

objp = np.zeros((1, total_corners, 3), np.float32)
objp[0, :, :2] = np.mgrid[0:CHESSBOARD_INTERNAL_CORNERS_X, 0:CHESSBOARD_INTERNAL_CORNERS_Y].T.reshape(-1, 2) * SQUARE_SIZE_METERS

objpoints = []  # Trójwymiarowe punkty rzeczywiste
imgpoints = []  # Dwuwymiarowe punkty z plików CSV
names = []      # Nazwy klatek (do tabeli błędów)

# Wyszukiwanie wszystkich plików CSV w podfolderze csv/
csv_pattern = os.path.join(CSV_SUBFOLDER, '*.csv')
csv_files = sorted(glob.glob(csv_pattern))

if not csv_files:
    raise FileNotFoundError(f"Nie znaleziono plików .csv w podfolderze: {CSV_SUBFOLDER}/")

print(f"Znaleziono {len(csv_files)} plików sekwencji CSV do wczytania.")

# 2. Parsowanie plików CSV
for csv_path in csv_files:
    try:
        # Wczytanie współrzędnych X, Y (punkty mogą być ułamkowe - adnotacja subpikselowa)
        corners_list = np.loadtxt(csv_path, delimiter=',')

        # Walidacja kształtu danych wejściowych
        if corners_list.shape != (total_corners, 2):
            print(f"[BŁĄD] Plik {csv_path} ma niepoprawny kształt danych {corners_list.shape}. Oczekiwano ({total_corners}, 2). Pomijam.")
            continue

        # Sprawdzenie orientacji numeracji rogów na widocznej stronie planszy
        c = corners_list.reshape(CHESSBOARD_INTERNAL_CORNERS_Y, CHESSBOARD_INTERNAL_CORNERS_X, 2)
        a, b = c[0, -1] - c[0, 0], c[-1, 0] - c[0, 0]
        if a[0] * b[1] - a[1] * b[0] <= 0:
            print(f"[BŁĄD] Plik {csv_path}: kolejność punktów jest lustrzana. Pomijam.")
            continue

        # Konwersja do struktury wymaganej przez cv2.fisheye (Float32, kształt: (N, 1, 2))
        corners_np = corners_list.astype(np.float32).reshape(-1, 1, 2)

        imgpoints.append(corners_np)
        objpoints.append(objp)
        names.append(os.path.splitext(os.path.basename(csv_path))[0])
        print(f"[Wczytano] Pomyślnie zaimportowano punkty z: {csv_path}")

    except Exception as e:
        print(f"[BŁĄD] Nie udało się sparsować pliku {csv_path}. Powód: {e}")

if len(objpoints) < 3:
    raise RuntimeError("Za mało poprawnych plików CSV (wymagane minimum 3 stabilne klatki do kalibracji).")

# 3. Matematyczna kalibracja modelu F-Theta (KB4 / FK4)
f_nominal_px = LENS_FOCAL_LENGTH_MM / SENSOR_PIXEL_SIZE_MM
K_initial = np.array([
    [f_nominal_px, 0.0,          IMAGE_WIDTH / 2.0],
    [0.0,          f_nominal_px, IMAGE_HEIGHT / 2.0],
    [0.0,          0.0,          1.0]
], dtype=np.float32)

D_initial = np.zeros((4, 1), dtype=np.float32)

# Flagi konfiguracji optymalizacyjnej dla sensorów Prophesee i optyki Fujinon
calibration_flags = cv2.fisheye.CALIB_USE_INTRINSIC_GUESS + cv2.fisheye.CALIB_FIX_SKEW + cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC

print(f"\nUruchamianie silnika kalibracji OpenCV Fisheye dla {len(objpoints)} klatek...")
rms, K_calibrated, D_calibrated, rvecs, tvecs = cv2.fisheye.calibrate(
    objpoints, imgpoints, (IMAGE_WIDTH, IMAGE_HEIGHT),
    K_initial, D_initial, flags=calibration_flags,
    criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 300, 1e-7)
)

print(f"\n================ MATRYCA I WSPÓŁCZYNNIKI SPECYFIKACJI ================")
print(f"Błąd reprojekcji (RMS): {rms:.4f} piksela")
print(f"Wyznaczona macierz wewnętrzna K:\n{K_calibrated}")
print(f"Współczynniki dystorsji D (k1, k2, k3, k4): {D_calibrated.flatten()}")
print(f"======================================================================\n")

# Błąd reprojekcji każdej klatki (RMS liczony tak samo jak w cv2.fisheye.calibrate)
per_image = []
print("Klatka            RMS [px]   maks. [px]   odległość [m]")
for name, obj, img, rvec, tvec in zip(names, objpoints, imgpoints, rvecs, tvecs):
    proj, _ = cv2.fisheye.projectPoints(obj, rvec, tvec, K_calibrated, D_calibrated)
    err = np.linalg.norm(proj.reshape(-1, 2) - img.reshape(-1, 2), axis=1)
    item = {"frame": name, "rms": float(np.sqrt(np.mean(err ** 2))), "max": float(err.max()),
            "distance_m": float(np.linalg.norm(tvec))}
    per_image.append(item)
    print(f"{name:16s}  {item['rms']:8.3f}   {item['max']:9.2f}   {item['distance_m']:12.2f}")
print(f"Wymaganie RMS <= 0.5 px: {'spełnione' if rms <= 0.5 else 'NIESPEŁNIONE'}")

print("Generowanie tablic mapowania LUT dla panoramy...")
(map_pan_x, map_pan_y), half_height = fit_vertical_range(K_calibrated, D_calibrated, (IMAGE_WIDTH, IMAGE_HEIGHT))
print(f"Wysokość na walcu: od {-half_height:.4f} do {half_height:.4f}")

os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
with open(OUTPUT_JSON, 'w') as f:
    json.dump({"rms": rms, "K": K_calibrated.tolist(), "D": D_calibrated.flatten().tolist(),
               "f_nominal_px": f_nominal_px, "n_images": len(names), "per_image": per_image,
               "rvecs": [r.flatten().tolist() for r in rvecs],
               "tvecs": [t.flatten().tolist() for t in tvecs],
               "panorama_half_height": half_height}, f, indent=2)
print(f"Wyniki zapisano do {OUTPUT_JSON}")

# Zapisanie macierzy kalibracji oraz map LUT, aby móc ich użyć w potoku przetwarzania zdarzeń
np.save('K_calibrated.npy', K_calibrated)
np.save('D_calibrated.npy', D_calibrated)
np.save('map_pan_x.npy', map_pan_x)
np.save('map_pan_y.npy', map_pan_y)
print("Pomyślnie zapisano pliki konfiguracyjne (.npy) do ponownego użycia.")
