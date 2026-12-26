import cv2
import numpy as np
import os
import glob
import argparse

import event_corners as ec

# ==============================================================================
# STAŁE KONFIGURACYJNE (SPÓJNE Z MOCOWANIEM MATRYCY EVK4 HD I OBIEKTYWU FUJINON)
# ==============================================================================
CHESSBOARD_INTERNAL_CORNERS_X = 8  # Liczba wewnętrznych rogów w poziomie
CHESSBOARD_INTERNAL_CORNERS_Y = 6  # Liczba wewnętrznych rogów w pionie
TOTAL_CORNERS = CHESSBOARD_INTERNAL_CORNERS_X * CHESSBOARD_INTERNAL_CORNERS_Y

# Foldery wejściowe i wyjściowe
IMGS_FOLDER = 'imgs'
CSV_FOLDER = 'csv'
MANUAL_FOLDER = 'csv_manual'
SEEDS_FOLDER = 'seeds'                       # 4 przybliżone rogi (1, 8, 41, 48)
PREVIEW_FOLDER = os.path.join('output', 'annotations')
# ==============================================================================

# Zmiany względem wersji z zajęć:
#  - klawisz A: automatyczne wykrycie siatki i dopasowanie wszystkich 48 rogów,
#  - klawisz 4: klikamy tylko rogi 1, 8, 41 i 48, resztę dopasowuje program,
#  - punkty zapisywane są z dokładnością subpikselową (3 miejsca po przecinku),
#  - obrazy .png albo .jpg,
#  - tryb --batch: dopasowanie na wszystkich obrazach z imgs/ bez okna.
# Ręczne klikanie wszystkich punktów działa tak jak wcześniej.

# Zmienne globalne kontrolujące stan aplikacji
clicked_points = []
seed_points = []        # rogi 1, 8, 41, 48 klikane w trybie 4 punktów
seed_mode = False
img_display = None
img_original = None
window_name = "Prophesee EVK4 Annotator [Fujinon 1.8mm]"


def find_image(name):
    """Ścieżka do obrazu o podanej nazwie (z rozszerzeniem lub bez)."""
    base_name = os.path.splitext(os.path.basename(name))[0]
    for ext in ('.png', '.jpg'):
        path = os.path.join(IMGS_FOLDER, base_name + ext)
        if os.path.exists(path):
            return base_name, path
    return base_name, None


def redraw_image():
    """Przerysowuje obraz, nakładając aktualną listę punktów oraz linie pomocnicze."""
    global img_display
    img_display = img_original.copy()
    k = 16  # rysowanie z dokładnością 1/16 piksela

    # Kolejne punkty połączone linią, żeby od razu było widać kolejność wierszy
    if len(clicked_points) > 1:
        pts = np.round(np.array(clicked_points) * k).astype(np.int32)
        for r in range(0, len(pts), CHESSBOARD_INTERNAL_CORNERS_X):
            row = pts[r:r + CHESSBOARD_INTERNAL_CORNERS_X]
            cv2.polylines(img_display, [row.reshape(-1, 1, 2)], False, (0, 255, 0), 1, cv2.LINE_AA, 4)

    for idx, pt in enumerate(clicked_points):
        cv2.circle(img_display, tuple(np.round(np.array(pt) * k).astype(int)), 3 * k,
                   (0, 0, 255), -1, cv2.LINE_AA, 4)
        cv2.putText(img_display, str(idx + 1), (int(pt[0]) + 5, int(pt[1]) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

    for idx, pt in enumerate(seed_points):
        cv2.drawMarker(img_display, (int(pt[0]), int(pt[1])), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(img_display, ['1', '8', '41', '48'][idx], (int(pt[0]) + 8, int(pt[1]) + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)

    # Informacja o statusie na ekranie
    if seed_mode:
        status_text = f"Tryb 4 punktow: kliknij rog {['1', '8', '41', '48'][len(seed_points)]}"
        color = (255, 0, 255)
    else:
        status_text = f"Punkty: {len(clicked_points)} / {TOTAL_CORNERS}"
        color = (0, 255, 0) if len(clicked_points) == TOTAL_CORNERS else (0, 165, 255)
    cv2.putText(img_display, status_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    cv2.imshow(window_name, img_display)


def refine_from_seeds(seeds):
    """Dopasowanie 48 rogów do linii zdarzeń, start z 4 rogów."""
    global clicked_points
    corners, info = ec.refine_corners(img_original, np.array(seeds, np.float64), return_info=True)
    clicked_points = [tuple(p) for p in corners]
    if not ec.order_is_right_handed(corners):
        print("[UWAGA] Kolejność punktów jest odbita lustrzanie - kalibracja jej nie przyjmie.")
    if not info['ok']:
        print("[UWAGA] Dopasowanie linii jest niepewne - sprawdź punkty na obrazie.")
    print(f"Dopasowano {len(corners)} rogów. Odchylenie zdarzeń od linii: "
          f"{np.nanmax(info['row_resid'] + info['col_resid']):.2f} px")


def mouse_callback(event, x, y, flags, param):
    """Obsługa zdarzeń myszy: kliknięcie dodaje punkt, dwuklik usuwa ostatni."""
    global clicked_points, seed_points, seed_mode

    if event == cv2.EVENT_LBUTTONDOWN:
        if seed_mode:
            seed_points.append((x, y))
            if len(seed_points) == 4:
                seed_mode = False
                refine_from_seeds(seed_points)
            redraw_image()
        # Rejestrujemy tylko pojedyncze kliknięcie, jeśli limit nie został przekroczony
        elif len(clicked_points) < TOTAL_CORNERS:
            clicked_points.append((x, y))
            redraw_image()

    elif event == cv2.EVENT_LBUTTONDBLCLK and not seed_mode:
        # Dwuklik usuwa ostatnio dodany punkt (cofnij)
        if len(clicked_points) > 0:
            # Ponieważ EVENT_LBUTTONDOWN odpala się tuż przed dwuklikiem,
            # musimy usunąć punkt dodany przez pierwsze kliknięcie ORAZ punkt poprzedni.
            clicked_points.pop()  # Usuwa punkt z błędnego pierwszego kliknięcia dwukliku
            if len(clicked_points) > 0:
                clicked_points.pop()  # Usuwa faktyczny poprzedni punkt
            redraw_image()


def save_points(base_name, points, seeds=None, output_folder=CSV_FOLDER):
    os.makedirs(output_folder, exist_ok=True)
    csv_path = os.path.join(output_folder, f"{base_name}.csv")
    np.savetxt(csv_path, np.array(points, dtype=np.float64), fmt='%.3f', delimiter=',')
    if seeds is not None and len(seeds) == 4:
        os.makedirs(SEEDS_FOLDER, exist_ok=True)
        np.savetxt(os.path.join(SEEDS_FOLDER, f"{base_name}.csv"),
                   np.array(seeds, dtype=np.float64), fmt='%.1f', delimiter=',')
    return csv_path


def run_batch():
    """Dopasowanie od rogów ręcznych, z plików seeds/ lub wykrytych automatycznie."""
    os.makedirs(PREVIEW_FOLDER, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(IMGS_FOLDER, '*.png')) +
                   glob.glob(os.path.join(IMGS_FOLDER, '*.jpg')))
    print(f"Obrazów w {IMGS_FOLDER}/: {len(paths)}")
    for path in paths:
        base_name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        manual_path = os.path.join(MANUAL_FOLDER, f"{base_name}.csv")
        seeds_path = os.path.join(SEEDS_FOLDER, f"{base_name}.csv")
        if os.path.exists(manual_path):
            points = np.loadtxt(manual_path, delimiter=',')
            if points.shape != (TOTAL_CORNERS, 2) or not ec.order_is_right_handed(points):
                raise ValueError(f"Nieprawidłowa siatka rogów w {manual_path}")
            seeds, source = points[[0, 7, 40, 47]], MANUAL_FOLDER
        elif os.path.exists(seeds_path):
            seeds, source = np.loadtxt(seeds_path, delimiter=','), "seeds/"
        else:
            seeds, source = ec.auto_seeds(img), "auto"
        if seeds is None:
            print(f"[BŁĄD] {base_name}: nie znaleziono siatki - oznacz ręcznie (klawisz 4).")
            continue
        corners, info = ec.refine_corners(img, seeds, return_info=True)
        flags = [] if info['ok'] else ["NIEPEWNE"]
        if not ec.order_is_right_handed(corners):
            flags.append("LUSTRZANA KOLEJNOŚĆ")
        csv_path = save_points(base_name, corners, seeds)
        resid = np.nanmax(info['row_resid'] + info['col_resid'])
        shift = np.abs(info['row_shift'] + info['col_shift']).max()
        print(f"[{source:6s}] {base_name}: 48 rogów -> {csv_path}, odchylenie od linii "
              f"{resid:.2f} px, przesunięcie polaryzacji {shift:.2f} px {' '.join(flags)}")
        preview = ec.draw_corners(img, corners, seeds=seeds)
        cv2.imwrite(os.path.join(PREVIEW_FOLDER, f"{base_name}.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    global img_original, clicked_points, seed_points, seed_mode

    # Parser argumentów CLI
    parser = argparse.ArgumentParser(description="Narzędzie do adnotacji i korekcji rogów szachownicy.")
    parser.add_argument('--img', type=str, help="Nazwa pliku graficznego, np. frame_00015.png")
    parser.add_argument('--batch', action='store_true',
                        help="Dopasowanie podpikselowe dla wszystkich obrazów z imgs/")
    parser.add_argument('--manual', action='store_true', help="Zapis ręcznie wskazanych 48 rogów do csv_manual/")
    args = parser.parse_args()

    if args.batch:
        if args.manual:
            parser.error("--manual wymaga --img")
        run_batch()
        return
    if not args.img:
        parser.error("podaj --img albo --batch")

    # Wyznaczanie ścieżek do plików
    base_name, img_path = find_image(args.img)
    output_folder = MANUAL_FOLDER if args.manual else CSV_FOLDER
    csv_path = os.path.join(output_folder, f"{base_name}.csv")

    # Sprawdzenie dostępności obrazu
    if img_path is None:
        print(f"[BŁĄD] Nie znaleziono pliku graficznego: {base_name}.png/.jpg w {IMGS_FOLDER}/")
        return

    img_original = cv2.imread(img_path)

    # Automatyczne wykrywanie istniejących adnotacji (Opcja korekcji/Reload)
    if os.path.exists(csv_path):
        print(f"[RELOAD] Znaleziono istniejący plik adnotacji: {csv_path}. Wczytuję punkty do korekty...")
        try:
            pts_loaded = np.loadtxt(csv_path, delimiter=',')
            if len(pts_loaded.shape) == 2 and pts_loaded.shape[1] == 2:
                clicked_points = [tuple(p) for p in pts_loaded]
                print(f"Pomyślnie załadowano {len(clicked_points)} punktów.")
            else:
                print("[Ostrzeżenie] Plik CSV ma nieprawidłowy format. Zaczynam od zera.")
        except Exception as e:
            print(f"[Ostrzeżenie] Błąd podczas wczytywania CSV: {e}. Zaczynam od zera.")
    else:
        print(f"[NOWY] Brak pliku CSV. Tworzenie nowej sekwencji adnotacji dla {args.img}.")

    # Inicjalizacja okna OpenCV
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    redraw_image()

    print("\nInstrukcja obsługi:")
    print(" -> Lewe kliknięcie myszy: Dodaj punkt")
    print(" -> Podwójne kliknięcie: Usuń ostatni punkt (Cofnij)")
    if not args.manual:
        print(" -> Klawisz [A]: Automatyczne wykrycie siatki i dopasowanie 48 rogów")
        print(" -> Klawisz [4]: Kliknij rogi 1, 8, 41, 48, resztę dopasuje program")
    print(" -> Klawisz [S]: Zapisz punkty do CSV i wyjdź")
    print(" -> Klawisz [R]: Resetuj wszystkie punkty na tym obrazie")
    print(" -> Klawisz [ESC]: Wyjdź bez zapisywania")
    print("Kolejność: wiersz po wierszu, 8 rogów w wierszu. Gdy plansza stoi pionowo, wiersz")
    print("biegnie z góry na dół, a kolejne wiersze idą w lewo (inaczej kolejność jest lustrzana).")

    while True:
        key = cv2.waitKey(1) & 0xFF

        # Zapisz i zamknij (Klawisz 'S')
        if key == ord('s') or key == ord('S'):
            if len(clicked_points) != TOTAL_CORNERS:
                if args.manual:
                    print(f"[RĘCZNE] Zaznacz wszystkie {TOTAL_CORNERS} rogów.")
                    continue
                print(f"[OSTRZEŻENIE] Zaznaczono {len(clicked_points)} z {TOTAL_CORNERS} punktów. Czy na pewno zapisać? (t/n)")
                confirm = input().strip().lower()
                if confirm != 't':
                    continue
            if args.manual and not ec.order_is_right_handed(clicked_points):
                print("[RĘCZNE] Sprawdź kolejność rogów przed zapisem.")
                continue
            path = save_points(base_name, clicked_points, seed_points, output_folder)
            print(f"[ZAPISANO] Punkty zostały pomyślnie wyeksportowane do: {path}")
            break

        # Automatyczne wykrycie siatki (Klawisz 'A')
        elif not args.manual and key in (ord('a'), ord('A')):
            seeds = ec.auto_seeds(img_original)
            if seeds is None:
                print("[AUTO] Nie znaleziono pełnej siatki pól. Użyj trybu 4 punktów (klawisz 4).")
            else:
                seed_points = [tuple(p) for p in seeds]
                refine_from_seeds(seed_points)
            redraw_image()

        # Tryb 4 punktów (Klawisz '4')
        elif not args.manual and key == ord('4'):
            seed_mode = True
            seed_points = []
            clicked_points = []
            print("[TRYB 4] Kliknij kolejno rogi 1, 8, 41 i 48.")
            redraw_image()

        # Resetowanie punktów (Klawisz 'R')
        elif key == ord('r') or key == ord('R'):
            clicked_points = []
            seed_points = []
            seed_mode = False
            print("[RESET] Wyczyszczono listę punktów dla bieżącej klatki.")
            redraw_image()

        # Wyjście awaryjne bez zapisu (Klawisz ESC)
        elif key == 27:
            print("[ANULOWANO] Zamknięto program bez zapisywania zmian.")
            break

    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
