"""Rogi szachownicy z dokładnością subpikselową na klatkach z kamery eventowej.

Na klatce eventowej nie widać czarnych i białych pól, tylko linie w miejscach,
po których w czasie akumulacji przesunęły się krawędzie pól. Rogi wewnętrzne
to przecięcia tych linii.

Kroki:
1. event_map(): piksele ze zdarzeniami i ich polaryzacja (białe albo niebieskie).
2. auto_seeds(): pola planszy to zamknięte obszary między liniami. Ich środki
   tworzą siatkę, z której wychodzą przybliżone położenia rogów 1, 8, 41 i 48.
   Te same 4 rogi można też kliknąć ręcznie (annotate_event.py, klawisz 4).
3. refine_corners(): każdą wewnętrzną linię siatki dopasowuję wielomianem do
   zdarzeń leżących w jej pobliżu, a rogi to przecięcia dopasowanych linii.

Wzdłuż jednej linii odcinki mają na zmianę różną polaryzację (krawędź
czarne/białe i białe/czarne), a przy szybszym ruchu pasma obu polaryzacji są
przesunięte względem siebie. Dlatego model linii ma dodatkowy składnik na to
przesunięcie i dopasowana krzywa leży w połowie między polaryzacjami, niezależnie
od tego, ile odcinków danej polaryzacji ma linia.
"""

import cv2
import numpy as np

NX = 8  # rogi wewnętrzne w wierszu
NY = 6  # liczba wierszy


def event_map(img, thr=60, min_neighbours=5):
    """Mapa zdarzeń (1/0) bez pojedynczych pikseli szumu i polaryzacja (+1 białe, -1 niebieskie).

    Kolor tła to mediana obrazu, więc działa to i dla kolorów Prophesee (białe i
    niebieskie na granatowym tle), i dla klatek białe na czarnym (tam wszystkie
    zdarzenia dostają polaryzację +1).
    """
    img16 = img.astype(np.int16)
    bg = np.median(img16.reshape(-1, 3), axis=0)
    strength = np.abs(img16 - bg).max(axis=2)
    m = (strength > thr).astype(np.float32)
    dens = cv2.boxFilter(m, -1, (5, 5), normalize=False)   # zdarzenia w oknie 5x5
    m = m * (dens >= min_neighbours)
    pol = np.where(img16[:, :, 2] > 150, 1, -1).astype(np.int8)  # kanał R: białe vs niebieskie
    return m, pol


def board_points(nx=NX, ny=NY):
    """Współrzędne (kolumna, wiersz) rogów na planszy, w kolejności z annotate_event.py."""
    jj, ii = np.mgrid[0:ny, 0:nx]
    return np.stack([ii.ravel(), jj.ravel()], axis=1).astype(np.float64)


def seeds_homography(seeds, nx=NX, ny=NY):
    """Homografia z planszy do obrazu z rogów 1, 8, 41 i 48."""
    src = np.array([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], np.float32)
    return cv2.getPerspectiveTransform(src, np.asarray(seeds, np.float32))


def apply_h(H, pts):
    pts = np.asarray(pts, np.float64)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


class Line:
    """Krzywa v = poly(u) w lokalnym układzie (początek o, kierunek d, normalna n)."""

    def __init__(self, pts):
        pts = np.asarray(pts, np.float64)
        self.o = pts.mean(axis=0)
        d = pts[-1] - pts[0]
        self.d = d / np.linalg.norm(d)
        self.n = np.array([-self.d[1], self.d[0]])
        u, v = self.local(pts)
        self.coef = np.polyfit(u, v, min(2, len(pts) - 1))
        self.shift = 0.0       # połowa odstępu między pasmami dwóch polaryzacji
        self.resid = np.nan
        self.count = 0

    def local(self, pts):
        q = np.asarray(pts, np.float64) - self.o
        return q @ self.d, q @ self.n

    def v(self, u):
        return np.polyval(self.coef, u)

    def dv(self, u):
        return np.polyval(np.polyder(self.coef), u)

    def point(self, u):
        u = np.asarray(u, np.float64)
        return self.o + u[..., None] * self.d + self.v(u)[..., None] * self.n


def intersect(a, b, x0, iters=30):
    """Przecięcie dwóch krzywych metodą Newtona, start w x0."""
    x = np.asarray(x0, np.float64).copy()
    for _ in range(iters):
        ua = (x - a.o) @ a.d
        ub = (x - b.o) @ b.d
        r = np.array([(x - a.o) @ a.n - a.v(ua), (x - b.o) @ b.n - b.v(ub)])
        J = np.array([a.n - a.dv(ua) * a.d, b.n - b.dv(ub) * b.d])
        step = np.linalg.solve(J, -r)
        x += step
        if np.abs(step).max() < 1e-7:
            break
    return x


def _fit_line(line, pts, pol, u_range, crossings, band, excl, degree):
    """Odporne dopasowanie v = poly(u) + polaryzacja * (s0 + s1 u) do zdarzeń przy linii."""
    u, v = line.local(pts)
    v_pred = line.v(u) + pol * line.shift
    sel = (u > u_range[0]) & (u < u_range[1]) & (np.abs(v - v_pred) < band)
    # przy przecięciach leżą też zdarzenia z linii prostopadłej, więc je pomijam
    if crossings is not None and len(crossings):
        sel &= np.abs(u[:, None] - crossings[None, :]).min(axis=1) >= excl
    u, v, p = u[sel], v[sel], pol[sel].astype(np.float64)
    if len(u) < 30:
        return False
    scale = max(np.abs(u).max(), 1.0)          # żeby macierz nie była źle uwarunkowana
    t = u / scale
    cols = [t ** k for k in range(degree, -1, -1)]
    two_pol = (p > 0).sum() > 20 and (p < 0).sum() > 20
    if two_pol:
        cols += [p, p * t]
    A = np.stack(cols, axis=1)
    w = np.ones_like(u)
    for _ in range(6):
        sw = np.sqrt(w)
        x, *_ = np.linalg.lstsq(A * sw[:, None], v * sw, rcond=None)
        r = v - A @ x
        s = 1.4826 * np.median(np.abs(r[w > 0])) + 1e-6
        z = np.clip(r / (4.0 * s), -1, 1)
        w = (1 - z ** 2) ** 2                   # wagi Tukeya (odrzucanie szumu)
    line.coef = x[:degree + 1] / scale ** np.arange(degree, -1, -1)
    line.shift = float(x[degree + 1]) if two_pol else 0.0
    line.resid = float(np.sqrt(np.average(r ** 2, weights=w)))
    line.count = int((w > 0).sum())
    return True


def _lines_ok(lines, corners_along):
    """Sąsiednie linie jednej rodziny nie mogą się przecinać na planszy."""
    for a, b, pa in zip(lines[:-1], lines[1:], corners_along[:-1]):
        ua, _ = a.local(pa)
        pts = a.point(np.linspace(ua.min(), ua.max(), 50))
        ub, vb = b.local(pts)
        side = vb - b.v(ub)
        if np.any(np.sign(side) != np.sign(np.median(side))):
            return False
    return True


def refine_corners(img, seeds, nx=NX, ny=NY, degree=3, return_info=False, use_polarity=True):
    """48 rogów z dokładnością subpikselową (kolejność jak w CSV) z 4 przybliżonych rogów.

    seeds: rogi 1, 8, 41, 48 (początek i koniec pierwszego wiersza, potem ostatniego).
    use_polarity=False: bez składnika przesunięcia polaryzacji (do porównania).
    """
    ev, pol = event_map(img)
    ys, xs = np.nonzero(ev)
    pts = np.c_[xs, ys].astype(np.float64)
    pol = pol[ys, xs].astype(np.float64)
    if not use_polarity:
        pol[:] = 1.0

    H = seeds_homography(seeds, nx, ny)
    corners = apply_h(H, board_points(nx, ny)).reshape(ny, nx, 2)

    # Linie wewnętrzne biegną od krawędzi do krawędzi planszy, czyli jedno pole
    # dalej niż skrajne rogi. Na początku wyznacza je homografia.
    t_row = np.linspace(-1, nx, 4 * (nx + 1) + 1)
    t_col = np.linspace(-1, ny, 4 * (ny + 1) + 1)
    rows = [Line(apply_h(H, np.c_[t_row, np.full_like(t_row, j)])) for j in range(ny)]
    cols = [Line(apply_h(H, np.c_[np.full_like(t_col, i), t_col])) for i in range(nx)]

    # (szerokość pasma jako część boku pola, stopień wielomianu)
    schedule = [(0.35, 1), (0.28, 2), (0.22, degree), (0.18, degree), (0.16, degree)]
    ok = True
    for band_frac, deg in schedule:
        ok = True
        for family, along in ((rows, [corners[j] for j in range(ny)]),
                              (cols, [corners[:, i] for i in range(nx)])):
            for line, c in zip(family, along):
                sq = np.median(np.linalg.norm(np.diff(c, axis=0), axis=1))   # bok pola w px
                u_c, _ = line.local(c)
                u_range = (u_c.min() - 0.85 * sq, u_c.max() + 0.85 * sq)
                ok &= _fit_line(line, pts, pol, u_range, u_c, band_frac * sq,
                                max(3.0, 0.2 * sq), deg)
        for j in range(ny):
            for i in range(nx):
                corners[j, i] = intersect(rows[j], cols[i], corners[j, i])

    ok &= _lines_ok(rows, [corners[j] for j in range(ny)])
    ok &= _lines_ok(cols, [corners[:, i] for i in range(nx)])
    corners = corners.reshape(-1, 2)
    if not return_info:
        return corners
    info = {
        "ok": bool(ok),
        "row_resid": [l.resid for l in rows],
        "col_resid": [l.resid for l in cols],
        "row_count": [l.count for l in rows],
        "col_count": [l.count for l in cols],
        "row_shift": [l.shift for l in rows],
        "col_shift": [l.shift for l in cols],
        "rows": rows,
        "cols": cols,
    }
    return corners, info


# ----------------------------------------------------------------------------
# Przybliżone rogi z pól planszy (bez klikania)
# ----------------------------------------------------------------------------

def detect_cells(ev, min_area=40, max_area=6000):
    """Pola planszy jako zwarte, zamknięte obszary bez zdarzeń."""
    ev_d = cv2.dilate((ev > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    free = (ev_d == 0).astype(np.uint8)
    n, _, stats, cent = cv2.connectedComponentsWithStats(free, connectivity=4)
    keep = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if not (min_area <= a <= max_area):
            continue
        if a / float(w * h) < 0.45 or max(w, h) > 3 * min(w, h):
            continue
        keep.append(k)
    return cent[keep].astype(np.float64), stats[keep, cv2.CC_STAT_AREA].astype(np.float64)


def _lattice(cent, area):
    """Całkowite współrzędne pól w siatce (przeszukiwanie wszerz od najlepszego pola)."""
    n = len(cent)
    if n < 20:
        return None
    d = np.linalg.norm(cent[:, None] - cent[None], axis=2)
    np.fill_diagonal(d, np.inf)
    s = np.sqrt(area) * 1.2  # spodziewany odstęp między środkami pól
    ratio = area[:, None] / area[None]
    similar = (d < 1.6 * s[:, None]) & (ratio > 0.4) & (ratio < 2.5)
    start = int(np.argmax(similar.sum(1)))

    def basis(i):
        nb = np.argsort(d[i])[:8]
        nb = [j for j in nb if d[i, j] < 1.3 * s[i] and similar[i, j]]
        if len(nb) < 2:
            return None
        v = cent[nb] - cent[i]
        e1 = v[0]
        cosang = np.abs(v @ e1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(e1))
        e2 = v[int(np.argmin(cosang))]
        if abs(e1 @ e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)) > 0.6:
            return None
        return e1, e2

    b0 = basis(start)
    if b0 is None:
        return None
    coords = {start: (0, 0)}
    bases = {start: b0}
    queue = [start]
    taken = {(0, 0)}
    while queue:
        i = queue.pop(0)
        e1, e2 = bases[i]
        a, b = coords[i]
        for da, db, step in ((1, 0, e1), (-1, 0, -e1), (0, 1, e2), (0, -1, -e2)):
            if (a + da, b + db) in taken:
                continue
            p = cent[i] + step
            dist = np.linalg.norm(cent - p, axis=1)
            j = int(np.argmin(dist))
            if j in coords or dist[j] > 0.3 * np.linalg.norm(step) or not similar[i, j]:
                continue
            coords[j] = (a + da, b + db)
            taken.add((a + da, b + db))
            v = cent[j] - cent[i]
            # zmierzony krok staje się lokalną bazą (fisheye wygina siatkę)
            bases[j] = (v * da, e2) if da else (e1, v * db)
            queue.append(j)
    return coords


def order_is_right_handed(corners, nx=NX, ny=NY):
    """True, jeśli (kierunek wiersza) x (kierunek kolumny) > 0 we współrzędnych obrazu.

    calibrate_event.py zakłada prawoskrętny układ planszy (x wzdłuż wiersza, y do
    następnego wiersza). To sprawdzenie zapewnia spójną numerację na widocznej
    stronie planszy także przy oznaczaniu ręcznym.
    """
    c = np.asarray(corners).reshape(ny, nx, 2)
    a = c[0, -1] - c[0, 0]
    b = c[-1, 0] - c[0, 0]
    return a[0] * b[1] - a[1] * b[0] > 0


def auto_seeds(img, nx=NX, ny=NY):
    """Rogi 1, 8, 41, 48 wyznaczone z pól planszy albo None.

    Wielomian 3. stopnia ze współrzędnych pól w siatce do obrazu liczę w punktach
    między polami, czyli w rogach wewnętrznych. Działa tylko wtedy, gdy znaleziono
    pola w pełnym zakresie 9 x 7.
    """
    ev, _ = event_map(img)
    cent, area = detect_cells(ev)
    coords = _lattice(cent, area)
    if coords is None or len(coords) < 30:
        return None
    idx = np.array(list(coords.keys()))
    ab = np.array([coords[k] for k in idx], np.float64)
    amin, bmin = ab.min(0)
    amax, bmax = ab.max(0)
    na, nb = int(amax - amin + 1), int(bmax - bmin + 1)
    if sorted((na, nb)) != sorted((nx + 1, ny + 1)):
        return None
    ab -= [amin, bmin]

    def design(q):
        a, b = q[:, 0], q[:, 1]
        return np.stack([np.ones_like(a), a, b, a * a, a * b, b * b,
                         a ** 3, a * a * b, a * b * b, b ** 3], 1)

    coef, *_ = np.linalg.lstsq(design(ab), cent[idx], rcond=None)
    u_axis = np.arange(nx) + 0.5   # wzdłuż wiersza (nx rogów)
    v_axis = np.arange(ny) + 0.5
    if na == nx + 1:
        grid = np.array([[u, v] for v in v_axis for u in u_axis])
    else:
        grid = np.array([[v, u] for v in v_axis for u in u_axis])
    pts = (design(grid) @ coef).reshape(ny, nx, 2)
    options = [c for c in (pts, pts[::-1, ::-1], pts[::-1, :], pts[:, ::-1])
               if order_is_right_handed(c.reshape(-1, 2), nx, ny)]
    # róg 1 w lewym górnym rogu planszy poziomej albo w prawym górnym pionowej
    best = max(options, key=lambda c: (c[-1, 0] - c[0, 0])[1] - (c[-1, 0] - c[0, 0])[0])
    return np.array([best[0, 0], best[0, -1], best[-1, 0], best[-1, -1]])


def draw_corners(img, corners, nx=NX, ny=NY, color=(0, 0, 255), seeds=None):
    """Rogi z numerami 1, 8, 41, 48 i wiersze jako łamane."""
    out = img.copy()
    c = np.asarray(corners).reshape(-1, 2)
    k = 16
    for r in range(ny):
        row = np.round(c[r * nx:(r + 1) * nx] * k).astype(np.int32)
        cv2.polylines(out, [row.reshape(-1, 1, 2)], False, (0, 255, 0), 1, cv2.LINE_AA, 4)
    for idx, p in enumerate(c):
        cv2.circle(out, tuple(np.round(p * k).astype(int)), 2 * k, color, -1, cv2.LINE_AA, 4)
        if idx in (0, nx - 1, nx * (ny - 1), nx * ny - 1):
            cv2.putText(out, str(idx + 1), (int(p[0]) + 5, int(p[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    if seeds is not None:
        for p in np.asarray(seeds):
            cv2.drawMarker(out, tuple(np.round(p).astype(int)), (255, 0, 255),
                           cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
    return out
