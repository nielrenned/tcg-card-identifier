import cv2 as cv
import numpy as np
from imagehash import phash, dhash, whash, colorhash
from PIL import Image
import json
from pathlib import Path
from collections import defaultdict


# --- Detection tuning ---------------------------------------------------
BLUR_KERNEL = 5       # Gaussian blur before edge detection; kills artwork noise
CANNY_LOW = 20        # Lower = more edges survive (use for low-contrast backgrounds)
CANNY_HIGH = 80
CLOSE_KERNEL = 9      # Bridges gaps in the card border so it forms a closed loop
MIN_AREA_FRAC = 0.01  # Ignore anything smaller than 1% of the frame
MAX_AREA_FRAC = 0.85  # Reject frame-sized blobs (clutter welded into one region)
FILL_RATIO = 0.75     # Contour must actually fill the quad it approximates
CARD_ASPECT = 2.5 / 3.5
ASPECT_TOL = 0.1      # Perspective skew allowance around the ideal ratio


def card_mask(frame):
    """Binary mask where card *borders* are white.

    Edges plus a morphological close, rather than a threshold: a card's interior
    artwork has more local contrast than its outline, so any thresholding scheme
    shatters the card into its own illustration. Edge detection ignores absolute
    brightness, and closing welds the border into one connected loop.
    """
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    edges = cv.Canny(blur, CANNY_LOW, CANNY_HIGH)

    kernel = cv.getStructuringElement(cv.MORPH_RECT, (CLOSE_KERNEL, CLOSE_KERNEL))
    return cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)


def quad_from_contour(contour):
    """Reduce a contour to its 4 best-fitting corners."""
    length = cv.arcLength(contour, True)

    # Cards have rounded corners and cameras have noise, so no single epsilon
    # works everywhere. Sweep from tight to loose and take the first 4-gon.
    for eps in (0.01, 0.02, 0.03, 0.04, 0.05):
        approx = cv.approxPolyDP(contour, eps * length, True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            return approx

    # Fall back to the rotated bounding box. Correct for a flat card at any
    # angle; only wrong under strong perspective, where it slightly overshoots.
    box = cv.boxPoints(cv.minAreaRect(contour))
    return np.int32(box).reshape(4, 1, 2)


def aspect_ok(quad):
    pts = order_points(quad)
    top = np.linalg.norm(pts[1] - pts[0])
    bottom = np.linalg.norm(pts[2] - pts[3])
    left = np.linalg.norm(pts[3] - pts[0])
    right = np.linalg.norm(pts[2] - pts[1])

    width = (top + bottom) / 2
    height = (left + right) / 2
    if width == 0 or height == 0:
        return False

    # Orientation-agnostic: a sideways card still has a card's proportions.
    ratio = min(width, height) / max(width, height)
    return abs(ratio - CARD_ASPECT) < ASPECT_TOL


def suppress_nested(cards):
    """Keep the largest quad in any nested group.

    The edge mask outlines both sides of the card border and the inner artwork
    frame, so one card yields several concentric quads. Largest-first with
    centre-containment suppression keeps the true outline and still allows
    genuinely separate cards side by side.
    """
    cards = sorted(cards, key=cv.contourArea, reverse=True)
    kept = []
    for quad in cards:
        centre = tuple(np.float32(quad).reshape(4, 2).mean(axis=0))
        if any(cv.pointPolygonTest(k, centre, False) >= 0 for k in kept):
            continue
        kept.append(quad)
    return kept


def find_cards(frame, debug=False):
    mask = card_mask(frame)

    # RETR_LIST, not RETR_EXTERNAL: on a cluttered surface the closing step can
    # weld background texture to the card, and RETR_EXTERNAL would then return
    # only the merged blob, discarding the card's own contour as a child.
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)

    frame_area = frame.shape[0] * frame.shape[1]
    min_area = MIN_AREA_FRAC * frame_area
    max_area = MAX_AREA_FRAC * frame_area
    cards = []
    rejected = []

    for contour in contours:
        area = cv.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        quad = quad_from_contour(contour)
        quad_area = cv.contourArea(quad)

        # A card is a solid rectangle: its contour should nearly fill its own
        # corner box. Filters out L-shapes and merged edge clutter.
        if not min_area <= quad_area <= max_area or area / quad_area < FILL_RATIO:
            rejected.append(contour)
            continue

        if not aspect_ok(quad):
            rejected.append(contour)
            continue

        cards.append(quad)

    cards = suppress_nested(cards)

    if debug:
        return cards, mask, rejected
    return cards


# --- Temporal stabilisation ---------------------------------------------
MIN_MATCH_IOU = 0.3    # Overlap at which a detection is confidently the same card
MATCH_DIST_FRAC = 0.1  # Fallback for fast movement: max centre travel between
                       # frames, as a fraction of the frame diagonal
CONFIRM_FRAMES = 3     # Sightings before a card is drawn (kills one-frame flickers)
FORGET_FRAMES = 5      # Misses tolerated before a card is dropped (rides out dropouts)

# Adaptive smoothing. A fixed weight has to choose between a steady box when the
# card is still and a responsive one when it moves; scaling the weight by how far
# the card actually moved gets both. Distances are fractions of the frame
# diagonal so the behaviour is resolution-independent.
NOISE_MOVE_FRAC = 0.0015  # At or below this, movement is treated as pure noise
REAL_MOVE_FRAC = 0.010    # At or above this, movement is treated as real motion
SMOOTHING_MIN = 0.15      # Weight applied to a noise-sized observation
SMOOTHING_MAX = 0.80      # Weight applied to a clearly-moving card


def adaptive_smoothing(displacement, diag):
    """Blend weight for an observation that moved `displacement` px."""
    lo = NOISE_MOVE_FRAC * diag
    hi = REAL_MOVE_FRAC * diag
    if displacement <= lo:
        return SMOOTHING_MIN
    if displacement >= hi:
        return SMOOTHING_MAX
    t = (displacement - lo) / (hi - lo)
    return SMOOTHING_MIN + t * (SMOOTHING_MAX - SMOOTHING_MIN)


def align_corners(reference, corners):
    """Rotate `corners` to the cyclic order that best matches `reference`.

    order_points classifies by coordinate sums, which flips as a card nears 45
    degrees. Smoothing mismatched corners would drag them across the card, so
    pick the rotation minimising total displacement before averaging.
    """
    best, best_cost = corners, np.inf
    for shift in range(4):
        rolled = np.roll(corners, shift, axis=0)
        cost = np.linalg.norm(rolled - reference, axis=1).sum()
        if cost < best_cost:
            best, best_cost = rolled, cost
    return best


def quad_iou(a, b, shape):
    """Overlap between two quads, 0 to 1.

    Rasterised rather than computed analytically: the quads are convex but not
    axis-aligned, and filling two small masks is both simpler and fast enough.
    Only the union of their bounding boxes is rasterised, not the whole frame.
    """
    pts_a = np.int32(a).reshape(4, 2)
    pts_b = np.int32(b).reshape(4, 2)

    x0 = max(0, min(pts_a[:, 0].min(), pts_b[:, 0].min()))
    y0 = max(0, min(pts_a[:, 1].min(), pts_b[:, 1].min()))
    x1 = min(shape[1], max(pts_a[:, 0].max(), pts_b[:, 0].max()) + 1)
    y1 = min(shape[0], max(pts_a[:, 1].max(), pts_b[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0

    size = (int(y1 - y0), int(x1 - x0))
    mask_a = np.zeros(size, np.uint8)
    mask_b = np.zeros(size, np.uint8)
    cv.fillConvexPoly(mask_a, pts_a - [x0, y0], 1)
    cv.fillConvexPoly(mask_b, pts_b - [x0, y0], 1)

    union = np.count_nonzero(mask_a | mask_b)
    return np.count_nonzero(mask_a & mask_b) / union if union else 0.0


class CardTracker:
    """Smooths detections over time so boxes stop twitching.

    Per-frame edge detection is inherently noisy: sensor grain pushes gradients
    back and forth across the Canny threshold, so corners jitter and cards blink
    in and out. Associating detections across frames and averaging corner
    positions turns that into a steady box, and requiring several sightings
    before display suppresses one-frame false positives.
    """

    def __init__(self, smoothing=None, confirm=CONFIRM_FRAMES,
                 forget=FORGET_FRAMES):
        # smoothing=None uses the adaptive weight; a float pins it (for testing)
        self.smoothing = smoothing
        self.confirm = confirm
        self.forget = forget
        self.tracks = []
        self._next_id = 0

    def _score(self, track, observation, shape, diag):
        """Association score, higher is better; None if the pair is implausible.

        Overlap is the primary cue: two card quads either cover the same patch
        of frame or they do not, which separates neighbouring cards far more
        sharply than centre distance can. Distance only breaks ties for cards
        moving fast enough that consecutive frames no longer overlap.
        """
        iou = quad_iou(track['corners'], observation, shape)
        if iou >= MIN_MATCH_IOU:
            return 1.0 + iou

        distance = np.linalg.norm(observation.mean(axis=0)
                                  - track['corners'].mean(axis=0))
        if distance <= MATCH_DIST_FRAC * diag:
            return 1.0 - distance / (MATCH_DIST_FRAC * diag)
        return None

    def update(self, frame, quads):
        diag = np.hypot(frame.shape[0], frame.shape[1])
        shape = frame.shape
        observations = [order_points(q) for q in quads]

        # Score every track/detection pair, then assign best-first across the
        # whole matrix. Taking each track's favourite in list order instead lets
        # an early track steal the detection that belongs to a later one, which
        # swaps two adjacent cards' identities.
        candidates = []
        for t, track in enumerate(self.tracks):
            for o, observation in enumerate(observations):
                score = self._score(track, observation, shape, diag)
                if score is not None:
                    candidates.append((score, t, o))
        candidates.sort(reverse=True)

        matched_tracks = {}
        used_observations = set()
        for score, t, o in candidates:
            if t in matched_tracks or o in used_observations:
                continue
            matched_tracks[t] = o
            used_observations.add(o)

        for t, track in enumerate(self.tracks):
            if t not in matched_tracks:
                track['misses'] += 1
                continue

            observed = align_corners(track['corners'],
                                     observations[matched_tracks[t]])

            displacement = np.linalg.norm(observed - track['corners'], axis=1).mean()
            a = (self.smoothing if self.smoothing is not None
                 else adaptive_smoothing(displacement, diag))

            track['corners'] = (1 - a) * track['corners'] + a * observed
            track['hits'] += 1
            track['misses'] = 0

        for o in range(len(observations)):
            if o in used_observations:
                continue
            self.tracks.append({'id': self._next_id, 'corners': observations[o],
                                'hits': 1, 'misses': 0})
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t['misses'] <= self.forget]

    @property
    def confirmed(self):
        """(track_id, quad) for each confirmed card.

        The id is stable for as long as the card stays in view, so an identity
        only has to be looked up once per card rather than once per frame.
        """
        return [(t['id'], np.int32(t['corners']).reshape(4, 1, 2))
                for t in self.tracks if t['hits'] >= self.confirm]

    @property
    def cards(self):
        """Confirmed, smoothed quads in the same format find_cards returns."""
        return [quad for _, quad in self.confirmed]


# --- Binder layout -------------------------------------------------------
PAGE_ROWS, PAGE_COLS = 3, 3
PAGE_SLOTS = PAGE_ROWS * PAGE_COLS   # 9 cards to a page
BINDER_PAGES = 40                    # 40 pages -> 360 cards to a binder
BINDER_SLOTS = BINDER_PAGES * PAGE_SLOTS


def binder_position(number):
    """Where a Pokedex number is filed: (binder, page, row, col).

    Binder and page are 1-based; row and col are 0-based from the top left.
    Dex numbers start at 1, so shift to 0-based before dividing -- otherwise
    every card lands one pocket late and #1 leaves the first slot empty.
    """
    binder, within = divmod(number - 1, BINDER_SLOTS)
    page, slot = divmod(within, PAGE_SLOTS)
    return binder + 1, page + 1, slot // PAGE_COLS, slot % PAGE_COLS


def spread_pages(page):
    """The (left, right) pages visible when the binder is open at `page`.

    Bound like a book: the first and last pages sit alone against the cover,
    and everything between faces its neighbour with the even page on the left.
    Either side may be None where a single page is showing.
    """
    if page <= 1:
        return None, 1
    if page >= BINDER_PAGES:
        return BINDER_PAGES, None
    return (page, page + 1) if page % 2 == 0 else (page - 1, page)


def draw_binder_spread(canvas, x, y, width, height, page, row, col,
                       fg=(255, 255, 255), dim=(110, 110, 110)):
    """Sketch the open binder spread, filling in the card's slot.

    Deliberately plain: an outlined 3x3 grid per visible page, with the target
    pocket filled solid, so the shape reads at a glance once it is warped down
    onto the card.
    """
    left_page, right_page = spread_pages(page)

    gap = max(2, width // 20)
    page_w = (width - gap) // 2

    for side, page_number in enumerate((left_page, right_page)):
        if page_number is None:
            continue

        px = x + side * (page_w + gap)
        cv.rectangle(canvas, (px, y), (px + page_w, y + height), dim, 1)

        cell_w = page_w / PAGE_COLS
        cell_h = height / PAGE_ROWS
        for r in range(PAGE_ROWS):
            for c in range(PAGE_COLS):
                x0 = int(px + c * cell_w) + 1
                y0 = int(y + r * cell_h) + 1
                x1 = int(px + (c + 1) * cell_w) - 1
                y1 = int(y + (r + 1) * cell_h) - 1
                target = page_number == page and r == row and c == col
                cv.rectangle(canvas, (x0, y0), (x1, y1), fg,
                             -1 if target else 1)


_FONT = cv.FONT_HERSHEY_SIMPLEX


def _fit_scale(text, width, font=_FONT, start=1.5, thickness=2):
    """Largest font scale at which `text` fits in `width` pixels."""
    scale = start
    while scale > 0.3:
        (tw, _), _ = cv.getTextSize(text, font, scale, thickness)
        if tw <= width:
            break
        scale -= 0.05
    return scale


def _fit_pair(left, right, width, gap=18, start=0.85, thickness=2):
    """Largest font scale at which both strings fit side by side."""
    scale = start
    while scale > 0.3:
        (lw, _), _ = cv.getTextSize(left, _FONT, scale, thickness)
        (rw, _), _ = cv.getTextSize(right, _FONT, scale, thickness)
        if lw + rw + gap <= width:
            break
        scale -= 0.05
    return scale


def draw_label_on_card(frame, quad, title, subtitle='', binder='',
                       position=None, height_frac=0.28, alpha=0.9):
    """Paint a label banner across the bottom of the card, in the card's plane.

    The banner is rendered flat and then warped onto the card's own quad, so it
    tilts and skews with the card instead of floating in screen space.
    `position` is (page, row, col); when given, the binder spread is sketched
    alongside the text.
    """
    tl, tr, br, bl = order_points(quad)
    dst = np.float32([bl + (tl - bl) * height_frac,
                      br + (tr - br) * height_frac,
                      br, bl])

    W, H = 300, 132
    strip = np.full((H, W, 3), 15, np.uint8)

    pad = 12
    inner = W - 2 * pad
    dex_text = f"#{subtitle}" if subtitle else ''
    has_detail = bool(dex_text or binder)

    # The spread diagram takes the right-hand end of the detail row
    spread_w = 126 if position else 0
    spread_h = 58

    scale = _fit_scale(title, inner, start=1.1)
    (tw, th), _ = cv.getTextSize(title, _FONT, scale, 2)
    # Centre the name vertically when it is the only thing to show
    title_y = pad + th if has_detail else (H + th) // 2
    cv.putText(strip, title, ((W - tw) // 2, title_y), _FONT, scale,
               (255, 255, 255), 2, cv.LINE_AA)

    if has_detail:
        text_w = inner - spread_w - (pad if position else 0)
        detail_scale = _fit_pair(dex_text, binder, text_w, gap=10)

        # Dex number over binder location, stacked to the left of the diagram
        baseline = H - pad
        if binder:
            cv.putText(strip, binder, (pad, baseline), _FONT, detail_scale,
                       (150, 255, 170), 2, cv.LINE_AA)
        if dex_text:
            (_, dh), _ = cv.getTextSize(dex_text, _FONT, detail_scale, 2)
            dex_y = baseline - dh - 8 if binder else baseline
            cv.putText(strip, dex_text, (pad, dex_y), _FONT, detail_scale,
                       (120, 230, 255), 2, cv.LINE_AA)

        if position:
            page, row, col = position
            draw_binder_spread(strip, W - pad - spread_w,
                               H - pad - spread_h, spread_w, spread_h,
                               page, row, col)

    src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv.getPerspectiveTransform(src, dst)

    size = (frame.shape[1], frame.shape[0])
    warped = cv.warpPerspective(strip, M, size)
    mask = cv.warpPerspective(np.full((H, W), 255, np.uint8), M, size)

    weight = (mask.astype(np.float32) / 255.0 * alpha)[:, :, None]
    blended = frame.astype(np.float32) * (1 - weight) + warped.astype(np.float32) * weight
    return blended.astype(np.uint8)


def draw_cards_on_frame(frame, cards, rejected=()):
    overlay = frame.copy()

    for contour in rejected:
        cv.drawContours(overlay, [contour], -1, (0, 0, 255), 1)

    for box in cards:
        cv.drawContours(overlay, [box], -1, (0, 255, 0), 2)
        for x, y in box.reshape(4, 2):
            cv.circle(overlay, (int(x), int(y)), 5, (255, 0, 0), -1)

    cv.putText(overlay, f"{len(cards)} card(s) detected", (10, 30),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv.putText(overlay, "[D] Mask  [Q] Quit", (10, 55),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return overlay


def order_points(pts):
    # Order: top-left, top-right, bottom-right, bottom-left
    rect = np.zeros((4, 2), dtype="float32")
    pts = pts.reshape(4, 2).astype("float32")
    
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    
    return rect


def extract_card(frame, box):
    pts = order_points(box)
    
    # Pokemon card aspect ratio: 2.5 x 3.5 inches
    width = 250
    height = 350
    
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")
    
    M = cv.getPerspectiveTransform(pts, dst)
    warped = cv.warpPerspective(frame, M, (width, height))
    
    return warped


_r = (1 << np.arange(64, dtype=np.uint64))[:,None]
def card_distance(a, b):
    return np.count_nonzero((np.bitwise_xor(a,b) & _r) != 0)


# Popcount via byte lookup: XOR the hashes, view the result as bytes, and sum
# each byte's precomputed bit count. Lets the whole database be compared at once.
_POPCOUNT = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint16)


def build_hash_index(all_hashes):
    """Pack the hash dictionary into one array for whole-database comparison.

    Matching in a Python loop costs ~260 ms per card, which would stall the live
    feed every time a card appears. One contiguous array makes it a few ms.
    """
    names = list(all_hashes)
    table = np.array([all_hashes[n] for n in names], dtype=np.uint64)
    return names, table


def hash_image(cv_img):
    img = Image.fromarray(cv.cvtColor(cv_img, cv.COLOR_BGR2RGB))
    return np.array([
        int(str(phash(img)), base=16),
        int(str(dhash(img)), base=16),
        int(str(whash(img)), base=16),
        int(str(colorhash(img)), base=16),
    ], dtype=np.uint64)


def find_match(index, cv_img):
    """Nearest card in the database. `index` comes from build_hash_index."""
    names, table = index
    diff = np.bitwise_xor(table, hash_image(cv_img))
    distances = _POPCOUNT[diff.view(np.uint8)].sum(axis=1)
    best = int(distances.argmin())
    return names[best], int(distances[best])


def draw_match_on_frame(frame, matching_card, box):
    pts = order_points(box)    
    matching_card = cv.resize(matching_card, (250, 350))
    
    # Source points (corners of the matching card image)
    src = np.array([
        [0, 0],
        [249, 0],
        [249, 349],
        [0, 349]
    ], dtype="float32")
    
    # Destination points (where the card is in the frame)
    M = cv.getPerspectiveTransform(src, pts)
    warped = cv.warpPerspective(matching_card, M, (frame.shape[1], frame.shape[0]))
    
    # Create a mask for blending
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv.fillConvexPoly(mask, np.int32(pts), 255)
    
    mask_inv = cv.bitwise_not(mask)
    frame_bg = cv.bitwise_and(frame, frame, mask=mask_inv)
    card_fg = cv.bitwise_and(warped, warped, mask=mask)
    
    return cv.add(frame_bg, card_fg)


def load_collection(path='collection.json'):
    if Path(path).exists():
        with open(path, 'r') as f:
            return defaultdict(int, json.load(f))
    return defaultdict(int)


def save_collection(collection, path='collection.json'):
    with open(path, 'w') as f:
        json.dump(dict(collection), f, indent=2)


# --- Card database -------------------------------------------------------
CARD_INFO_FILE = 'card_info.json'


def load_card_info(path=CARD_INFO_FILE):
    """Card names, sets, dex numbers and species, built by download_cards.py."""
    if not Path(path).exists():
        print(f"{path} not found - run: python download_cards.py --skip-images")
        return {}
    with open(path, 'r') as f:
        return json.load(f)


def identify_card(card_id, card_info):
    """Identity for a matched card id, straight from the local database."""
    entry = card_info.get(card_id, {})
    species = entry.get('species') or []
    return {
        'card_id': card_id,
        'name': entry.get('name', card_id),
        'set': entry.get('set', 'Unknown'),
        'dex_ids': entry.get('dex') or [],
        # Trainers and Energy have no dex number; the printed name is all there is
        'species': ' & '.join(species) if species else None,
    }


REIDENTIFY_EVERY = 15   # Frames between re-checks of an already-labelled card
VOTE_HISTORY = 9        # Recent votes kept per track; the winner is displayed


class TrackIdentities:
    """Decides what each tracked card is, by repeated vote.

    Identifying once and keeping the answer means a single bad frame -- glare, a
    hand across the card, motion blur -- mislabels the card for as long as it
    stays in view. Re-checking periodically and displaying the most common
    recent answer lets a wrong first impression be outvoted, and lets a label
    recover if two cards ever get swapped between tracks.

    Identification is one vectorised hash comparison plus a dictionary lookup,
    so it is cheap enough to repeat; the interval keeps it off most frames.
    """

    def __init__(self, index, card_info, interval=REIDENTIFY_EVERY,
                 history=VOTE_HISTORY):
        self.index = index
        self.card_info = card_info
        self.interval = interval
        self.history = history
        self.votes = {}      # track id -> [(card_id, distance), ...]
        self.results = {}    # track id -> winning identity
        self._age = {}       # track id -> frames since last vote

    def identify(self, track_id, card_image):
        age = self._age.get(track_id)
        if age is not None and age < self.interval:
            self._age[track_id] = age + 1
            return self.results[track_id]

        card_id, distance = find_match(self.index, card_image)

        votes = self.votes.setdefault(track_id, [])
        votes.append((card_id, distance))
        del votes[:-self.history]
        self._age[track_id] = 0

        # Weight each vote by match quality so a blurred frame that lands on the
        # wrong card cannot outvote clean reads of the right one.
        scores = defaultdict(float)
        for candidate, dist in votes:
            scores[candidate] += 1.0 / (1.0 + dist)
        winner = max(scores, key=scores.get)

        info = identify_card(winner, self.card_info)
        info['distance'] = min(d for c, d in votes if c == winner)
        info['votes'] = sum(1 for c, _ in votes if c == winner)
        info['polls'] = len(votes)
        self.results[track_id] = info
        return info

    def get(self, track_id):
        return self.results.get(track_id)

    def forget(self, live_ids):
        """Drop identities for cards that have left the frame."""
        for track_id in [k for k in self.results if k not in live_ids]:
            del self.results[track_id]
            self.votes.pop(track_id, None)
            self._age.pop(track_id, None)


def label_for(info):
    """Overlay contents: (title, dex number, binder text, (page, row, col)).

    Position is None for anything without a dex number -- Trainers and Energy
    have no place in the binder ordering.
    """
    if info is None:
        return 'Identifying...', '', '', None
    if info.get('species'):
        number = info['dex_ids'][0]
        binder, page, row, col = binder_position(number)
        return (info['species'], str(number), f'B{binder} P{page}',
                (page, row, col))
    return info.get('name', '?'), '', '', None


def main():
    # Load hashes
    with open('card_hashes.json', 'r') as f:
        all_hashes = json.load(f)
    for card, hashes in all_hashes.items():
        all_hashes[card] = np.array(hashes, dtype=np.uint64)
    hash_index = build_hash_index(all_hashes)

    card_info = load_card_info()
    print(f"Card database: {len(card_info)} cards")

    # Setup camera
    camera = cv.VideoCapture(1)

    tracker = CardTracker()
    identifier = TrackIdentities(hash_index, card_info)
    show_mask = False

    while True:
        ret, frame = camera.read()
        if ret:
            cards, mask, rejected = find_cards(frame, debug=True)
            tracker.update(frame, cards)
            tracked = tracker.confirmed

            identifier.forget({track_id for track_id, _ in tracked})

            view = draw_cards_on_frame(frame, [q for _, q in tracked], rejected)
            for track_id, quad in tracked:
                # Identify from the smoothed corners: a steadier warp gives more
                # consistent perceptual hashes.
                info = identifier.identify(track_id, extract_card(frame, quad))
                title, subtitle, binder_info, position = label_for(info)
                view = draw_label_on_card(view, quad, title, subtitle,
                                          binder_info, position)

            cv.imshow('Card Scanner', view)
            if show_mask:
                cv.imshow('Edge Mask', mask)

        key = cv.waitKey(1) & 0xFF

        if key == ord('d'):
            show_mask = not show_mask
            if not show_mask:
                cv.destroyWindow('Edge Mask')

        elif key == ord('q'):
            break

    camera.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
