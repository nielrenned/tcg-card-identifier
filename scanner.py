import cv2 as cv
import numpy as np
from imagehash import phash, dhash, whash, colorhash
from PIL import Image
import json
from pathlib import Path
from collections import defaultdict
from tcgdexsdk import TCGdex


def find_cards(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blur = cv.medianBlur(gray, 7)
    thresh = cv.bitwise_not(cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 7, 2))

    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cards = []
    for contour in contours:
        area = cv.contourArea(contour)
        if area > 5000:
            length = cv.arcLength(contour, True)
            approx = cv.approxPolyDP(contour, 0.02 * length, True)
            if len(approx) == 4:
                cards.append(approx)
    
    return cards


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


def find_match(all_hashes, cv_img):
    img = Image.fromarray(cv.cvtColor(cv_img, cv.COLOR_BGR2RGB))
    img_hashes = np.array([
        int(str(phash(img)), base=16),
        int(str(dhash(img)), base=16),
        int(str(whash(img)), base=16),
        int(str(colorhash(img)), base=16),
    ], dtype=np.uint64)

    best_diff = 2 ** 64
    best_match = None
    for card_name, hashes in all_hashes.items():
        diff = card_distance(img_hashes, hashes)
        if diff < best_diff:
            best_diff = diff
            best_match = card_name
    return best_match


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


def get_card_info(card_id, dex):
    try:
        card = dex.card.getSync(card_id)
        info = {
            'name': card.name,
            'set': card.set.name if card.set else 'Unknown Set'
        }
    except Exception as e:
        print(f"Could not fetch info for {card_id}: {e}")
        info = {'name': card_id, 'set': 'Unknown'}
    
    return info


_SIZE = (250*3//4, 350*3//4)
def build_display(extracted_cards, matched_names, card_infos):
    if not extracted_cards:
        display = np.zeros((750, 500, 3), dtype=np.uint8)
        cv.putText(display, "No cards detected - [R] to retake", (50, 375),
                  cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return display
    
    columns = []
    
    for extracted, name in zip(extracted_cards, matched_names):
        match_img = cv.imread(f'card_images/{name}.jpg')
        match_img = cv.resize(match_img, _SIZE)
        
        # Stack extracted and match vertically
        pair = np.vstack([cv.resize(extracted, _SIZE), match_img])
        
        # Add space for text (50 pixels)
        text_area = np.zeros((50, _SIZE[0], 3), dtype=np.uint8)
        
        info = card_infos.get(name, {'name': name, 'set': 'Unknown'})
        cv.putText(text_area, info['name'][:25], (5, 20),
                  cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv.putText(text_area, info['set'][:30], (5, 40),
                  cv.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        column = np.vstack([pair, text_area])
        columns.append(column)
    
    display = np.hstack(columns)
    
    # Add instructions at top
    header = np.zeros((30, display.shape[1], 3), dtype=np.uint8)
    cv.putText(header, "[Y] Confirm all  [R] Retake  [Q] Quit", (10, 20),
              cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    display = np.vstack([header, display])
    
    return display


def main():
    # Load hashes
    with open('card_hashes.json', 'r') as f:
        all_hashes = json.load(f)
    for card, hashes in all_hashes.items():
        all_hashes[card] = np.array(hashes, dtype=np.uint64)
    
    # Load existing collection
    collection = load_collection()
    print(f"Loaded collection with {sum(collection.values())} total cards")

    dex = TCGdex("en")
    
    # Setup camera
    camera = cv.VideoCapture(2)
    
    extracted_cards = []
    matched_names = []
    card_infos = {}
    
    def capture_and_identify():
        nonlocal extracted_cards, matched_names, card_infos
        
        ret, frame = camera.read()
        if not ret:
            return None
        
        cards = find_cards(frame)
        extracted_cards = [extract_card(frame, box) for box in cards]
        matched_names = [find_match(all_hashes, card) for card in extracted_cards]

        card_infos = {}
        for name in matched_names:
            card_infos[name] = get_card_info(name, dex)
        
        return frame
    
    # Initial capture
    frame = capture_and_identify()
    
    while True:
        if extracted_cards:
            display = build_display(extracted_cards, matched_names, card_infos)
        else:
            display = np.zeros((700, 500, 3), dtype=np.uint8)
            cv.putText(display, "No cards detected - [R] to retake", (50, 350),
                      cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv.imshow('Card Scanner', display)
        _, frame = camera.read()
        cv.imshow('Raw Feed', frame)
        key = cv.waitKey(1) & 0xFF
        
        if key == ord('y') and matched_names:
            for name in matched_names:
                collection[name] += 1
            save_collection(collection)
            print(f"Added {len(matched_names)} cards. Total: {sum(collection.values())}")
            
            # Capture next batch
            frame = capture_and_identify()
        
        elif key == ord('r'):
            frame = capture_and_identify()
            print(f"Retaking... found {len(extracted_cards)} cards")
        
        elif key == ord('q'):
            break
    
    camera.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
