from PIL import Image
import os
from imagehash import phash, dhash, whash, colorhash
import cv2 as cv
import json
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

def process_card(filename):
    path = os.path.join('card_images', filename)
    cv_img = cv.resize(cv.imread(path), (250, 350))
    img = Image.fromarray(cv.cvtColor(cv_img, cv.COLOR_BGR2RGB))
    card_name = os.path.splitext(filename)[0]
    
    return card_name, [
        int(str(phash(img)), base=16),
        int(str(dhash(img)), base=16),
        int(str(whash(img)), base=16),
        int(str(colorhash(img)), base=16)
    ]

def main():
    filenames = os.listdir('card_images')
    
    with ProcessPoolExecutor(max_workers=8) as executor:
        results = list(tqdm(executor.map(process_card, filenames), total=len(filenames)))
    
    hashes = {name: h for name, h in results}
    
    with open('card_hashes.json', 'w') as f:
        json.dump(hashes, f)

if __name__ == "__main__":
    main()