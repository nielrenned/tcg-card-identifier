import asyncio
import aiohttp
import aiofiles
import os
from tcgdexsdk import TCGdex
from tcgdexsdk.enums import Quality

async def download_card(session, card, folder):
    try:
        image_url = card.get_image_url(Quality.HIGH, 'jpg')
        async with session.get(image_url) as response:
            if response.status == 200:
                data = await response.read()
                async with aiofiles.open(f'{folder}/{card.id}.jpg', 'wb') as f:
                    await f.write(data)
                print(f"Downloaded {card.id}")
            else:
                print(response.status)
    except Exception as e:
        print(f"Failed {card.id}: {e}")

async def main():
    os.makedirs('card_images', exist_ok=True)
    
    dex = TCGdex()
    all_sets = await dex.set.list()
    
    # Limit to 20 concurrent downloads
    semaphore = asyncio.Semaphore(20)
    
    async def limited_download(session, card, folder):
        async with semaphore:
            await download_card(session, card, folder)
    
    async with aiohttp.ClientSession() as session:
        all_cards = []
        for card_set in all_sets:
            print(f"Downloading {card_set.name} data")
            full_info = await card_set.get_full_set()
            all_cards.extend(full_info.cards)
        
        print(f"Downloading {len(all_cards)} cards...")
        
        tasks = [limited_download(session, card, 'card_images') for card in all_cards]
        await asyncio.gather(*tasks)

if __name__ == "__main__":
    asyncio.run(main())