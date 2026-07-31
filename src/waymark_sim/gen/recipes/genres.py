"""Shared genre vocabularies for kiosks and plaza buildings.

Pure data (no imports) so recipes can share it without coupling. English
names double as the rendered sign text; Japanese names feed the ja
instructions. Deliberately disjoint from mall.py's store GENRES so the
vocabularies stay distinct.
"""

# (key, en, ja)
KIOSK_GENRES = [
    ("kebab", "kebab stand", "ケバブスタンド"),
    ("coffee", "coffee stand", "コーヒースタンド"),
    ("ice_cream", "ice cream stand", "アイスクリームスタンド"),
    ("news", "newsstand", "新聞スタンド"),
    ("flowers", "flower stand", "花スタンド"),
    ("snacks", "snack stand", "軽食スタンド"),
]

BUILDING_GENRES = [
    ("hotel", "hotel", "ホテル"),
    ("bank", "bank", "銀行"),
    ("museum", "museum", "美術館"),
    ("cinema", "cinema", "映画館"),
    ("office", "office building", "オフィスビル"),
    ("apartment", "apartment building", "アパート"),
    ("library", "library", "図書館"),
    ("post", "post office", "郵便局"),
    ("cityhall", "city hall", "市役所"),
    ("clinic", "clinic", "クリニック"),
    ("gym", "gym", "ジム"),
    ("school", "school", "学校"),
    ("theater", "theater", "劇場"),
    ("dept_store", "department store", "デパート"),
    ("police", "police station", "交番"),
    ("fire", "fire station", "消防署"),
]
