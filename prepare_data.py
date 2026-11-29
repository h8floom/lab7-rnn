"""Prepare the two ACTUALLY PROVIDED literary works, without fetching anything."""
from pathlib import Path
import re
from main import normalize_text
ROOT = Path(__file__).resolve().parent

def main():
    english_source = ROOT / 'original_friend' / 'alice.txt'
    content = english_source.read_text(encoding='utf-8-sig')
    marker = r'\*\*\*\s*(START|END) OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*'
    matches = list(re.finditer(marker,content,flags=re.I))
    starts = [m for m in matches if m.group(1).upper() == 'START']
    ends = [m for m in matches if m.group(1).upper() == 'END']
    if not starts or not ends or ends[0].start() <= starts[0].end():
        raise RuntimeError('Could not identify Gutenberg header/footer; do not train on license text')
    english = normalize_text(content[starts[0].end():ends[0].start()])
    out = ROOT/'data'/'en.txt'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(english,encoding='utf-8')
    russian = normalize_text((ROOT/'data'/'ru.txt').read_text(encoding='utf-8-sig'))
    (ROOT/'data'/'ru.txt').write_text(russian,encoding='utf-8')
    print(f'RU: {len(russian):,} characters → {ROOT/"data"/"ru.txt"}')
    print(f'EN: {len(english):,} characters → {out} (Gutenberg license removed)')

if __name__ == '__main__': main()
