"""Assemble the local WebGL example and media as a portable, offline HTML file."""

import base64
import json
import re
import sys
from pathlib import Path


def portable_html(root):
    assets = {}
    for path in sorted((root / 'assets').iterdir()):
        media = {'.mp3': 'audio/mpeg', '.webp': 'image/webp'}.get(path.suffix)
        if media:
            payload = base64.b64encode(path.read_bytes()).decode('ascii')
            assets[path.name] = f'data:{media};base64,{payload}'
    page = (root / 'index.html').read_text(encoding='utf-8')
    page = page.replace('<link rel="stylesheet" href="dive.css">',
                        '<style>' + (root / 'dive.css').read_text(encoding='utf-8') + '</style>')
    page = page.replace('<body>', '<body><script>window.packedAssets=' + json.dumps(assets) + ';</script>')
    return re.sub(r'<script src="([a-z]+\.js)"></script>',
                  lambda match: '<script>' + (root / match[1]).read_text(encoding='utf-8') + '</script>', page)


if __name__ == '__main__':
    output = Path(sys.argv[1] if len(sys.argv) > 1 else 'Pelagos-2.html')
    output.write_bytes(portable_html(Path(__file__).resolve().parent).encode('utf-8'))
