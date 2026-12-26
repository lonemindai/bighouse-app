#!/usr/bin/env python3
"""Check app/ against manifest.json and write the package. Standard library only, no network."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT/'manifest.json').read_text())
out = BytesIO()
# Stored entries in manifest order with a fixed date and platform give the same bytes every time.
with ZipFile(out, 'w') as archive:
    for name, item in manifest['files'].items():
        data = (ROOT/'app'/name).read_bytes()
        if len(data) != item['size'] or sha256(data).hexdigest() != item['sha256']:
            sys.exit(f'app/{name} does not match manifest.json')
        entry = ZipInfo(name)
        entry.create_system = 3
        archive.writestr(entry, data)
blob = out.getvalue()
digest = sha256(blob).hexdigest()
if len(blob) != manifest['size'] or digest != manifest['sha256']:
    sys.exit(f'Built package {digest} does not match manifest.json')
target = ROOT/f"bighouse-{manifest['version']}.pyz"
target.write_bytes(blob)
print(digest, target.name)
