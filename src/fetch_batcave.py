"""Download pinned public BATCAVE source files and verify Git blob hashes."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / 'data/batcave'

def main():
    manifest_path = ROOT / 'source_manifest.json'
    if not manifest_path.exists():
        manifest_path = ROOT.parents[1] / 'results/batcave/source_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for entry in manifest['files']:
        path = ROOT / 'raw' / entry['path']
        url = ('https://raw.githubusercontent.com/' + manifest['repository'] + '/'
               + manifest['commit'] + '/' + entry['path'])
        blob = path.read_bytes() if path.exists() else urlopen(url, timeout=60).read()
        digest = hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest()
        if digest != entry['sha']:
            raise ValueError('Git blob hash mismatch: ' + entry['path'])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        print(path.name, len(blob), 'verified', flush=True)

if __name__ == '__main__':
    main()
