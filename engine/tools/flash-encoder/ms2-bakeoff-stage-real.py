import argparse, json, sqlite3, subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description='Stage six full songs from a training library')
parser.add_argument('--work', type=Path, required=True)
parser.add_argument('--library-db', type=Path, required=True)
parser.add_argument('--ffmpeg', default='ffmpeg')
args = parser.parse_args()
root = args.work.resolve()
out = root/'real'
out.mkdir(parents=True, exist_ok=False)
db = sqlite3.connect(args.library_db.resolve().as_uri()+'?mode=ro', uri=True)
rows = db.execute('select dataset_json_path,source_dir from training_datasets order by id').fetchall()
mapping = {}
for dataset_json, source in rows:
    path = Path(dataset_json) if dataset_json else Path(source)/'dataset.json'
    if not path.is_file(): continue
    try: doc = json.loads(path.read_text(encoding='utf-8-sig'))
    except (ValueError, OSError): continue
    for row in doc.get('samples', []):
        if row.get('excluded') or not row.get('audio_path'): continue
        audio = path.parent / row['audio_path']
        if not audio.is_file() or float(row.get('duration') or 0) < 40: continue
        if str(audio) in mapping.values(): continue
        name = f'real{len(mapping)+1:02}'
        result = subprocess.run([args.ffmpeg,'-nostdin','-v','error','-i',str(audio),'-map','0:a:0','-ac','2','-ar','48000','-c:a','pcm_f32le',str(out/(name+'.wav'))],timeout=180)
        if result.returncode: continue
        mapping[name] = str(audio)
        break
    if len(mapping) == 6: break
(root/'real-private-key.json').write_text(json.dumps(mapping,indent=2),encoding='utf8')
print('Staged',len(mapping),'full songs')
if len(mapping)!=6: raise SystemExit(1)
