import argparse, json, secrets
from pathlib import Path
import numpy as np
import soundfile as sf

parser = argparse.ArgumentParser(description='Build blinded listening study files')
parser.add_argument('--work', type=Path, required=True)
parser.add_argument('--sheet', type=Path, required=True)
args = parser.parse_args()
root = args.work.resolve()
sheet = args.sheet.resolve()
if sheet == root or root in sheet.parents or sheet in root.parents:
    raise ValueError('The sheet must not contain the private key')
audio_dir = sheet/'audio'
if sheet.exists():
    raise FileExistsError(sheet)
audio_dir.mkdir(parents=True)
tracks, key = [], {}
for i in range(1,7):
    name = f'real{i:02}'
    paths = {'original':root/'real'/f'{name}.wav',
             'roman':root/'results'/f'{name}-roman.wav',
             'ms2':root/'results'/f'{name}-ms2.wav'}
    arrays = {}
    for label,path in paths.items():
        arrays[label],rate = sf.read(path,dtype='float32',always_2d=True)
        assert rate == 48000 and arrays[label].shape[1] == 2
    n = min(len(a) for a in arrays.values())
    peak = max(float(np.max(abs(a[:n]))) for a in arrays.values())
    gain = min(1.0,0.98/max(peak,1e-9))
    choices = ['roman','ms2']
    secrets.SystemRandom().shuffle(choices)
    key[name] = {'A':choices[0], 'B':choices[1], 'gain':gain}
    for order, (label, source) in enumerate([('Reference','original'),('A',choices[0]),('B',choices[1])]):
        filename = f'{name}-{order}.wav'
        sf.write(audio_dir/filename, arrays[source][:n]*gain, rate, subtype='PCM_16')
        tracks.append(dict(id=f'{name}-{order}',round=1,group=f'Song {i}',order=order,
                           label=label,reference=(order==0),x=order,file='audio/'+filename))
study = dict(id='ms2-vs-roman-2026-12-18',title='Flash encoder round trips',
             intro='Compare each anonymous round trip with its reference. Score audio quality and similarity; choose your preferred version. Each group shares the same playback gain.',
             criteria=[dict(key='similarity',name='Similarity',desc='How closely it matches the reference',series='similarity'),
                       dict(key='bass',name='Bass',desc='Bass pitch and weight match the reference',series='similarity'),
                       dict(key='texture',name='Texture',desc='Instruments and voices match the reference',series='similarity'),
                       dict(key='clean',name='Cleanliness',desc='Free of hiss, crackle and other artifacts',series='quality'),
                       dict(key='detail',name='Detail',desc='Clarity and fine detail',series='quality'),
                       dict(key='stereo',name='Stereo',desc='Stereo image sounds natural',series='quality')],
             series={'similarity':dict(name='Similarity',color='var(--accent)'), 'quality':dict(name='Quality',color='var(--warn)')},
             roundNames={'1':'Encoder comparison'},axis={'1':'Version'},pickLabel='Preferred version',tracks=tracks)
(sheet/'study.json').write_text(json.dumps(study,indent=2),encoding='utf8')
(sheet/'scores.json').write_text(json.dumps({'scores':{},'picks':{}},indent=2),encoding='utf8')
(root/'blind-key.json').write_text(json.dumps(key,indent=2),encoding='utf8')
print('Prepared',len(tracks),'blind tracks')
