# -*- coding: utf-8 -*-
import json, urllib.request, sys

def fetch_json(url):
    try:
        with urllib.request.urlopen(url, timeout=90) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except Exception as e:
        print(f"ERROR: {url} -> {e}", file=sys.stderr)
        return []

# 1. Search models
tts_kw = ['text-to-speech','speech','audio','tts','voice','vits','fastspeech','tacotron','waveglow','hifigan']
models = fetch_json("https://huggingface.co/api/models?search=kazakh&full=true&limit=200")
models += fetch_json("https://huggingface.co/api/models?search=qazaq&full=true&limit=200")

seen = set()
tts_models = []
for m in models:
    mid = m.get('id')
    if mid in seen: continue
    seen.add(mid)
    tags = ' '.join(m.get('tags', [])).lower()
    pipe = (m.get('pipeline_tag') or '').lower()
    if any(k in tags or k in pipe for k in tts_kw):
        tts_models.append(m)

with open("all_models_raw.json", "w", encoding="utf-8") as f:
    json.dump(models, f)
with open("tts_models.json", "w", encoding="utf-8") as f:
    json.dump(tts_models, f)

# 2. Search datasets
datasets = fetch_json("https://huggingface.co/api/datasets?search=kazakh&full=true&limit=200")
datasets += fetch_json("https://huggingface.co/api/datasets?search=qazaq&full=true&limit=200")

seen_ds = set()
audio_datasets = []
for d in datasets:
    did = d.get('id')
    if did in seen_ds: continue
    seen_ds.add(did)
    tags = ' '.join(d.get('tags', [])).lower()
    desc = (d.get('description') or '').lower()
    if any(k in tags or k in desc for k in tts_kw + ['audio', 'asr']):
        audio_datasets.append(d)

with open("all_datasets_raw.json", "w", encoding="utf-8") as f:
    json.dump(datasets, f)
with open("audio_datasets.json", "w", encoding="utf-8") as f:
    json.dump(audio_datasets, f)

# 3. Write summary
with open("summary.txt", "w", encoding="utf-8") as f:
    f.write(f"=== KAZAKH TTS/AUDIO MODELS ({len(tts_models)}) ===\n")
    for m in tts_models:
        f.write(f"\n{m.get('id')}\n")
        f.write(f"  likes={m.get('likes',0)} downloads={m.get('downloads',0)}\n")
        f.write(f"  tags={m.get('tags',[])}\n")
        f.write(f"  pipeline={m.get('pipeline_tag','N/A')}\n")
    f.write(f"\n=== KAZAKH AUDIO/TTS DATASETS ({len(audio_datasets)}) ===\n")
    for d in audio_datasets:
        f.write(f"\n{d.get('id')}\n")
        f.write(f"  likes={d.get('likes',0)} downloads={d.get('downloads',0)}\n")
        f.write(f"  tags={d.get('tags',[])}\n")
        desc = (d.get('description') or '')[:200]
        f.write(f"  desc={desc}\n")

print(f"Models total: {len(models)}, TTS: {len(tts_models)}")
print(f"Datasets total: {len(datasets)}, Audio: {len(audio_datasets)}")
