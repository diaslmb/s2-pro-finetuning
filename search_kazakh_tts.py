import json
import urllib.request

# Search for Kazakh models via API
url = "https://huggingface.co/api/models?search=kazakh&full=true&limit=200"
req = urllib.request.Request(url)
try:
    with urllib.request.urlopen(req, timeout=60) as response:
        models = json.loads(response.read().decode('utf-8'))
except Exception as e:
    print(f"Error: {e}")
    models = []

print(f"Total models found: {len(models)}")

tts_keywords = ['speech', 'tts', 'audio', 'text-to-speech', 'voice', 'vits', 'fastspeech', 'tacotron', 'waveglow', 'hifigan']

print("\n=== KAZAKH TTS/AUDIO MODELS ===")
count = 0
for m in models:
    tags = m.get('tags', [])
    tags_str = ' '.join(tags).lower()
    if any(k in tags_str for k in tts_keywords):
        count += 1
        print(f"\n{m.get('id')}")
        print(f"  Likes: {m.get('likes', 0)}, Downloads: {m.get('downloads', 0)}")
        print(f"  Tags: {tags}")
        print(f"  Pipeline: {m.get('pipeline_tag', 'N/A')}")

print(f"\n=== FOUND {count} AUDIO/TTS MODELS ===")

# Now search datasets
url2 = "https://huggingface.co/api/datasets?search=kazakh&full=true&limit=200"
req2 = urllib.request.Request(url2)
try:
    with urllib.request.urlopen(req2, timeout=60) as response:
        datasets = json.loads(response.read().decode('utf-8'))
except Exception as e:
    print(f"Error: {e}")
    datasets = []

print(f"\n\nTotal datasets found: {len(datasets)}")

print("\n=== KAZAKH AUDIO/TTS DATASETS ===")
count_ds = 0
for d in datasets:
    tags = d.get('tags', [])
    tags_str = ' '.join(tags).lower()
    desc = d.get('description', '') or ''
    desc_lower = desc.lower()
    if any(k in tags_str or k in desc_lower for k in tts_keywords + ['audio', 'text-to-speech']):
        count_ds += 1
        print(f"\n{d.get('id')}")
        print(f"  Likes: {d.get('likes', 0)}, Downloads: {d.get('downloads', 0)}")
        print(f"  Tags: {tags}")
        desc_short = desc[:150] + '...' if len(desc) > 150 else desc
        print(f"  Desc: {desc_short}")

print(f"\n=== FOUND {count_ds} AUDIO/TTS DATASETS ===")
