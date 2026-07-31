import json
import urllib.request

print("Step 1: Fetching models...")
url = "https://huggingface.co/api/models?search=kazakh&full=true&limit=200"
try:
    with urllib.request.urlopen(url, timeout=60) as response:
        models = json.loads(response.read().decode('utf-8'))
    print(f"Found {len(models)} models")
except Exception as e:
    print(f"Error fetching models: {e}")
    models = []

# Write results to file
with open("kazakh_models.json", "w", encoding="utf-8") as f:
    json.dump(models, f)
print("Saved to kazakh_models.json")

print("Step 2: Fetching datasets...")
url2 = "https://huggingface.co/api/datasets?search=kazakh&full=true&limit=200"
try:
    with urllib.request.urlopen(url2, timeout=60) as response:
        datasets = json.loads(response.read().decode('utf-8'))
    print(f"Found {len(datasets)} datasets")
except Exception as e:
    print(f"Error fetching datasets: {e}")
    datasets = []

with open("kazakh_datasets.json", "w", encoding="utf-8") as f:
    json.dump(datasets, f)
print("Saved to kazakh_datasets.json")

# Analyze and save results to text file
tts_keywords = ['speech', 'tts', 'audio', 'text-to-speech', 'voice', 'vits', 'fastspeech', 'tacotron', 'waveglow', 'hifigan']

results = []
results.append("=== KAZAKH TTS/AUDIO MODELS ===\n")
count = 0
for m in models:
    tags = m.get('tags', [])
    tags_str = ' '.join(tags).lower()
    if any(k in tags_str for k in tts_keywords):
        count += 1
        results.append(f"\n{m.get('id')}\n")
        results.append(f"  Likes: {m.get('likes', 0)}, Downloads: {m.get('downloads', 0)}\n")
        results.append(f"  Tags: {tags}\n")
        results.append(f"  Pipeline: {m.get('pipeline_tag', 'N/A')}\n")
results.append(f"\n=== FOUND {count} AUDIO/TTS MODELS ===\n")

results.append("\n=== KAZAKH AUDIO/TTS DATASETS ===\n")
count_ds = 0
for d in datasets:
    tags = d.get('tags', [])
    tags_str = ' '.join(tags).lower()
    desc = d.get('description', '') or ''
    desc_lower = desc.lower()
    if any(k in tags_str or k in desc_lower for k in tts_keywords + ['audio', 'text-to-speech']):
        count_ds += 1
        results.append(f"\n{d.get('id')}\n")
        results.append(f"  Likes: {d.get('likes', 0)}, Downloads: {d.get('downloads', 0)}\n")
        results.append(f"  Tags: {tags}\n")
        desc_short = desc[:150] + '...' if len(desc) > 150 else desc
        results.append(f"  Desc: {desc_short}\n")
results.append(f"\n=== FOUND {count_ds} AUDIO/TTS DATASETS ===\n")

with open("kazakh_results.txt", "w", encoding="utf-8") as f:
    f.writelines(results)
print("Saved summary to kazakh_results.txt")
