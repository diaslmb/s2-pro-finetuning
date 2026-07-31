from huggingface_hub import HfApi
import json

api = HfApi()

# Search for models with kazakh in tags or keywords
print("=== KAZAKH TTS MODELS (models with kazakh + audio/tts tags) ===", flush=True)

all_models = []
# Try multiple search approaches
for term in ["kazakh", "qazaq"]:
    try:
        models = list(api.list_models(search=term))
        all_models.extend(models)
    except Exception as e:
        print(f"Error searching {term}: {e}")

# Deduplicate
seen = set()
results = []
for m in all_models:
    if m.modelId in seen:
        continue
    seen.add(m.modelId)
    tags = m.tags or []
    tags_str = ", ".join(tags)
    if any(t in tags_str.lower() for t in ["speech", "tts", "audio", "text-to-speech", "voice", "vits", "fastspeech", "tacotron"]):
        results.append({
            "id": m.modelId,
            "likes": m.likes,
            "downloads": getattr(m, "downloads", None),
            "tags": tags
        })

print(f"Found {len(results)} Kazakh audio/tts models")
for r in results:
    print(f"  {r['id']}")
    print(f"    likes: {r['likes']}, downloads: {r['downloads']}")
    print(f"    tags: {', '.join(r['tags'])}")

print()
print("=== KAZAKH DATASETS (datasets with kazakh + audio/tts tags) ===", flush=True)

all_datasets = []
for term in ["kazakh", "qazaq"]:
    try:
        datasets = list(api.list_datasets(search=term))
        all_datasets.extend(datasets)
    except Exception as e:
        print(f"Error searching datasets {term}: {e}")

seen_ds = set()
dataset_results = []
for d in all_datasets:
    did = getattr(d, "id", None) or d.datasetId
    if did in seen_ds:
        continue
    seen_ds.add(did)
    tags = d.tags or []
    tags_str = ", ".join(tags)
    if any(t in tags_str.lower() for t in ["speech", "tts", "audio", "text-to-speech", "voice"]):
        dataset_results.append({
            "id": did,
            "likes": getattr(d, "likes", None),
            "downloads": getattr(d, "downloads", None),
            "tags": tags
        })

print(f"Found {len(dataset_results)} Kazakh audio/tts datasets")
for r in dataset_results:
    print(f"  {r['id']}")
    print(f"    likes: {r['likes']}, downloads: {r['downloads']}")
    print(f"    tags: {', '.join(r['tags'])}")
