# Fish Audio S2-Pro: Fine-Tuning for Kazakh Expressive TTS

> **Prepared:** July 2026  
> **Model:** [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro)  
> **Paper:** [Fish Audio S2 Technical Report (arXiv:2603.08823)](https://arxiv.org/abs/2603.08823)  
> **Predecessor Paper:** [Fish-Speech (arXiv:2411.01156)](https://arxiv.org/abs/2411.01156)

---

## 1. Model Overview

| Attribute | Detail |
|-----------|--------|
| **Parameters** | 4.56B (Slow AR: Qwen3-4B, 36 layers, 2560-dim; Fast AR: 400M, 4 layers) |
| **Architecture** | Dual-Autoregressive (Dual-AR) |
| **Audio Codec** | 10-codebook RVQ at 44.1 kHz (446M parameters) |
| **Text Vocab** | 155,776 (Qwen3 tokenizer + 4,096 semantic tokens) |
| **Languages** | 80+ languages including Kazakh (`kk`) |
| **Training Data** | 10M+ hours raw audio across ~80 languages/dialects |
| **Training Stages** | (1) Audio Tokenizer → (2) Pre-training → (3) SFT → (4) RL Post-training |
| **Streaming** | RTF 0.195, TTFA ~100 ms on H200 |

### Language Tiers
- **Tier 1:** Japanese (`ja`), English (`en`), Chinese (`zh`)
- **Tier 2:** Korean (`ko`), Spanish (`es`), Portuguese (`pt`), Arabic (`ar`), Russian (`ru`), French (`fr`), German (`de`)
- **Other supported languages:** Kazakh (`kk`), Swedish (`sv`), Italian (`it`), Turkish (`tr`), Norwegian (`no`), and 60+ more

---

## 2. The Core Question

> **If I fine-tune S2-Pro on plain Kazakh audio-text pairs, will expressive tags (e.g., `[whisper]`, `[angry]`, `[laugh]`) still work when generating Kazakh speech?**

### Short Answer
**Yes.** The model will retain and apply its pre-trained expressive control capabilities to Kazakh even after fine-tuning on plain (untagged) Kazakh audio-text pairs. The tag-to-acoustic mapping is a **global, pre-trained skill** that transfers across languages.

### However
Quality and reliability of tag rendering in Kazakh will be **lower than Tier 1/2 languages** unless you include **some tagged Kazakh data** in your fine-tuning mix. Tags work by default, but they work *better* when anchored to Kazakh phonetics during fine-tuning.

---

## 3. Why Tags Survive Plain Fine-Tuning

### 3.1 Tags Are Internalized Globally, Not Per-Language

From Section 4.2 of the S2 Technical Report:

> *"For fine-grained acoustic control, rather than relying on lengthy global prompts, we inject descriptive instructions at specific word or phrase positions within the dialogue context, enabling precise localized control over acoustic details. These instructions take the form of natural language — such as `whisper`, `angry`, and `laugh` — embedded directly in the token sequence. **Through autoregressive training on large-scale data, the model naturally internalizes the mapping between these textual cues and localized acoustic variations without requiring dedicated control tokens.**"*

Key points:
- The expressive control circuits were learned during **10M+ hours of multilingual pre-training** and reinforced in the SFT phase on curated tagged data.
- The mapping lives in the shared text-audio representation space of the Qwen3-4B backbone.
- Kazakh (`kk`) is already in the tokenizer vocabulary — the model can process both English-language tags and Kazakh text in the same context.

### 3.2 Plain Fine-Tuning Adapts Voice, Not Core Acoustic Control

When you fine-tune on plain Kazakh audio-text pairs, you mainly teach the model:
- Better Kazakh pronunciation and prosody
- Speaker timbre matching
- Local Kazakh phonetic patterns (e.g., `қ`, `ң`, `ү`)

You are **not** retraining the core acoustic control circuits. Unless you use an extremely high learning rate and train for many epochs, catastrophic forgetting of tag behavior is unlikely.

### 3.3 The Qwen3 Backbone Is Multilingual

S2-Pro is built on Qwen3-4B, a multilingual LLM with 155,776-token vocabulary that already includes Cyrillic and extended Latin/Greek scripts. The semantic token space (4,096 tokens) is shared across all languages, meaning acoustic control operates on a language-agnostic layer.

---

## 4. The Catch: "It Works" vs. "It Works Reliable"

While tags won't disappear after plain fine-tuning, their **quality in Kazakh may lag behind Tier 1/2** for two structural reasons:

| Issue | Explanation |
|-------|-------------|
| **Distribution shift** | During SFT, the model saw many tagged examples in Chinese, Japanese, and English — but far fewer (or zero) tagged examples in Kazakh. At inference, it must *compose* Kazakh phonetics + pre-trained acoustic control without explicit training on that composition. |
| **No Kazakh tag anchoring** | If your fine-tuning data is 100% plain, the model never sees "here's how Kazakh sounds when whispering/laughing/angry." The transfer from other languages to Kazakh phonetics is usually good but not perfect — edge cases may fail (e.g., whispering `қ`, `ң` without losing phonetic identity). |

**Estimated baseline quality after plain fine-tuning:** ~70–90% of expressive control reliability compared to Tier 1 languages. Usually sufficient for production, but not as polished as explicitly tagged fine-tuning.

---

## 5. Recommended Fine-Tuning Strategy

### Option A: Robust Expressive Kazakh TTS (Recommended)

Use a mixed dataset:

| Data Type | Purpose | Suggested Proportion |
|-----------|---------|---------------------|
| **Plain Kazakh audio-text** | Adapt language quality, voice cloning, general prosody | ~80% |
| **Tagged Kazakh audio-text** | Anchor pre-trained tag skills to Kazakh-specific phonetics | ~20% |

**Tagged data size:** Even **1–2 hours** of tagged Kazakh speech is sufficient. The goal is not to teach the model "what `[whisper]` means" (it already knows) — it is to teach the model "apply your whisper skill to Kazakh acoustic space."

#### Example tagged Kazakh transcripts:

```
Мен сені [whisper] өте жақсы көремін
Ол [laugh] күліп жатыр
[angry] Бұл дұрыс емес!
[emphasis] МАҢЫЗДЫ!
[inhale] Енді, [sigh] не істейміз?
```

Tags are **free-form natural language** — you are not limited to a fixed vocabulary. You can use `[жай ғана айтып жатыр]` or `[қатты дауыста]` if you prefer, though English/short tags generalize best due to pre-training bias.

### Option B: Plain Data Only (Pragmatic Fallback)

If you cannot obtain tagged Kazakh data, fine-tune on plain audio-text pairs only and **validate tag inference before deployment**.

Steps:
1. Fine-tune on clean Kazakh audio-text pairs (no tags)
2. Run inference test prompts with various tags:
   - `[whisper]` → softer, breathy voice
   - `[laugh]` → laughing prosody
   - `[angry]` → sharper, louder delivery
   - `[emphasis]` → stress on specific words
3. Evaluate Tag Activation Rate (TAR) subjectively or with ASR
4. If quality is acceptable, deploy; if not, collect a small tagged subset

**Chances are high that tags will work well enough** for most applications even without tagged fine-tuning.

---

## 6. Data Format for Fine-Tuning

### 6.1 Chat Template Structure

S2-Pro prepends reference audio to the **system prompt** (unlike S1, which appends to user input). Reference audio tokens are **masked in loss**.

```jinja
{# S2-Pro chat template — reference audio goes in system prompt #}
<|im_start|>system
[Reference audio tokens here]
You are a helpful assistant.
<|im_end|>
<|im_start|>user
Kazakh text goes here. May include [tags] inline.
<|im_end|>
<|im_start|>assistant
[Target audio tokens here]
<|im_end|>
```

### 6.2 Token Ranges

| Token Type | Range | Count |
|------------|-------|-------|
| Text tokens | 0 – 155,675 | 155,676 |
| Structural control tokens | (added to Qwen3 vocab) | varies |
| **Semantic audio tokens** | **151,678 – 155,773** | **4,096** |
| Audio padding token | 151,677 | 1 |
| EOS token | 151,645 | 1 |
| PAD token | 151,669 | 1 |

Audio tokens follow text tokens in the sequence. The 10-codebook RVQ produces:
- 1 semantic token (Slow AR predicts this)
- 9 acoustic residual tokens (Fast AR predicts these depth-wise)

### 6.3 Loss Masking

From Section 4.2:

> *"Unlike Fish Audio S1, which appends reference audio to the user input, S2 prepends the reference audio to the system prompt. **The loss of the reference audio tokens is masked during training to prevent verbatim memorization.**"*

Ensure your training code sets `m_t = 0` for system prompt + reference audio tokens and `m_t = 1` for user text + target audio tokens.

### 6.4 Codebook Weighting

| Phase | Semantic Token (k=0) | Acoustic Tokens (k=1..9) |
|-------|----------------------|--------------------------|
| **Pre-training** | Included (auxiliary objective) | Uniform weight `w^(k) = 1` |
| **SFT / Fine-tuning** | **Removed** (semantic comes from Slow AR at inference) | Progressive decay — heavier on coarse codebooks |

Match this weighting strategy in your fine-tuning script for best quality.

---

## 7. Training Hyperparameters (Reference from Paper)

| Setting | Value |
|---------|-------|
| Optimizer | FSDP (Fully Sharded Data Parallel) |
| LR strategy | Differential — lower LR for text backbone, higher for audio modules |
| LR schedule | Warmup-Stable-Decay (WSD) |
| Context length | Stage 1: 8,192 tokens → Stage 2: 16,384 tokens |
| Audio sample rate | 44.1 kHz |
| Pre-training data | 10M+ hours raw audio |
| SFT data | Curated internal high-quality labeled data |
| RL method | GRPO-inspired (no value network, group-level advantage estimation) |
| RL LoRA | rsLoRA, r=16, α=64, updating only MLP layers |

For your Kazakh fine-tuning:
- Use **much smaller LR** (typical LoRA fine-tuning: 1e-4 to 1e-5)
- Train for **1–10 hours of data**, **1–10 epochs**
- Use **gradient checkpointing** (model supports it natively)
- Consider **bf16** as the model dtype

---

## 8. Inference: Testing Expressiveness in Kazakh

After fine-tuning, test expressiveness with inline tags in Kazakh prompts:

### Zero-shot voice cloning + expression:
```json
{
  "system": "<reference_audio_tokens>",
  "user": "Сәлем! Мен [excited] өте қуаныштымын! Сен [whisper] қалайсың?"
}
```

### Multi-speaker dialogue:
```json
{
  "system": "<reference_audio_tokens>",
  "user": "<|speaker:0|> Сәлем. <|speaker:1|> [angry] Неге кешіктің?"
}
```

### Long-form with tags:
```json
{
  "user": "Бұл [emphasis] маңызды хабарлама. [pause] Тыңдаңыз. [whisper] Біз бәрін жасаймыз."
}
```

The model accepts **15,000+ unique tags** with free-form natural language. You are not constrained to a closed vocabulary.

---

## 9. Evaluation: Tag Activation Rate (TAR)

From Appendix A of the S2 Technical Report (Fish Audio Instruction Benchmark):

| Model | Chinese TAR | English TAR |
|-------|------------|-------------|
| Fish Audio S1 | 0.942 | 0.626 |
| **Fish Audio S2** | **0.984** | **0.881** |

TAR = proportion of inline tags successfully triggered at the exact position.

For your Kazakh fine-tune, conduct a subjective TAR evaluation:
1. Generate 50+ Kazakh utterances with diverse tags
2. Listen to whether the tag is rendered at the correct position
3. Score naturalness (1–5) and expressiveness (1–5)
4. Compare plain-finetuned vs. tagged-finetuned if you have both

**Target:** TAR > 0.85 and Naturalness > 4.0 for production quality.

---

## 10. Practical Checklist

### Before Fine-Tuning
- [ ] Confirm Kazakh (`kk`) is in tokenizer vocab ✅ (verified — model card lists `kk`)
- [ ] Collect clean Kazakh audio-text pairs (minimum 1 hour, ideally 5–10 hours)
- [ ] Optionally collect 1–2 hours of **tagged** Kazakh data for robust expressiveness
- [ ] Run audio through S2-Pro codec (`codec.pth`) to extract semantic + acoustic tokens
- [ ] Segment audio with VAD, filter for quality (SNR, speaker consistency)
- [ ] Verify chat template format: reference audio in system prompt, target in assistant

### During Fine-Tuning
- [ ] Mask loss on reference audio tokens
- [ ] Remove semantic token prediction during SFT-weighted loss (match paper)
- [ ] Apply progressive decay weights to acoustic codebooks
- [ ] Use differential LR: lower for text backbone, higher for audio modules
- [ ] Save checkpoints frequently and evaluate tag rendering

### After Fine-Tuning
- [ ] Test zero-shot voice cloning with Kazakh input
- [ ] Test tag rendering: `[whisper]`, `[laugh]`, `[angry]`, `[emphasis]`, `[pause]`
- [ ] Evaluate TAR, Naturalness, and Expressiveness on a held-out Kazakh set
- [ ] If quality is insufficient, add tagged data and re-train

---

## 11. Summary Table: Do You Need Tagged Transcripts?

| Use Case | Plain Data Only | Tagged Data Recommended? | Expected Quality |
|----------|----------------|--------------------------|------------------|
| Basic Kazakh TTS / voice cloning | ✅ Sufficient | No | Very good |
| Expressive Kazakh TTS (whisper, laugh, etc.) | ⚠️ Works, but less reliable | **Yes (~20% mix)** | Excellent |
| Fine-grained multi-speaker Kazakh dialogue | ⚠️ Works, may drift | Yes | Excellent |
| Production-grade expressive Kazakh TTS | ⚠️ Risky | **Strongly recommended** | Production-ready |

---

## 12. Key References

1. **Fish Audio S2 Technical Report** — [arXiv:2603.08823](https://arxiv.org/abs/2603.08823)  
   *Section 4.2* (SFT, tag internalization, loss masking)  
   *Section 3.2* (Rich-Transcription ASR model for tag annotation)  
   *Appendix A* (Fish Audio Instruction Benchmark, TAR metrics)

2. **Fish-Speech Predecessor** — [arXiv:2411.01156](https://arxiv.org/abs/2411.01156)  
   *Section 3* (Dual-AR architecture, GFSQ)  
   *Section 4* (Training pipeline)

3. **Model Weights & Config** — [huggingface.co/fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro)  
   - `config.json` — Dual-AR architecture details  
   - `chat_template.jinja` — Inference formatting  
   - `tokenizer_config.json` — Token vocabulary  
   - `codec.pth` — Audio tokenizer weights

4. **Code Repository** — [github.com/fishaudio/fish-speech](https://github.com/fishaudio/fish-speech)  
   Fine-tuning scripts, inference engine (SGLang-based)

5. **License** — [Fish Audio Research License](https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md)  
   Research & non-commercial use permitted free of charge. Commercial use requires separate license.

---

> **Bottom Line:** Fish Audio S2-Pro already knows how to render expressive tags in any of its 80+ supported languages. Fine-tuning on plain Kazakh data adapts pronunciation and voice quality while preserving tag behavior. For **production-grade expressiveness**, mix in ~20% tagged Kazakh data to anchor the pre-trained acoustic control to Kazakh phonetics. Plain-only fine-tuning gets you most of the way there.
