# Raising an LLM

## Tokenizer (BabyLM 10M, BPE 8k)
- **Fil**: `configs/babylm_bpe_8k.json` (Hugging Face Tokenizers JSON, byte_fallback + ByteLevel)
- **Adapter**: `configs/nanotron_tokenizer_adapter.json` (väg + specialtokens)
- **Validering**: kör `python scripts/validate_tokenizer.py --tokenizer configs/babylm_bpe_8k.json --sample dataset/*.train --out reports/tokenizer_stats.json`
- **Metrik**: avg pieces/word räknas **utan specialtokens** (`add_special_tokens=False`). Mål ≈ 1.2–1.6 på 10M.  
- **Determinism**: använd **den incheckade JSON-filen** – **träna inte om** utan specifik anledning.  

### TO RUN
- **Instructions, Step 1**: To make everything run smoothly you need to first create a simple environment, first: `python -m venv .venv` and then on macOS or Linux: `source .venv/bin/activate` or on Windows: ` .venv\Scripts\activate`
- **Instructions, Step 2**: Run the script from the **Validering** section.

