# Raising an LLM

## Tokenizer (BabyLM 10M, BPE 8k)
- **Fil**: `configs/babylm_bpe_8k.json` (Hugging Face Tokenizers JSON, byte_fallback + ByteLevel)
- **Adapter**: `configs/nanotron_tokenizer_adapter.json` (väg + specialtokens)
- **Validering**: kör `python scripts/validate_tokenizer.py --tokenizer configs/babylm_bpe_8k.json --sample data/babylm_10M/*.train --out reports/tokenizer_stats.json`
- **Metrik**: avg pieces/word räknas **utan specialtokens** (`add_special_tokens=False`). Mål ≈ 1.2–1.6 på 10M.  
- **Determinism**: använd **den incheckade JSON-filen** – **träna inte om** utan specifik anledning.  


