#!/usr/bin/env python3
"""
FastAPI server for comparing base vs instruction-tuned story generation.
Run with: uvicorn server:app --host 0.0.0.0 --port 8000
"""

import os
import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread
import asyncio

# Configuration - both models
CHECKPOINT_INSTRUCT = os.environ.get(
    "MODEL_CHECKPOINT_INSTRUCT",
    "Raising-an-llm/tinystories-30m-instruct"
)
CHECKPOINT_BASE = os.environ.get(
    "MODEL_CHECKPOINT_BASE",
    "Raising-an-llm/tinystories-30m-base"
)

app = FastAPI(title="TinyStories Comparison Demo")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global models and tokenizers
model_instruct = None
tokenizer_instruct = None
model_base = None
tokenizer_base = None


def load_model():
    """Load both models and tokenizers."""
    global model_instruct, tokenizer_instruct, model_base, tokenizer_base

    print(f"Loading instruct model from {CHECKPOINT_INSTRUCT}...")
    model_instruct = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT_INSTRUCT,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer_instruct = AutoTokenizer.from_pretrained(CHECKPOINT_INSTRUCT)
    if tokenizer_instruct.pad_token is None:
        tokenizer_instruct.pad_token = tokenizer_instruct.eos_token
    print("Instruct model loaded!")

    print(f"Loading base model from {CHECKPOINT_BASE}...")
    model_base = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT_BASE,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer_base = AutoTokenizer.from_pretrained(CHECKPOINT_BASE)
    if tokenizer_base.pad_token is None:
        tokenizer_base.pad_token = tokenizer_base.eos_token
    print("Base model loaded!")


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.9


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the demo frontend."""
    return HTML_TEMPLATE


@app.post("/generate")
async def generate(request: GenerateRequest):
    """Generate stories from both models (non-streaming)."""
    formatted_prompt = f"{request.prompt}\n\nStory:\n"

    # Generate from instruct model
    inputs_instruct = tokenizer_instruct(
        formatted_prompt,
        return_tensors="pt",
        return_token_type_ids=False
    ).to(model_instruct.device)

    with torch.no_grad():
        outputs_instruct = model_instruct.generate(
            **inputs_instruct,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=True,
            pad_token_id=tokenizer_instruct.eos_token_id,
        )

    generated_instruct = tokenizer_instruct.decode(outputs_instruct[0], skip_special_tokens=True)
    story_instruct = generated_instruct[len(formatted_prompt):]

    # Generate from base model
    inputs_base = tokenizer_base(
        formatted_prompt,
        return_tensors="pt",
        return_token_type_ids=False
    ).to(model_base.device)

    with torch.no_grad():
        outputs_base = model_base.generate(
            **inputs_base,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=True,
            pad_token_id=tokenizer_base.eos_token_id,
        )

    generated_base = tokenizer_base.decode(outputs_base[0], skip_special_tokens=True)
    story_base = generated_base[len(formatted_prompt):]

    return {"story_instruct": story_instruct, "story_base": story_base}


@app.post("/generate/stream/instruct")
async def generate_stream_instruct(request: GenerateRequest):
    """Generate a story with streaming from instruct model."""
    formatted_prompt = f"{request.prompt}\n\nStory:\n"

    inputs = tokenizer_instruct(
        formatted_prompt,
        return_tensors="pt",
        return_token_type_ids=False
    ).to(model_instruct.device)

    streamer = TextIteratorStreamer(
        tokenizer_instruct,
        skip_prompt=True,
        skip_special_tokens=True
    )

    # Use greedy decoding if temperature is 0
    do_sample = request.temperature > 0
    generation_kwargs = dict(
        **inputs,
        max_new_tokens=request.max_tokens,
        pad_token_id=tokenizer_instruct.eos_token_id,
        streamer=streamer,
        do_sample=do_sample,
    )
    if do_sample:
        generation_kwargs["temperature"] = request.temperature
        generation_kwargs["top_p"] = request.top_p

    thread = Thread(target=model_instruct.generate, kwargs=generation_kwargs)
    thread.start()

    async def stream_tokens():
        for token in streamer:
            yield f"data: {token}\n\n"
            await asyncio.sleep(0)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream_tokens(),
        media_type="text/event-stream"
    )


@app.post("/generate/stream/base")
async def generate_stream_base(request: GenerateRequest):
    """Generate a story with streaming from base model."""
    formatted_prompt = f"{request.prompt}\n\nStory:\n"

    inputs = tokenizer_base(
        formatted_prompt,
        return_tensors="pt",
        return_token_type_ids=False
    ).to(model_base.device)

    streamer = TextIteratorStreamer(
        tokenizer_base,
        skip_prompt=True,
        skip_special_tokens=True
    )

    # Use greedy decoding if temperature is 0
    do_sample = request.temperature > 0
    generation_kwargs = dict(
        **inputs,
        max_new_tokens=request.max_tokens,
        pad_token_id=tokenizer_base.eos_token_id,
        streamer=streamer,
        do_sample=do_sample,
    )
    if do_sample:
        generation_kwargs["temperature"] = request.temperature
        generation_kwargs["top_p"] = request.top_p

    thread = Thread(target=model_base.generate, kwargs=generation_kwargs)
    thread.start()

    async def stream_tokens():
        for token in streamer:
            yield f"data: {token}\n\n"
            await asyncio.sleep(0)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream_tokens(),
        media_type="text/event-stream"
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "instruct_loaded": model_instruct is not None,
        "base_loaded": model_base is not None,
        "checkpoint_instruct": CHECKPOINT_INSTRUCT,
        "checkpoint_base": CHECKPOINT_BASE
    }


# Embedded HTML template for demo - shadcn/ui inspired design with side-by-side comparison
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en" class="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TinyStories - Base vs Instruct Comparison</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <script>
        tailwind.config = {
            darkMode: 'class',
            theme: {
                extend: {
                    fontFamily: {
                        sans: ['Inter', 'system-ui', 'sans-serif'],
                    },
                }
            }
        }
    </script>
    <style>
        .cursor {
            display: inline-block;
            width: 2px;
            height: 1.2em;
            background: #a855f7;
            animation: blink 1s infinite;
            vertical-align: text-bottom;
            margin-left: 1px;
        }
        .cursor-blue {
            background: #3b82f6;
        }
        @keyframes blink {
            50% { opacity: 0; }
        }
        .prose-story {
            line-height: 1.8;
            font-size: 1rem;
        }
        .btn-glow:hover {
            box-shadow: 0 0 30px rgba(168, 85, 247, 0.4);
        }
        .glass {
            background: rgba(255, 255, 255, 0.03);
            backdrop-filter: blur(10px);
        }
    </style>
</head>
<body class="bg-zinc-950 text-zinc-100 font-sans min-h-screen">
    <!-- Gradient background -->
    <div class="fixed inset-0 bg-gradient-to-br from-violet-950/20 via-zinc-950 to-fuchsia-950/20 pointer-events-none"></div>
    <div class="fixed top-0 left-1/4 w-96 h-96 bg-violet-500/10 rounded-full blur-3xl pointer-events-none"></div>
    <div class="fixed bottom-0 right-1/4 w-96 h-96 bg-fuchsia-500/10 rounded-full blur-3xl pointer-events-none"></div>

    <div class="relative z-10 max-w-6xl mx-auto px-6 py-12">
        <!-- Header -->
        <div class="text-center mb-12">
            <div class="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-violet-500/10 border border-violet-500/20 text-violet-400 text-sm mb-4">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"/>
                </svg>
                30M Parameters
            </div>
            <h1 class="text-4xl font-bold bg-gradient-to-r from-white via-violet-200 to-fuchsia-200 bg-clip-text text-transparent mb-3">
                TinyStories Comparison
            </h1>
            <p class="text-zinc-400 text-lg">Base model vs Instruction-tuned model</p>
        </div>

        <!-- Main Card -->
        <div class="glass border border-zinc-800 rounded-2xl p-8 shadow-2xl">
            <!-- Prompt Input -->
            <div class="mb-6">
                <label class="block text-sm font-medium text-zinc-300 mb-2">Your Prompt</label>
                <textarea
                    id="prompt"
                    rows="3"
                    class="w-full px-4 py-3 bg-zinc-900/50 border border-zinc-800 rounded-xl text-zinc-100 placeholder-zinc-500 focus:outline-none focus:ring-2 focus:ring-violet-500/50 focus:border-violet-500/50 transition-all resize-none"
                    placeholder="Describe the story you want..."
                >Write a short story using these words: brave, forest, magical.</textarea>
            </div>

            <!-- Preset Buttons -->
            <div class="flex flex-wrap gap-2 mb-4">
                <button onclick="setPreset('words')" class="px-4 py-2 text-sm bg-zinc-800/50 hover:bg-zinc-700/50 border border-zinc-700 rounded-lg transition-all hover:border-zinc-600">
                    Using words
                </button>
                <button onclick="setPreset('summary')" class="px-4 py-2 text-sm bg-zinc-800/50 hover:bg-zinc-700/50 border border-zinc-700 rounded-lg transition-all hover:border-zinc-600">
                    From summary
                </button>
                <button onclick="setPreset('features')" class="px-4 py-2 text-sm bg-zinc-800/50 hover:bg-zinc-700/50 border border-zinc-700 rounded-lg transition-all hover:border-zinc-600">
                    With features
                </button>
            </div>

            <!-- Story Prompts -->
            <div class="mb-6">
                <label class="block text-sm font-medium text-zinc-400 mb-2">Quick Stories</label>
                <div class="flex flex-wrap gap-2">
                    <button onclick="setStory(0)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Ball</button>
                    <button onclick="setStory(1)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Hug</button>
                    <button onclick="setStory(2)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Sandcastle</button>
                    <button onclick="setStory(3)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Shoes</button>
                    <button onclick="setStory(4)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Puddles</button>
                    <button onclick="setStory(5)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Apple</button>
                    <button onclick="setStory(6)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Ducks</button>
                    <button onclick="setStory(7)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Book</button>
                    <button onclick="setStory(8)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Flower</button>
                    <button onclick="setStory(9)" class="px-3 py-1.5 text-xs bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 rounded-lg transition-all text-violet-300">Stars</button>
                </div>
            </div>

            <!-- Settings -->
            <div class="grid grid-cols-2 gap-4 mb-6">
                <div>
                    <label class="block text-sm font-medium text-zinc-400 mb-2">Temperature <span class="text-zinc-500 font-normal">(0 = greedy)</span></label>
                    <input
                        type="number"
                        id="temperature"
                        value="0"
                        min="0"
                        max="2.0"
                        step="0.1"
                        class="w-full px-4 py-2.5 bg-zinc-900/50 border border-zinc-800 rounded-lg text-zinc-100 focus:outline-none focus:ring-2 focus:ring-violet-500/50 focus:border-violet-500/50 transition-all"
                    >
                </div>
                <div>
                    <label class="block text-sm font-medium text-zinc-400 mb-2">Max Tokens</label>
                    <input
                        type="number"
                        id="max_tokens"
                        value="256"
                        min="50"
                        max="512"
                        step="50"
                        class="w-full px-4 py-2.5 bg-zinc-900/50 border border-zinc-800 rounded-lg text-zinc-100 focus:outline-none focus:ring-2 focus:ring-violet-500/50 focus:border-violet-500/50 transition-all"
                    >
                </div>
            </div>

            <!-- Generate Button -->
            <button
                id="generateBtn"
                onclick="generateStories()"
                class="w-full py-3.5 bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 text-white font-semibold rounded-xl transition-all btn-glow disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:shadow-none flex items-center justify-center gap-2"
            >
                <svg id="btnIcon" class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"/>
                </svg>
                <span id="btnText">Generate Stories</span>
            </button>

            <!-- Side by Side Output -->
            <div class="mt-8 grid grid-cols-1 md:grid-cols-2 gap-6">
                <!-- Base Model Output -->
                <div>
                    <div class="flex items-center justify-between mb-3">
                        <div class="flex items-center gap-2">
                            <div class="w-2 h-2 rounded-full bg-blue-500"></div>
                            <label class="text-sm font-medium text-zinc-300">Base Model</label>
                        </div>
                        <span id="tokenCountBase" class="text-xs text-zinc-500"></span>
                    </div>
                    <div
                        id="outputBase"
                        class="min-h-[250px] max-h-[400px] overflow-y-auto p-5 bg-zinc-900/30 border border-blue-500/30 rounded-xl prose-story text-zinc-300"
                    >
                        <span class="text-zinc-500 italic">Base model output will appear here...</span>
                    </div>
                </div>

                <!-- Instruct Model Output -->
                <div>
                    <div class="flex items-center justify-between mb-3">
                        <div class="flex items-center gap-2">
                            <div class="w-2 h-2 rounded-full bg-violet-500"></div>
                            <label class="text-sm font-medium text-zinc-300">Instruct Model</label>
                        </div>
                        <span id="tokenCountInstruct" class="text-xs text-zinc-500"></span>
                    </div>
                    <div
                        id="outputInstruct"
                        class="min-h-[250px] max-h-[400px] overflow-y-auto p-5 bg-zinc-900/30 border border-violet-500/30 rounded-xl prose-story text-zinc-300"
                    >
                        <span class="text-zinc-500 italic">Instruct model output will appear here...</span>
                    </div>
                </div>
            </div>
        </div>

    </div>

    <script>
        const presets = {
            words: "Write a short story using these words: brave, forest, magical.",
            summary: "Write a story based on this summary: A little girl discovers that her grandmother's old music box can transport her to a world where toys come alive.",
            features: "Write a short story with these features: Dialogue, Conflict, Happy ending."
        };

        const stories = [
            "Write a story based on this summary: Timmy and Lily played with a ball.",
            "Write a story based on this summary: Lily gave Timmy a hug.",
            "Write a story based on this summary: Timmy and Lily made a sandcastle.",
            "Write a story based on this summary: Lily helped Timmy tie his shoes.",
            "Write a story based on this summary: Timmy and Lily jumped in the puddles.",
            "Write a story based on this summary: Lily shared her apple with Timmy.",
            "Write a story based on this summary: Timmy and Lily fed the ducks.",
            "Write a story based on this summary: Lily read a book to Timmy.",
            "Write a story based on this summary: Timmy and Lily planted a flower.",
            "Write a story based on this summary: Lily and Timmy watched the stars."
        ];

        function setPreset(type) {
            document.getElementById('prompt').value = presets[type];
        }

        function setStory(index) {
            document.getElementById('prompt').value = stories[index];
        }

        async function streamFromEndpoint(endpoint, prompt, temperature, max_tokens, outputEl, tokenCountEl, cursorClass) {
            let tokens = 0;
            let story = '';

            try {
                const response = await fetch(endpoint, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt, temperature, max_tokens, top_p: 0.9 })
                });

                const reader = response.body.getReader();
                const decoder = new TextDecoder();

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    const chunk = decoder.decode(value);
                    const lines = chunk.split('\\n');

                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const data = line.slice(6);
                            if (data === '[DONE]') break;
                            story += data;
                            tokens++;
                            outputEl.innerHTML = story + '<span class="cursor ' + cursorClass + '"></span>';
                            tokenCountEl.textContent = tokens + ' tokens';
                        }
                    }
                }

                outputEl.innerHTML = story || '<span class="text-zinc-500 italic">No output generated.</span>';

            } catch (error) {
                outputEl.innerHTML = '<span class="text-red-400">Error: ' + error.message + '</span>';
            }
        }

        async function generateStories() {
            const prompt = document.getElementById('prompt').value;
            const temperature = parseFloat(document.getElementById('temperature').value);
            const max_tokens = parseInt(document.getElementById('max_tokens').value);

            const outputBase = document.getElementById('outputBase');
            const outputInstruct = document.getElementById('outputInstruct');
            const tokenCountBase = document.getElementById('tokenCountBase');
            const tokenCountInstruct = document.getElementById('tokenCountInstruct');

            const btn = document.getElementById('generateBtn');
            const btnText = document.getElementById('btnText');
            const btnIcon = document.getElementById('btnIcon');

            btn.disabled = true;
            btnText.textContent = 'Generating...';
            btnIcon.innerHTML = '<circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>';
            btnIcon.classList.add('animate-spin');

            outputBase.innerHTML = '<span class="cursor cursor-blue"></span>';
            outputInstruct.innerHTML = '<span class="cursor"></span>';
            tokenCountBase.textContent = '';
            tokenCountInstruct.textContent = '';

            // Run both streams in parallel
            await Promise.all([
                streamFromEndpoint('/generate/stream/base', prompt, temperature, max_tokens, outputBase, tokenCountBase, 'cursor-blue'),
                streamFromEndpoint('/generate/stream/instruct', prompt, temperature, max_tokens, outputInstruct, tokenCountInstruct, '')
            ]);

            btn.disabled = false;
            btnText.textContent = 'Generate Stories';
            btnIcon.classList.remove('animate-spin');
            btnIcon.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"/>';
        }

        // Allow Ctrl+Enter to generate
        document.getElementById('prompt').addEventListener('keydown', function(e) {
            if (e.ctrlKey && e.key === 'Enter') {
                generateStories();
            }
        });
    </script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
