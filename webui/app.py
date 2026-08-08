import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import torch.nn.functional as F
from flask import Flask, render_template_string, request, jsonify

from src.tokenizer import CharacterTokenizer
from src.model import GPT
from src.generate import generate_text
from src.config import DEVICE, DATASET_PATH

app = Flask(__name__)

# HTML Template with modern dark theme UI
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLM Shakespeare Playground</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #030712;
            --bg-secondary: #0b132b;
            --accent-cyan: #38bdf8;
            --accent-glow: rgba(56, 189, 248, 0.25);
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --border-color: #1e293b;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            background-color: var(--bg-primary);
            color: var(--text-main);
            font-family: 'Inter', sans-serif;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }

        .container {
            width: 100%;
            max-width: 900px;
            background: linear-gradient(180deg, #0b1528 0%, #030712 100%);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 32px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.6);
        }

        .header {
            text-align: center;
            margin-bottom: 24px;
        }

        .header h1 {
            font-size: 2.2rem;
            font-weight: 800;
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }

        .header p {
            color: var(--text-muted);
            font-size: 0.95rem;
        }

        .console-box {
            background-color: #070d19;
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            height: 340px;
            overflow-y: auto;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.9rem;
            color: #38bdf8;
            margin-bottom: 24px;
            box-shadow: inset 0 2px 10px rgba(0,0,0,0.5);
            white-space: pre-wrap;
        }

        .controls {
            display: flex;
            gap: 12px;
        }

        input[type="text"] {
            flex: 1;
            background-color: #0f172a;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 14px 18px;
            color: var(--text-main);
            font-size: 1rem;
            outline: none;
            transition: border-color 0.2s;
        }

        input[type="text"]:focus {
            border-color: var(--accent-cyan);
            box-shadow: 0 0 12px var(--accent-glow);
        }

        button {
            background: linear-gradient(135deg, #38bdf8, #3b82f6);
            color: #030712;
            border: none;
            border-radius: 8px;
            padding: 14px 28px;
            font-weight: 600;
            font-size: 1rem;
            cursor: pointer;
            transition: transform 0.1s, opacity 0.2s;
        }

        button:hover { opacity: 0.9; transform: translateY(-1px); }
        button:active { transform: translateY(0); }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>LLM Shakespeare Playground</h1>
            <p>Interactive Generative Transformer powered by custom PyTorch architecture</p>
        </div>
        <div class="console-box" id="console">Loading model...</div>
        <div class="controls">
            <input type="text" id="promptInput" placeholder="Enter Shakespeare prompt (e.g. 'ROMEO:\n')..." onkeypress="if(event.key==='Enter') generateText()">
            <button onclick="generateText()" id="genBtn">Generate</button>
        </div>
    </div>

    <script>
        const consoleBox = document.getElementById('console');
        consoleBox.innerText = "* Model: Decoder-Only GPT (RoPE + SwiGLU + RMSNorm)\\n* Status: Ready to generate text.\\n\\n";

        async function generateText() {
            const input = document.getElementById('promptInput');
            const btn = document.getElementById('genBtn');
            const prompt = input.value.trim();
            if(!prompt) return;

            input.disabled = true;
            btn.disabled = true;
            btn.innerText = "Generating...";
            
            consoleBox.innerText += ">> " + prompt + "\\n";

            try {
                const response = await fetch('/generate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt: prompt })
                });
                const data = await response.json();
                consoleBox.innerText += data.completion + "\\n\\n";
                consoleBox.scrollTop = consoleBox.scrollHeight;
            } catch(e) {
                consoleBox.innerText += "[Error generating text]\\n\\n";
            }

            input.value = "";
            input.disabled = false;
            btn.disabled = false;
            btn.innerText = "Generate";
            input.focus();
        }
    </script>
</body>
</html>
"""

# Global model state
model = None
tokenizer = None
block_size = 128

def load_model():
    global model, tokenizer, block_size
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    checkpoint_path = "model_checkpoint.pt"
    tokenizer_path = "bpe_tokenizer.pkl"
    tokenizer_type = "char"

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            vocab_size = checkpoint.get('vocab_size', 69)
            embed_dim = checkpoint.get('embed_dim', 128)
            block_size = checkpoint.get('block_size', 64)
            num_heads = checkpoint.get('num_heads', 4)
            num_blocks = checkpoint.get('num_blocks', 3)
            tokenizer_type = checkpoint.get('tokenizer_type', 'char')
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            vocab_size = 69
            embed_dim = 128
            block_size = 64
            num_heads = 4
            num_blocks = 3

        if tokenizer_type == "tiktoken":
            import tiktoken
            tokenizer = tiktoken.get_encoding("gpt2")
        elif tokenizer_type == "bpe" and os.path.exists(tokenizer_path):
            import pickle
            with open(tokenizer_path, "rb") as tf:
                tokenizer = pickle.load(tf)
        elif tokenizer_type == "word":
            from src.tokenizer import WordTokenizer
            tokenizer = WordTokenizer(text)
        else:
            tokenizer = CharacterTokenizer(text)



        model = GPT(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            block_size=block_size,
            num_heads=num_heads,
            num_blocks=num_blocks,
            use_swiglu=True,
            use_rope=True
        )
        model.load_state_dict(state_dict)
    else:
        tokenizer = CharacterTokenizer(text)
        model = GPT(vocab_size=tokenizer.vocab_size, embed_dim=128, block_size=64, num_heads=4, num_blocks=3)

    model.to(DEVICE)
    model.eval()


@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    prompt = data.get('prompt', 'ROMEO:').strip()
    
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    
    completed_ids = generate_text(
        model=model,
        idx=prompt_ids,
        max_new_tokens=100,
        block_size=block_size,
        strategy="sample",
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.2
    )


    completion_text = tokenizer.decode(completed_ids[0].tolist())
    return jsonify({'completion': completion_text})



if __name__ == '__main__':
    load_model()
    print("Launching Flask Web UI server at http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
