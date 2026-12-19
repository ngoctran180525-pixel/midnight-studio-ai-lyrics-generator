
import os
import json
import pickle
import tempfile
import numpy as np
import tensorflow as tf
import gradio as gr

from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# 1. LOAD MODEL AND CONFIGURATION
# ==========================================

required = [
    "best_lyric_model.keras",
    "best_tokenizer.pkl",
    "generation_config.json"
]

for name in required:
    if not os.path.isfile(name):
        raise FileNotFoundError(f"Missing file: {name}")

model = tf.keras.models.load_model(
    "best_lyric_model.keras",
    compile=False
)

with open("best_tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("generation_config.json", "r") as f:
    config = json.load(f)

SEQ_LENGTH = int(config["seq_length"])

print("Model loaded successfully!")
print("Gradio:", gr.__version__)
print("Sequence length:", SEQ_LENGTH)

# ==========================================
# 2. LYRICS GENERATION
# ==========================================

def generate_lyrics(seed_text, num_words=60,
                    temperature=0.9, top_k=50):

    if not seed_text or not seed_text.strip():
        return "Please enter your starting lyrics."

    result = seed_text.strip()
    generated_ids = []
    penalty = 1.2

    for _ in range(int(num_words)):

        tokens = tokenizer.texts_to_sequences([result])[0]

        tokens = pad_sequences(
            [tokens],
            maxlen=SEQ_LENGTH,
            padding="pre",
            truncating="pre"
        )

        probs = model.predict(tokens, verbose=0)[0].copy()
        probs[:2] = 0

        for token_id in set(generated_ids[-10:]):
            probs[token_id] /= penalty

        k = max(1, min(int(top_k), len(probs) - 2))
        top_ids = np.argsort(probs)[-k:]
        top_probs = probs[top_ids]

        logits = np.log(top_probs + 1e-9) / float(temperature)
        logits -= logits.max()

        weights = np.exp(logits)
        weights /= weights.sum()

        next_id = int(np.random.choice(top_ids, p=weights))
        next_word = tokenizer.index_word.get(next_id, "")

        if not next_word:
            break

        generated_ids.append(next_id)
        result += " " + next_word

    return result

# ==========================================
# 3. THEME AND CSS
# ==========================================

theme = gr.themes.Soft(
    primary_hue="purple",
    secondary_hue="pink",
    neutral_hue="slate"
)

custom_css = """
.gradio-container {
    max-width: 1180px !important;
    margin: auto !important;
    background: #101426 !important;
    color: #f5f3ff !important;
}

body {
    background: #101426 !important;
}

#hero {
    background: linear-gradient(135deg, #222546, #402657);
    border: 1px solid #544574;
    border-radius: 22px;
    padding: 32px;
    margin-bottom: 20px;
}

#hero h1 {
    font-size: 38px !important;
    color: #ffffff !important;
    font-weight: 800;
    letter-spacing: -1px;
}

#hero p {
    color: #d3cce6 !important;
    font-size: 15px;
}

.studio-panel {
    background: #1a2035 !important;
    border: 1px solid #353853 !important;
    border-radius: 18px !important;
    padding: 22px !important;
}

.studio-panel label {
    color: #e9e4ff !important;
}

#generate-btn {
    background: linear-gradient(90deg, #7c3aed, #d946a5);
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: bold !important;
    min-height: 50px;
}

#generate-btn:hover {
    filter: brightness(1.12);
}

#lyrics-box textarea {
    font-size: 16px !important;
    line-height: 1.9 !important;
}

#footer-note {
    text-align: center;
    color: #a9a4be;
    padding: 18px;
}
"""

# ==========================================
# 4. APPLICATION FUNCTIONS
# ==========================================

def run_studio(seed, length, temperature, top_k, music):

    if not seed or not seed.strip():
        return "", music, None, "Please enter starting lyrics."

    lyrics = generate_lyrics(
        seed_text=seed,
        num_words=int(length),
        temperature=float(temperature),
        top_k=int(top_k)
    )

    path = os.path.join(
        tempfile.mkdtemp(),
        "generated_lyrics.txt"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(lyrics)

    return lyrics, music, path, "Lyrics generated successfully!"


def clear_studio():
    return "", 60, 0.9, 50, None, "", None, None, "Ready to create."

# ==========================================
# 5. GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="Midnight Studio | AI Lyrics Generator"
) as demo:

    gr.HTML("""
    <div style="color:#d8b4fe;letter-spacing:3px;
                font-weight:700;margin-bottom:10px">
        ✦ MIDNIGHT STUDIO / AI MUSIC LAB
    </div>
    """)

    with gr.Group(elem_id="hero"):
        gr.Markdown("""
# Turn your thoughts into lyrics.

Create original lyric drafts using a trained
**Simple RNN model**, then pair them with
your own instrumental soundtrack.

**AI Writing · Music Player · Lyrics Export**
        """)

    with gr.Row(equal_height=False):

        with gr.Column(scale=1, elem_classes="studio-panel"):

            gr.Markdown("### ✍️ 01 / CREATE")

            seed_input = gr.Textbox(
                label="Starting Lyrics",
                placeholder="Under the quiet stars...",
                value="Under the quiet stars I dream of tomorrow",
                lines=3
            )

            word_slider = gr.Slider(
                minimum=20,
                maximum=150,
                value=60,
                step=10,
                label="Lyrics Length (Tokens)"
            )

            with gr.Accordion(
                "Advanced Generation Settings",
                open=False
            ):

                temperature_input = gr.Slider(
                    0.5, 1.3,
                    value=0.9,
                    step=0.1,
                    label="Creativity / Temperature"
                )

                topk_input = gr.Slider(
                    10, 100,
                    value=50,
                    step=10,
                    label="Top-k Sampling"
                )

            music_input = gr.Audio(
                label="Upload Instrumental (MP3 / WAV)",
                sources=["upload"],
                type="filepath"
            )

            generate_btn = gr.Button(
                "✦ GENERATE LYRICS",
                variant="primary",
                elem_id="generate-btn"
            )

            clear_btn = gr.Button(
                "Clear Workspace",
                variant="secondary"
            )

        with gr.Column(scale=1, elem_classes="studio-panel"):

            gr.Markdown("### 🎼 02 / YOUR CREATION")

            lyrics_output = gr.Textbox(
                label="Generated Lyrics",
                placeholder="Your AI-generated lyrics will appear here...",
                lines=14,
                elem_id="lyrics-box",
                interactive=False
            )

            music_player = gr.Audio(
                label="Instrumental Player",
                interactive=False
            )

            download_output = gr.File(
                label="Download Lyrics (.txt)",
                interactive=False
            )

            status_output = gr.Textbox(
                label="Status",
                value="Ready to create.",
                interactive=False
            )

    gr.Examples(
        examples=[
            ["Under the quiet stars I dream of tomorrow"],
            ["The rain is falling on an empty street"],
            ["I remember the summer we were young"]
        ],
        inputs=[seed_input]
    )

    gr.HTML("""
    <div id="footer-note">
        MIDNIGHT STUDIO · Educational AI Project
        <div style="font-size:12px;margin-top:6px">
            Powered by Simple RNN + TensorFlow + Gradio
        </div>
    </div>
    """)

    generate_btn.click(
        fn=run_studio,
        inputs=[
            seed_input,
            word_slider,
            temperature_input,
            topk_input,
            music_input
        ],
        outputs=[
            lyrics_output,
            music_player,
            download_output,
            status_output
        ]
    )

    clear_btn.click(
        fn=clear_studio,
        inputs=[],
        outputs=[
            seed_input,
            word_slider,
            temperature_input,
            topk_input,
            music_input,
            lyrics_output,
            music_player,
            download_output,
            status_output
        ]
    )

# ==========================================
# 6. LAUNCH APPLICATION
# ==========================================

demo.queue()

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        theme=theme,
        css=custom_css
    )
