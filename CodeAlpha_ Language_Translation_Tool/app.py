import gradio as gr
from deep_translator import GoogleTranslator
from gtts import gTTS

languages = {
    "English": "en",
    "Urdu": "ur",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
    "Arabic": "ar",
    "Hindi": "hi"
}

def translate_text(text, source, target):
    translated = GoogleTranslator(
        source=languages[source],
        target=languages[target]
    ).translate(text)
    return translated

def text_to_speech(text):
    tts = gTTS(text)
    tts.save("output.mp3")
    return "output.mp3"

with gr.Blocks() as demo:
    gr.Markdown("## 🌍 Language Translation Tool")

    text_input = gr.Textbox(label="Enter Text")

    with gr.Row():
        source_lang = gr.Dropdown(
            choices=list(languages.keys()),
            value="English",
            label="Source Language"
        )
        target_lang = gr.Dropdown(
            choices=list(languages.keys()),
            value="Urdu",
            label="Target Language"
        )

    translate_btn = gr.Button("Translate")

    output_text = gr.Textbox(label="Translated Text")
    audio_output = gr.Audio(label="Text to Speech")

    translate_btn.click(
        fn=translate_text,
        inputs=[text_input, source_lang, target_lang],
        outputs=output_text
    )

    output_text.change(
        fn=text_to_speech,
        inputs=output_text,
        outputs=audio_output
    )

demo.launch()
