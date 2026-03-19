import gradio as gr
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from gtts import gTTS
from transformers import pipeline

# ===============================
# Speech-to-Text (Whisper Transformer)
# ===============================
stt = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base"
)

# ===============================
# AUDIO REPRESENTATIONS
# ===============================
def plot_waveform(audio_path):
    y, sr = librosa.load(audio_path)
    fig, ax = plt.subplots()
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title("Waveform (Audio Representation)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")
    return fig

def plot_spectrogram(audio_path):
    y, sr = librosa.load(audio_path)
    spec = librosa.feature.melspectrogram(y=y, sr=sr)
    spec_db = librosa.power_to_db(spec, ref=np.max)
    fig, ax = plt.subplots()
    img = librosa.display.specshow(spec_db, sr=sr, x_axis="time", y_axis="mel", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Spectrogram (Frequency vs Time)")
    return fig

# ===============================
# Text-to-Speech (gTTS)
# ===============================
def text_to_speech(text):
    tts = gTTS(text=text, lang="en")
    output_path = "generated_speech.mp3"
    tts.save(output_path)
    return output_path

# ===============================
# Speech-to-Text (STT)
# ===============================
def speech_to_text(audio):
    result = stt(audio)
    return result["text"]

# ===============================
# GRADIO INTERFACE
# ===============================
with gr.Blocks() as demo:
    gr.Markdown("# 🎧 GROUP 4 – Speech & Audio Generation (Generative AI)")
    gr.Markdown("Text-to-Speech & Speech-to-Text Demo using gTTS and Whisper Transformer")

    with gr.Tab("🔊 Text-to-Speech (TTS)"):
        text_input = gr.Textbox(label="Enter text", value="Hello, this is a speech generation demo using generative AI.")
        audio_output = gr.Audio(label="Generated Speech", type="filepath")
        gr.Button("Generate Speech").click(text_to_speech, inputs=text_input, outputs=audio_output)

    with gr.Tab("📝 Speech-to-Text (STT)"):
        audio_input = gr.Audio(label="Upload or record audio", type="filepath")
        text_output = gr.Textbox(label="Transcribed Text")
        gr.Button("Transcribe Audio").click(speech_to_text, inputs=audio_input, outputs=text_output)

    with gr.Tab("📊 Audio Representations"):
        audio_vis = gr.Audio(label="Upload audio for visualization", type="filepath")
        waveform_plot = gr.Plot(label="Waveform")
        spectrogram_plot = gr.Plot(label="Spectrogram")
        audio_vis.change(plot_waveform, audio_vis, waveform_plot)
        audio_vis.change(plot_spectrogram, audio_vis, spectrogram_plot)

demo.launch()