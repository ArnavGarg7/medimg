"""Interim local demo: python -m medimg gui. To be replaced by the new web interface."""
import os, tempfile
import gradio as gr
from .infer import DEFAULT_THRESHOLD, load_models, run_inference

_MODELS = None

def predict(image, threshold):
    global _MODELS
    if image is None:
        raise gr.Error("Upload or choose an image first.")
    if _MODELS is None:
        _MODELS = load_models()          # raises MissingWeightsError if the weights are not there
    with tempfile.TemporaryDirectory() as d:      # one private folder per request
        path = os.path.join(d, "input.png"); image.save(path)
        result, overlay = run_inference(path, models=_MODELS, threshold=threshold)
    return overlay, result["summary"]

def build_app():
    samples = sorted(os.path.join("samples", f) for f in os.listdir("samples") if f.endswith(".png")) if os.path.isdir("samples") else []
    with gr.Blocks(title="Medimg") as demo:
        gr.Markdown("# Medimg\nSkin lesion triage research prototype. **Not a medical device. It does not diagnose.**")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Dermoscopy image")
                threshold = gr.Slider(0.05, 0.95, value=DEFAULT_THRESHOLD, step=0.001, label="Threshold")
                button = gr.Button("Analyse", variant="primary")
                if samples:
                    gr.Examples([[s] for s in samples], inputs=[image], label="Held-out test images (HAM10000, CC BY-NC 4.0)")
            with gr.Column():
                overlay = gr.Image(label="Lesion outline and box"); summary = gr.Textbox(label="Report", lines=14)
        button.click(predict, [image, threshold], [overlay, summary])
    return demo

def launch(port=7860, share=False):
    load_models()                         # fail before the page opens, not on the first click
    build_app().launch(server_name="127.0.0.1", server_port=port, share=share)
