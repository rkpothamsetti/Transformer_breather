"""
Automated Remote Transformer Breather Monitoring Framework
Hugging Face Spaces - Gradio Application Entry Point

Supports:
- Model v1: ResNet-50 + Chemical Physics Priors (Edge Gateway)
- Model v2: Tri-Hybrid Multi-Branch Ensemble (Server R&D)
- Multi-spectral breather vessel localization
- Foreground chemical colorimetry
- 3-tier vertical column slicing and saturation index
"""

import os
import io
import base64
import torch
import numpy as np
from PIL import Image
import gradio as gr

from predict import (
    load_model,
    predict_silica_gel,
    analyze_breather_zones,
    MODEL_METADATA,
    CLASS_DEFS
)

try:
    import spaces
except ImportError:
    class spaces:
        @staticmethod
        def GPU(func=None, **kwargs):
            if func is None:
                return lambda f: f
            return func

# -------------------------------------------------------------------------
# INITIALIZE MODELS ON COMPUTE DEVICE (ZeroGPU assigns CUDA dynamically)
# -------------------------------------------------------------------------
print("Loading models into memory (CPU base placement for ZeroGPU)...")
MODEL_V1, _ = load_model(version='v1', device='cpu')
MODEL_V2, _ = load_model(version='v2', device='cpu')
print("Both models loaded successfully into memory!")


@spaces.GPU
def diagnose_breather(image, model_choice):
    if image is None:
        return (
            None,
            {},
            "No Image Provided",
            "--",
            "--",
            "### Please upload a photo of a transformer breather."
        )

    # 1. Resolve selected model
    if "v2" in str(model_choice).lower():
        active_model = MODEL_V2
        active_version = "v2"
        meta = MODEL_METADATA["v2"]
    else:
        active_model = MODEL_V1
        active_version = "v1"
        meta = MODEL_METADATA["v1"]

    compute_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    active_model = active_model.to(compute_device)

    # 2. Run prediction pipeline
    result = predict_silica_gel(
        image,
        model=active_model,
        device=compute_device,
        show_plot=False,
        model_version=active_version
    )

    # 3. Run 3-tier zonal column slicing
    zonal = analyze_breather_zones(
        image,
        model=active_model,
        device=compute_device,
        crop_bbox=result["roi_bbox"],
        model_version=active_version
    )

    # 4. Extract cropped container image
    cropped_b64 = result.get("cropped_container_b64")
    if cropped_b64:
        img_bytes = base64.b64decode(cropped_b64)
        cropped_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    else:
        cropped_pil = image

    # 5. Format probability dictionary for gr.Label
    probs_dict = {
        f"{c['gel']} - {c['condition']}": round(result['all_probabilities'][c['name']] / 100.0, 3)
        for c in CLASS_DEFS
    }

    # 6. Reconcile Phase
    is_valid = result.get("is_valid_gel", True)
    if not is_valid:
        gel_type_str = "No Valid Silica Gel"
        phase_str = "Background / Clutter"
    else:
        gel_type_str = f"{result['gel_type']} Silica Gel"
        phase_str = result["condition"]

    color_str = f"{result['characteristic_color']} ({result['dominant_color']['hex']})"

    # 7. Format Zonal Diagnostics Markdown Report
    z_verdict = zonal.get("verdict", {})
    sat_pct = z_verdict.get("saturation_pct", 0.0)
    multi_flag = z_verdict.get("multi_condition_flag", False)
    status_text = z_verdict.get("status", "NORMAL")

    zones = zonal.get("zones", [])
    top_z = zones[0] if len(zones) > 0 else {}
    mid_z = zones[1] if len(zones) > 1 else {}
    bot_z = zones[2] if len(zones) > 2 else {}

    diagnostics_md = f"""
### 📊 3-Tier Vertical Zonal Slicing & Diagnostics
* **Active Model:** `{meta['name']}` ({meta['parameters']}, {meta['latency']})
* **Overall Saturation:** **{sat_pct:.1f}%** ({status_text})
* **Gradient Warning:** {'⚡ **Multi-Condition Gradient Detected!** (Top is fresh while bottom is saturated)' if multi_flag else 'Uniform saturation throughout.'}

| Breather Cylinder Zone | Moisture State | Confidence |
| :--- | :--- | :--- |
| **Top Zone (Inlet Front to Conservator)** | `{top_z.get('gel_type', '--')} - {top_z.get('condition', '--')}` | {top_z.get('confidence', 0)}% |
| **Middle Zone (Active Transition Bed)** | `{mid_z.get('gel_type', '--')} - {mid_z.get('condition', '--')}` | {mid_z.get('confidence', 0)}% |
| **Bottom Zone (Atmospheric Inlet Port)** | `{bot_z.get('gel_type', '--')} - {bot_z.get('condition', '--')}` | {bot_z.get('confidence', 0)}% |

> **Recommended Action:** {'Bake desiccant in an oven at 120°C for 2-3 hours to regenerate capacity.' if sat_pct > 65.0 else ('Monitor closely; prepare for scheduled desiccant replacement.' if sat_pct > 25.0 else 'Active desiccant bed in healthy condition. No action required.')}
"""

    return (
        cropped_pil,
        probs_dict,
        gel_type_str,
        phase_str,
        color_str,
        diagnostics_md
    )


# -------------------------------------------------------------------------
# GRADIO BLOCKS USER INTERFACE
# -------------------------------------------------------------------------
custom_css = """
body { background-color: #0b1329 !important; color: #f8fafc !important; }
.gradio-container { max-width: 950px !important; margin: auto !important; }
"""

with gr.Blocks(title="Transformer Breather Monitor", css=custom_css, theme=gr.themes.Soft(primary_hue="sky", neutral_hue="slate")) as demo:
    gr.Markdown(
        """
        # ⚡ Automated Remote Transformer Breather Monitoring Framework
        ### Physics-Guided Deep Learning & 3-Tier Zonal Moisture Gradient Diagnostics
        Upload an in-service power transformer breather photograph to isolate the glass vessel, reject sunlight glare, and diagnose moisture saturation across 3 vertical column tiers.
        """
    )

    with gr.Row():
        model_choice = gr.Radio(
            choices=[
                "Model v1: ResNet-50 + Physics Priors (Edge Gateway, 24.6M params)",
                "Model v2: Tri-Hybrid Ensemble (Server R&D, 35.1M params)"
            ],
            value="Model v1: ResNet-50 + Physics Priors (Edge Gateway, 24.6M params)",
            label="⚡ Select Neural Architecture"
        )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="📸 Upload Breather Photo")
            btn_analyze = gr.Button("🔍 Analyze Breather Desiccant", variant="primary", size="lg")

        with gr.Column(scale=1):
            output_cropped = gr.Image(type="pil", label="🎯 Localized Breather Cylinder (ROI)")
            output_label = gr.Label(num_top_classes=3, label="Top Class Probabilities")

    gr.Markdown("### 📋 Primary Diagnostic Results")
    with gr.Row():
        out_gel = gr.Textbox(label="Gel Type", interactive=False)
        out_phase = gr.Textbox(label="Current Phase", interactive=False)
        out_color = gr.Textbox(label="Dominant Colour", interactive=False)

    out_diagnostics = gr.Markdown("Diagnostics report will appear here after analysis.")

    # Wire up button and live image upload trigger
    btn_analyze.click(
        fn=diagnose_breather,
        inputs=[input_image, model_choice],
        outputs=[output_cropped, output_label, out_gel, out_phase, out_color, out_diagnostics]
    )

    input_image.change(
        fn=diagnose_breather,
        inputs=[input_image, model_choice],
        outputs=[output_cropped, output_label, out_gel, out_phase, out_color, out_diagnostics]
    )

    # Example images
    sample_dir = os.path.join(os.path.dirname(__file__), "blue_silicagel", "initial")
    sample_img1 = os.path.join(sample_dir, "WhatsApp Image 2026-10-23 at 4.14.45 PM (2).jpeg")
    sample_img2 = os.path.join(os.path.dirname(__file__), "blue_silicagel", "saturated", "WhatsApp Image 2026-10-23 at 4.14.48 PM (2).jpeg")
    
    examples = []
    if os.path.exists(sample_img1):
        examples.append([sample_img1, "Model v1: ResNet-50 + Physics Priors (Edge Gateway, 24.6M params)"])
    if os.path.exists(sample_img2):
        examples.append([sample_img2, "Model v1: ResNet-50 + Physics Priors (Edge Gateway, 24.6M params)"])

    if examples:
        gr.Examples(
            examples=examples,
            inputs=[input_image, model_choice],
            outputs=[output_cropped, output_label, out_gel, out_phase, out_color, out_diagnostics],
            fn=diagnose_breather,
            cache_examples=False
        )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
