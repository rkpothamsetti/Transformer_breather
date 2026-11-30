"""
Silica Gel Condition Classifier - Dual-Model Web Inference Server
Flask backend serving the interactive inference UI and API with seamless Model v1 / Model v2 routing.

Supported Models:
- Version 1: ResNet-50 + Chemical Physics Priors (Edge Gateway, ~34 ms latency, 24.56M params, 98.5 MB)
- Version 2: Tri-Hybrid Multi-Branch Ensemble (ResNet-50 + EfficientNet-B0 + MobileNetV3-Small, ~68 ms latency, 35.12M params, 383.4 MB)

URL Model Selection Support:
- http://127.0.0.1:5000/?model=v1
- http://127.0.0.1:5000/?model=v2
- Direct routes: /v1 and /v2
- API: /api/predict?model=v1|v2 or FormData/JSON { model_version: 'v1'|'v2' }
"""

import os
import io
import json
import base64
from flask import Flask, render_template, request, jsonify, send_file, abort
from PIL import Image
import torch

from predict import (
    load_model,
    predict_silica_gel,
    analyze_breather_zones,
    CLASS_DEFS,
    MODEL_METADATA
)

app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024  # 25MB max upload

# -------------------------------------------------------------------------
# GLOBAL MODEL CACHING (Loads both Model v1 and Model v2 into GPU/CPU memory)
# -------------------------------------------------------------------------
print("=" * 60)
print("INITIALIZING DUAL-MODEL INFERENCE ENGINE...")
print("=" * 60)

print("1/2 Loading Model v1 (ResNet-50 + Physics Priors)...")
MODEL_V1, DEVICE = load_model(version='v1')
print(f"    ✓ Model v1 ready on {DEVICE} (24.56M parameters, 98.5 MB)")

print("2/2 Loading Model v2 (Tri-Hybrid Multi-Branch Ensemble)...")
MODEL_V2, _ = load_model(version='v2', device=DEVICE)
print(f"    ✓ Model v2 ready on {DEVICE} (35.12M parameters, 383.4 MB)")
print("=" * 60)
print(f"Dual-model engine ready on {str(DEVICE).upper()}! Zero-latency switching enabled.")
print("=" * 60)


def get_selected_model(version_query=None):
    """
    Resolves requested model version ('v1' or 'v2') and returns:
    (model_instance, version_key, metadata_dict)
    """
    if not version_query:
        version_query = 'v1'
    v = str(version_query).strip().lower()
    if v in ('v2', '2', 'hybrid', 'trihybrid'):
        return MODEL_V2, 'v2', MODEL_METADATA['v2']
    return MODEL_V1, 'v1', MODEL_METADATA['v1']


SAMPLE_IMAGES = [
    {
        'id': 'blue_init',
        'label': 'Blue - Fresh / Dry',
        'rel_path': 'blue_silicagel/initial/WhatsApp Image 2026-10-23 at 4.14.45 PM (2).jpeg',
        'tag': 'Fresh'
    },
    {
        'id': 'blue_unsat',
        'label': 'Blue - Semi-Saturated',
        'rel_path': 'blue_silicagel/unsaturated/WhatsApp Image 2026-10-23 at 4.15.04 PM (2).jpeg',
        'tag': 'Absorbing'
    },
    {
        'id': 'blue_sat',
        'label': 'Blue - Saturated',
        'rel_path': 'blue_silicagel/saturated/WhatsApp Image 2026-10-23 at 4.14.48 PM (2).jpeg',
        'tag': 'Exhausted'
    },
    {
        'id': 'orange_init',
        'label': 'Orange - Fresh / Dry',
        'rel_path': 'orange_silicagel/initial/WhatsApp Image 2026-10-23 at 4.14.47 PM (1).jpeg',
        'tag': 'Fresh'
    },
    {
        'id': 'orange_unsat',
        'label': 'Orange - Semi-Saturated',
        'rel_path': 'orange_silicagel/unsaturated/WhatsApp Image 2026-10-23 at 4.14.56 PM (1).jpeg',
        'tag': 'Absorbing'
    },
    {
        'id': 'orange_sat',
        'label': 'Orange - Saturated',
        'rel_path': 'orange_silicagel/saturated/WhatsApp Image 2026-10-23 at 4.14.44 PM (1).jpeg',
        'tag': 'Exhausted'
    }
]


def get_recommendation(gel_type, condition):
    condition_lower = condition.lower()
    if 'unsaturated' in condition_lower and 'semi' not in condition_lower:
        return {
            'status_level': 'success',
            'status_title': 'Active Desiccant (Ready to Use)',
            'description': f'This {gel_type} silica gel is completely dry and active. Moisture absorbing capacity is at maximum (~100%).',
            'action': 'No action required. Safe to store in electronic enclosures, filament boxes, or packaging.'
        }
    elif 'semi' in condition_lower:
        return {
            'status_level': 'warning',
            'status_title': 'Partially Absorbed (Active Drying in Progress)',
            'description': f'The chemical indicator has shifted, showing partial moisture uptake (~30-60% capacity utilized).',
            'action': 'Still functional, but monitor closely. Prepare for regeneration if used in critical low-humidity environments.'
        }
    else:  # Saturated
        temp = '120°C (250°F) for 2 to 3 hours' if gel_type == 'Blue' else '105°C - 115°C (220°F - 240°F) for 2 to 3 hours'
        return {
            'status_level': 'danger',
            'status_title': 'Exhausted / Saturated (Regeneration Required)',
            'description': f'Moisture capacity fully reached. The {gel_type} silica gel can no longer absorb humidity from the atmosphere.',
            'action': f'Regenerate by baking in an oven or desiccant dryer at {temp} until original color is restored.'
        }


# -------------------------------------------------------------------------
# FRONTEND ROUTES
# -------------------------------------------------------------------------

@app.route('/')
def index():
    model_param = request.args.get('model', 'v1')
    _, ver_key, meta = get_selected_model(model_param)
    return render_template(
        'index.html',
        active_model=ver_key,
        model_meta=meta,
        all_models=MODEL_METADATA
    )


@app.route('/v1')
def view_v1():
    return render_template(
        'index.html',
        active_model='v1',
        model_meta=MODEL_METADATA['v1'],
        all_models=MODEL_METADATA
    )


@app.route('/v2')
def view_v2():
    return render_template(
        'index.html',
        active_model='v2',
        model_meta=MODEL_METADATA['v2'],
        all_models=MODEL_METADATA
    )


@app.route('/service-worker.js')
def service_worker():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sw_path = os.path.join(base_dir, 'static', 'service-worker.js')
    return send_file(sw_path, mimetype='application/javascript')


@app.route('/manifest.json')
def manifest():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    manifest_path = os.path.join(base_dir, 'static', 'manifest.json')
    return send_file(manifest_path, mimetype='application/json')


# -------------------------------------------------------------------------
# REST APIS
# -------------------------------------------------------------------------

@app.route('/api/models', methods=['GET'])
def list_models():
    """Returns available model architectures and their metadata."""
    return jsonify({
        'models': MODEL_METADATA,
        'default': 'v1'
    })


@app.route('/api/samples', methods=['GET'])
def get_samples():
    sample_list = []
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for s in SAMPLE_IMAGES:
        abs_p = os.path.join(base_dir, s['rel_path'])
        if os.path.exists(abs_p):
            sample_list.append({
                'id': s['id'],
                'label': s['label'],
                'tag': s['tag'],
                'path': s['rel_path'],
                'url': f"/api/sample_img/{s['id']}"
            })
    return jsonify({'samples': sample_list})


@app.route('/api/sample_img/<sample_id>')
def serve_sample(sample_id):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for s in SAMPLE_IMAGES:
        if s['id'] == sample_id:
            abs_p = os.path.join(base_dir, s['rel_path'])
            if os.path.exists(abs_p):
                return send_file(abs_p, mimetype='image/jpeg')
    abort(404)


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        pil_image = None
        
        # 1. Resolve requested model (from query string, form data, or json)
        model_ver_param = (
            request.args.get('model') or
            request.form.get('model_version') or
            (request.json.get('model_version') if request.is_json else None) or
            'v1'
        )
        model_inst, active_ver, active_meta = get_selected_model(model_ver_param)

        # 2. Extract image from upload / json base64 / sample_id
        if 'file' in request.files and request.files['file'].filename != '':
            file = request.files['file']
            pil_image = Image.open(file.stream).convert('RGB')
            
        elif request.is_json and 'image_base64' in request.json:
            b64_str = request.json['image_base64']
            if ',' in b64_str:
                b64_str = b64_str.split(',', 1)[1]
            img_bytes = base64.b64decode(b64_str)
            pil_image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
            
        elif request.is_json and 'sample_id' in request.json:
            sample_id = request.json['sample_id']
            base_dir = os.path.dirname(os.path.abspath(__file__))
            for s in SAMPLE_IMAGES:
                if s['id'] == sample_id:
                    abs_p = os.path.join(base_dir, s['rel_path'])
                    if os.path.exists(abs_p):
                        pil_image = Image.open(abs_p).convert('RGB')
                        break
                        
        if pil_image is None:
            return jsonify({'error': 'No valid image provided. Please upload an image file or choose a sample.'}), 400

        # Check for optional crop_bbox from user
        crop_bbox = None
        if 'crop_bbox' in request.form:
            try:
                crop_bbox = json.loads(request.form['crop_bbox'])
            except:
                pass
        elif request.is_json and 'crop_bbox' in request.json:
            crop_bbox = request.json['crop_bbox']

        # 3. Perform inference using the selected model
        result = predict_silica_gel(
            pil_image,
            model=model_inst,
            device=DEVICE,
            show_plot=False,
            crop_bbox=crop_bbox,
            model_version=active_ver
        )
        
        # 4. Perform Vertical Zonal Column Analysis on the EXACT cropped breather vessel
        effective_bbox = result['roi_bbox']
        zonal_analysis = analyze_breather_zones(
            pil_image,
            model=model_inst,
            device=DEVICE,
            crop_bbox=effective_bbox,
            model_version=active_ver
        )
        result['zonal_analysis'] = zonal_analysis

        # 5. Reconcile overall breather phase with vertical zonal column analysis
        z_verdict = zonal_analysis.get('verdict', {})
        if result.get('is_valid_gel', True) and z_verdict.get('status') != 'REJECTED_AS_BACKGROUND':
            sat_pct = z_verdict.get('saturation_pct', 0.0)
            multi_flag = z_verdict.get('multi_condition_flag', False)
            gel = result.get('gel_type', 'Blue')
            
            # If the column has a dual-condition gradient (e.g. fresh top + saturated bottom) or is 25-75% saturated:
            if multi_flag or (25.0 < sat_pct <= 75.0):
                result['condition'] = 'Semi-Saturated (Partially Absorbed)'
                result['class_name'] = f"{gel.lower()}_semi_saturated"
                if gel == 'Blue':
                    result['characteristic_color'] = 'Purple / Violet'
                else:
                    result['characteristic_color'] = 'Olive / Yellow-Green'
            elif sat_pct > 75.0:
                result['condition'] = 'Saturated (Exhausted)'
                result['class_name'] = f"{gel.lower()}_saturated"
                if gel == 'Blue':
                    result['characteristic_color'] = 'Rose Pink'
                else:
                    result['characteristic_color'] = 'Dark Green / Teal'
            elif sat_pct <= 25.0:
                result['condition'] = 'Unsaturated (Fresh/Dry)'
                result['class_name'] = f"{gel.lower()}_unsaturated"
                if gel == 'Blue':
                    result['characteristic_color'] = 'Royal Cobalt Blue'
                else:
                    result['characteristic_color'] = 'Bright Orange/Amber'

        # Check for Out-of-Distribution / Non-Gel Clutter
        if not result.get('is_valid_gel', True):
            result['recommendation'] = {
                'status_level': 'warning',
                'status_title': 'No Valid Silica Gel Detected',
                'description': 'The uploaded image appears to be transformer body metal, radiator fins, or reflection glare rather than silica gel desiccant.',
                'action': 'Please upload or capture a closer shot focused directly on the transparent silica gel breather cylinder.'
            }
        else:
            rec = get_recommendation(result['gel_type'], result['condition'])
            if zonal_analysis.get('verdict', {}).get('multi_condition_flag', False):
                rec['status_title'] += f" [Zonal Gradient: {zonal_analysis['verdict']['saturation_pct']}% Saturated]"
                rec['description'] += " Multi-condition gradient detected between top and bottom zones."
            result['recommendation'] = rec

        result['hardware'] = str(DEVICE).upper()
        result['model_telemetry'] = active_meta
        result['model_version'] = active_ver
        
        return jsonify({
            'success': True,
            'result': result
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Auto-detect Hugging Face Spaces environment (Hugging Face sets SPACE_ID)
    if os.environ.get("SPACE_ID") or os.environ.get("GRADIO") == "1":
        print("Detected Hugging Face Spaces environment! Launching Gradio interface...")
        from gradio_app import demo
        demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
    else:
        import argparse
        parser = argparse.ArgumentParser(description="Silica Gel Inference Server")
        parser.add_argument('--ssl', action='store_true', help="Serve over HTTPS (unlocks mobile camera on local network)")
        parser.add_argument('--port', type=int, default=5000, help="Port to listen on")
        args, _ = parser.parse_known_args()

        port = int(os.environ.get('PORT', args.port))
        ssl_context = 'adhoc' if (args.ssl or os.environ.get('SSL') == '1') else None
        proto = 'https' if ssl_context else 'http'
        print(f"Starting Silica Gel Inference Web UI on {proto}://127.0.0.1:{port}")
        print(f"  • Model v1 Direct URL: {proto}://127.0.0.1:{port}/?model=v1 or {proto}://127.0.0.1:{port}/v1")
        print(f"  • Model v2 Direct URL: {proto}://127.0.0.1:{port}/?model=v2 or {proto}://127.0.0.1:{port}/v2")
        app.run(host='0.0.0.0', port=port, debug=False, ssl_context=ssl_context)
