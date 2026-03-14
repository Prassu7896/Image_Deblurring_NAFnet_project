import os
import torch
import numpy as np
import cv2
import base64
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from basicsr.models import create_model
from basicsr.utils import img2tensor, tensor2img
from basicsr.utils.options import parse

app = Flask(__name__, static_url_path='', static_folder='static')
CORS(app)

# Load models
MODELS = {}

def load_models():
    print("Loading NAFNet models (width32 for performance)...")
    configs = {
        "denoise": "options/test/SIDD/NAFNet-width32.yml",
        "deblur": "options/test/GoPro/NAFNet-width32.yml"
    }
    
    for name, config_path in configs.items():
        opt = parse(config_path, is_train=False)
        opt['dist'] = False
        opt['num_gpu'] = 0  # Default to CPU
        if torch.cuda.is_available():
             opt['num_gpu'] = torch.cuda.device_count()
        
        model = create_model(opt)
        MODELS[name] = model
        print(f"Model {name} loaded.")

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/process', methods=['POST'])
def process():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    task = request.form.get('task', 'denoise')
    if task not in MODELS:
        return jsonify({"error": "Invalid task"}), 400
    
    file = request.files['image']
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Preprocess
    img_t = img2tensor(img / 255., bgr2rgb=False, float32=True).unsqueeze(0)
    
    # Inference with optimization
    model = MODELS[task]
    model.feed_data(data={'lq': img_t})
    
    with torch.inference_mode():
        model.test()
    
    visuals = model.get_current_visuals()
    sr_img = tensor2img([visuals['result']])
    
    # Encode to base64
    _, buffer = cv2.imencode('.png', cv2.cvtColor(sr_img, cv2.COLOR_RGB2BGR))
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        "result": f"data:image/png;base64,{img_base64}"
    })

if __name__ == '__main__':
    load_models()
    app.run(host='0.0.0.0', port=5000, debug=False)
