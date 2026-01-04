from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
from werkzeug.utils import secure_filename

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.image_caption_model_v2 import ImageCaptionModelV2
from models.action_recognition_model_v2 import ActionRecognitionModelV2

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Get the correct model paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'saved_models')

print("=" * 70)
print("AI VISION ANALYZER - V2 Backend Server")
print("=" * 70)
print(f"Base directory: {BASE_DIR}")
print(f"Model directory: {MODEL_DIR}")

# Initialize models
print("\nInitializing AI models...")
caption_model = ImageCaptionModelV2()
action_model = ActionRecognitionModelV2()

# Model paths
caption_model_dir = os.path.join(MODEL_DIR, '/models/saved_models/caption_model_v2.h5')
caption_tokenizer_path = os.path.join(MODEL_DIR, 'tokenizer_v2.pkl')
action_model_path = os.path.join(MODEL_DIR, 'action_model_v2.h5')
action_encoder_path = os.path.join(MODEL_DIR, 'label_encoder_v2.pkl')

# Load models
print(f"\nLoading caption model (ResNet50 + GRU)...")
caption_loaded = caption_model.load_pretrained_model(
    model_dir=caption_model_dir,
    tokenizer_path=caption_tokenizer_path
)

print(f"\nLoading action model (EfficientNetB0 + Attention)...")
action_loaded = action_model.load_pretrained_model(
    model_path=action_model_path,
    encoder_path=action_encoder_path
)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'version': '2.0',
        'architecture': {
            'caption': 'ResNet50 + GRU',
            'action': 'EfficientNetB0 + Attention'
        },
        'caption_model_loaded': caption_loaded,
        'action_model_loaded': action_loaded,
        'model_directory': MODEL_DIR
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            response = {}

            # Get image caption
            if caption_loaded:
                try:
                    print(f"Generating caption for: {filename}")
                    caption = caption_model.generate_caption(filepath)
                    response['caption'] = caption
                    response['caption_status'] = 'success'
                    print(f"Caption: {caption}")
                except Exception as e:
                    response['caption'] = f'Error generating caption: {str(e)}'
                    response['caption_status'] = 'error'
                    print(f"Caption error: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                response[
                    'caption'] = 'Caption model not trained yet. Please train with: python train_caption_model_v2.py'
                response['caption_status'] = 'model_not_found'

            # Get action recognition
            if action_loaded:
                try:
                    print(f"Recognizing action for: {filename}")
                    action_result = action_model.predict_action(filepath)
                    response['action'] = action_result
                    response['action_status'] = 'success'
                    print(f"Action: {action_result['action']} ({action_result['confidence'] * 100:.2f}%)")
                except Exception as e:
                    response['action'] = {
                        'action': f'Error: {str(e)}',
                        'confidence': 0.0,
                        'all_predictions': []
                    }
                    response['action_status'] = 'error'
                    print(f"Action error: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                response['action'] = {
                    'action': 'Model not trained. Please train with: python train_action_model_v2.py',
                    'confidence': 0.0,
                    'all_predictions': []
                }
                response['action_status'] = 'model_not_found'

            return jsonify(response)

        except Exception as e:
            print(f"Error processing request: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': str(e)}), 500

        finally:
            # Clean up uploaded file
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except:
                    pass

    return jsonify({'error': 'Invalid file type. Please upload JPG, PNG, or JPEG'}), 400


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("SERVER STATUS")
    print("=" * 70)
    print(f"Caption Model (ResNet50+GRU): {'✓ Loaded' if caption_loaded else '✗ Not Found'}")
    print(f"Action Model (EfficientNet+Attention): {'✓ Loaded' if action_loaded else '✗ Not Found'}")

    if not caption_loaded:
        print("\n⚠ Caption model not found. Train it with:")
        print("  python train_caption_model_v2.py")

    if not action_loaded:
        print("\n⚠ Action model not found. Train it with:")
        print("  python train_action_model_v2.py")

    print("=" * 70)
    print("\n🚀 Server running at: http://localhost:5000")
    print("📡 API Endpoint: http://localhost:5000/api/predict")
    print("💡 Health Check: http://localhost:5000/api/health")
    print("\nPress CTRL+C to stop the server")
    print("=" * 70 + "\n")

    app.run(debug=True, port=5000, host='0.0.0.0')