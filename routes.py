from flask import Blueprint, request, jsonify
from PIL import Image
import io
from model import get_model, predict, get_model_error

# Create a Blueprint for routes
bp = Blueprint('api', __name__)

@bp.route('/')
def index():
    return {'message': 'Flask app is running on port 5001'}

@bp.route('/health')
def health():
    model = get_model()
    error = get_model_error()
    response = {
        'status': 'healthy', 
        'model_loaded': model is not None
    }
    if error:
        response['model_load_error'] = error
    return response

@bp.route('/predict', methods=['POST'])
def predict_endpoint():
    """Endpoint to accept an image and return skin disease prediction."""
    model = get_model()
    
    if model is None:
        error = get_model_error()
        error_msg = 'Model not loaded'
        if error:
            error_msg += f': {error}'
        return jsonify({'error': error_msg}), 500
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No image file selected'}), 400
    
    try:
        # Read image from file stream
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Predict
        predicted_class, confidence = predict(image)
        
        return jsonify({
            'predicted_class': predicted_class,
            'confidence': confidence,
            'confidence_percentage': f"{confidence:.2%}"
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

