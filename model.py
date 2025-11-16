import tensorflow as tf
from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image

# Define the class names in the correct order
CLASS_NAMES = [
    'Acitinic Keratosis', 'Basal Cell Carcinoma', 'Dermatofibroma', 'Nevus', 
    'Pigmented Benign Keratosis', 'Seborrheic Keratosis', 
    'Squamous Cell Carcinoma', 'Vascular Lesion'
]

# Global model variable
model = None
model_load_error = None

def load_model():
    """Load the model from Hugging Face Hub."""
    global model, model_load_error
    if model is None:
        model_load_error = None
        print("Loading model from Hugging Face Hub...")
        try:
            from huggingface_hub import snapshot_download
            import os
            # Download the entire model repository
            model_dir = snapshot_download(
                repo_id="Arko007/skin-disease-detector-ai",
                cache_dir=None
            )
            print(f"Model downloaded to: {model_dir}")
            
            # List files in the directory to debug
            if os.path.exists(model_dir):
                print(f"Files in model directory: {os.listdir(model_dir)}")
            
            # Try loading the model - it might be saved as saved_model format
            try:
                model = tf.keras.models.load_model(model_dir)
                print("Model loaded successfully using tf.keras.models.load_model!")
            except Exception as e1:
                print(f"First load attempt failed: {e1}")
                # Try loading as SavedModel
                try:
                    model = tf.saved_model.load(model_dir)
                    print("Model loaded successfully as SavedModel!")
                except Exception as e2:
                    print(f"SavedModel load failed: {e2}")
                    # Try looking for specific model files
                    model_files = [f for f in os.listdir(model_dir) if f.endswith('.h5') or f.endswith('.keras')]
                    if model_files:
                        model_path = os.path.join(model_dir, model_files[0])
                        print(f"Trying to load from: {model_path}")
                        # Try loading with safe_mode=False (Keras 3 feature)
                        try:
                            # Try tf.keras first
                            model = tf.keras.models.load_model(model_path, safe_mode=False)
                            print("Model loaded successfully with safe_mode=False!")
                        except TypeError:
                            # safe_mode parameter might not exist in older versions
                            try:
                                model = tf.keras.models.load_model(model_path, compile=False)
                                print("Model loaded successfully with compile=False!")
                            except Exception as e3:
                                print(f"Load with compile=False failed: {e3}")
                                # Try standalone keras
                                try:
                                    import keras
                                    model = keras.models.load_model(model_path, safe_mode=False)
                                    print("Model loaded successfully using standalone Keras!")
                                except Exception as e4:
                                    raise Exception(f"All loading methods failed. Last error: {e4}")
                        except Exception as e3:
                            print(f"Load with safe_mode=False failed: {e3}")
                            # Try with compile=False
                            try:
                                model = tf.keras.models.load_model(model_path, compile=False)
                                print("Model loaded successfully with compile=False!")
                            except Exception as e4:
                                # Try standalone keras as last resort
                                try:
                                    import keras
                                    model = keras.models.load_model(model_path, safe_mode=False)
                                    print("Model loaded successfully using standalone Keras!")
                                except Exception as e5:
                                    raise Exception(f"All loading methods failed. Last error: {e5}")
                    else:
                        raise Exception(f"Could not find model file. Available files: {os.listdir(model_dir)}")
                        
        except Exception as e:
            import traceback
            error_msg = str(e)
            error_trace = traceback.format_exc()
            print(f"Error loading model: {error_msg}")
            print(error_trace)
            model_load_error = error_msg
            model = None
    return model

def get_model():
    """Get the loaded model."""
    return model

def get_model_error():
    """Get the model loading error message."""
    return model_load_error

def preprocess_image(image, img_size=512):
    """Preprocesses an image (PIL Image object) for the model."""
    img = image.convert('RGB')
    img = img.resize((img_size, img_size))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.cast(img_array, tf.float32) / 255.0
    return img_array

def predict(image):
    """Runs inference on a single image (PIL Image object)."""
    if model is None:
        raise Exception("Model not loaded")
    
    processed_image = preprocess_image(image)
    
    # Handle both Keras models and SavedModel formats
    if hasattr(model, 'predict'):
        # Keras model
        predictions = model.predict(processed_image, verbose=0)
    else:
        # SavedModel format - call it directly
        predictions = model(processed_image)
        # Convert to numpy if it's a tensor
        if hasattr(predictions, 'numpy'):
            predictions = predictions.numpy()
    
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    predicted_class_name = CLASS_NAMES[predicted_class_index]
    confidence = float(np.max(predictions, axis=1)[0])
    
    return predicted_class_name, confidence

