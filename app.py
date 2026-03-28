from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import json
from datetime import datetime
from functools import wraps

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

# Configuration
MODEL_PATH = 'lip_reading_model.h5'
LABELS_PATH = 'labels.json'
UPLOAD_FOLDER = 'uploads'
USERS_FILE = 'users.json'
IMG_SIZE = (64, 64)
MAX_FRAMES = 22

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and labels
model = None
class_names = []
prediction_history = []
users = {}

def load_users():
    global users
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            users = json.load(f)
    else:
        users = {}

def save_users():
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

def load_resources():
    global model, class_names
    if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        model = load_model(MODEL_PATH)
        with open(LABELS_PATH, 'r') as f:
            data = json.load(f)
            class_names = data['labels']
        print("✅ Model and labels loaded successfully")
        print(f"📊 Total classes: {len(class_names)}")
    else:
        print("⚠️ Model not found. Please train the model first using train.py")
    
    load_users()

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('welcome'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def welcome():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return render_template('welcome.html')

@app.route('/login')
def login():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/register')
def register():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return render_template('register.html')

@app.route('/api/register', methods=['POST'])
def api_register():
    data = request.get_json()
    username = data.get('username')
    email = data.get('email')
    password = data.get('password')
    
    if not username or not email or not password:
        return jsonify({'success': False, 'message': 'All fields are required'})
    
    if username in users:
        return jsonify({'success': False, 'message': 'Username already exists'})
    
    users[username] = {
        'email': email,
        'password': password,  # In production, hash this!
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    save_users()
    return jsonify({'success': True, 'message': 'Registration successful'})

@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    
    if username in users and users[username]['password'] == password:
        session['username'] = username
        return jsonify({'success': True, 'message': 'Login successful'})
    
    return jsonify({'success': False, 'message': 'Invalid username or password'})

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('welcome'))

@app.route('/dashboard')
@login_required
def dashboard():
    model_status = {
        'loaded': model is not None,
        'classes': len(class_names),
        'model_exists': os.path.exists(MODEL_PATH)
    }
    return render_template('index.html', 
                         classes=class_names, 
                         model_status=model_status,
                         history=prediction_history[-10:])

@app.route('/webcam')
@login_required
def webcam():
    return render_template('webcam.html')

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please wait for training to complete.'}), 400
    
    if 'images' not in request.files:
        return jsonify({'error': 'No images uploaded'}), 400
    
    files = request.files.getlist('images')
    
    if len(files) == 0:
        return jsonify({'error': 'Please upload at least one image'}), 400
    
    # Process images
    sequence = []
    for file in files[:MAX_FRAMES]:
        img_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, IMG_SIZE)
            img = img / 255.0
            sequence.append(img)
    
    # Pad sequence
    while len(sequence) < MAX_FRAMES:
        sequence.append(np.zeros(IMG_SIZE))
    
    # Prepare for prediction
    X = np.array([sequence[:MAX_FRAMES]])
    X = X.reshape(1, MAX_FRAMES, IMG_SIZE[0], IMG_SIZE[1], 1)
    
    # Predict
    predictions = model.predict(X, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class])
    
    # Get top 5 predictions
    top_5_indices = np.argsort(predictions[0])[-5:][::-1]
    top_5 = [
        {
            'label': class_names[i],
            'confidence': float(predictions[0][i])
        }
        for i in top_5_indices
    ]
    
    # Add to history
    prediction_history.append({
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'prediction': class_names[predicted_class],
        'confidence': confidence,
        'frames': len(files)
    })
    
    return jsonify({
        'success': True,
        'prediction': class_names[predicted_class],
        'confidence': confidence,
        'top_5': top_5,
        'frames_processed': len(files)
    })

@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'num_classes': len(class_names),
        'model_path': MODEL_PATH,
        'model_exists': os.path.exists(MODEL_PATH),
        'predictions_made': len(prediction_history)
    })

@app.route('/history')
@login_required
def history():
    return jsonify({
        'history': prediction_history[-20:]
    })

@app.route('/stats')
@login_required
def stats():
    if not prediction_history:
        return jsonify({'message': 'No predictions yet'})
    
    return jsonify({
        'total_predictions': len(prediction_history),
        'average_confidence': sum(p['confidence'] for p in prediction_history) / len(prediction_history),
        'recent': prediction_history[-5:]
    })

if __name__ == '__main__':
    load_resources()
    print("\n" + "="*60)
    print("🚀 LIP READING AI - WEB APPLICATION")
    print("="*60)
    print(f"📍 Local:   http://127.0.0.1:5000")
    print(f"🌐 Network: http://0.0.0.0:5000")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
