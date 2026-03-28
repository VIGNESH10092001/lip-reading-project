# Lip Reading AI Project

A deep learning-based lip reading application that uses CNN-LSTM architecture to predict words from lip movement sequences captured through images or webcam.

## Features

- Real-time lip reading from webcam
- Image sequence upload for prediction
- User authentication system
- Prediction history tracking
- Web-based interface built with Flask
- Support for multiple words/phrases

## Project Structure

```
lip-reading-project/
├── app.py                  # Flask web application
├── train.py               # Model training script
├── collected_data/        # Training data (image sequences)
│   ├── cat_1/            # Example: word "cat" sample 1
│   ├── cat_2/            # Example: word "cat" sample 2
│   └── ...
├── templates/            # HTML templates
├── static/              # CSS, JS, images
├── uploads/             # Temporary upload folder
├── lip_reading_model.h5 # Trained model (generated)
├── labels.json          # Class labels (generated)
└── users.json           # User data (generated)
```

## Requirements

- Python 3.7+
- TensorFlow 2.x
- OpenCV
- Flask
- NumPy
- scikit-learn

## Installation

1. Clone or download the project

2. Install required packages:
```bash
pip install tensorflow opencv-python flask numpy scikit-learn
```

## Data Collection

Organize your training data in the `collected_data/` folder:

```
collected_data/
├── word_1/
│   ├── 0.png
│   ├── 1.png
│   ├── ...
│   └── 21.png
├── word_2/
│   └── ...
```

- Each folder represents one sample of a word
- Folder naming: `{word}_{sample_number}` (e.g., `cat_1`, `cat_2`, `hello_1`)
- Each folder should contain 22 sequential grayscale images (64x64 pixels)
- Images should be numbered 0.png to 21.png

## Training the Model

Run the training script to create your lip reading model:

```bash
python train.py
```

This will:
- Load all image sequences from `collected_data/`
- Group samples by word (cat_1, cat_2 → "cat")
- Train a CNN-LSTM model
- Save the model to `lip_reading_model.h5`
- Save labels to `labels.json`

Training parameters:
- Image size: 64x64 pixels
- Sequence length: 22 frames
- Epochs: 20
- Batch size: 8
- Train/test split: 80/20

## Running the Application

Start the Flask web server:

```bash
python app.py
```

Access the application at:
- Local: http://127.0.0.1:5000
- Network: http://0.0.0.0:5000

## Usage

1. **Register/Login**: Create an account or login
2. **Dashboard**: View model status and prediction history
3. **Webcam Mode**: Capture live lip movements
4. **Upload Mode**: Upload image sequences for prediction
5. **View Results**: See predicted word with confidence scores

## Model Architecture

```
TimeDistributed CNN Layers:
- Conv2D (32 filters, 3x3) + ReLU
- MaxPooling2D (2x2)
- Conv2D (64 filters, 3x3) + ReLU
- MaxPooling2D (2x2)
- Flatten

LSTM Layer:
- 128 units

Dense Layers:
- Dense (64 units) + ReLU
- Dropout (0.5)
- Dense (num_classes) + Softmax
```

## API Endpoints

- `GET /` - Welcome page
- `GET /login` - Login page
- `GET /register` - Registration page
- `POST /api/register` - Register new user
- `POST /api/login` - User login
- `GET /logout` - User logout
- `GET /dashboard` - Main dashboard (requires login)
- `GET /webcam` - Webcam interface (requires login)
- `POST /predict` - Make prediction (requires login)
- `GET /health` - System health check
- `GET /history` - Prediction history
- `GET /stats` - Prediction statistics

## Configuration

Edit these variables in `app.py` and `train.py`:

```python
MODEL_PATH = 'lip_reading_model.h5'
LABELS_PATH = 'labels.json'
IMG_SIZE = (64, 64)
MAX_FRAMES = 22
```

## Troubleshooting

### Model always predicts the same word

**Solution**: Retrain the model with the updated `train.py` script that properly groups word samples.

### Low accuracy

- Collect more training samples per word
- Ensure consistent lighting in images
- Verify image quality and alignment
- Increase training epochs
- Add data augmentation

### Import errors

```bash
pip install --upgrade tensorflow opencv-python flask numpy scikit-learn
```

## Security Notes

⚠️ **Important**: This is a demo application. For production:
- Hash passwords (use bcrypt or similar)
- Use environment variables for secret keys
- Add HTTPS support
- Implement proper session management
- Add CSRF protection

## Future Improvements

- [ ] Real-time webcam prediction
- [ ] Data augmentation during training
- [ ] Model optimization for faster inference
- [ ] Support for longer phrases/sentences
- [ ] Mobile app integration
- [ ] Password hashing and security improvements
- [ ] Export predictions to CSV
- [ ] Multi-language support

## License

This project is for educational purposes.

## Credits

Built with TensorFlow, OpenCV, and Flask.
