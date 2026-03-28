import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, LSTM, TimeDistributed
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import json

# Configuration
DATA_DIR = 'collected_data'
IMG_SIZE = (64, 64)
MAX_FRAMES = 22
MODEL_PATH = 'lip_reading_model.h5'
LABELS_PATH = 'labels.json'

def load_data():
    """Load image sequences and labels from collected_data"""
    X, y, labels = [], [], []
    
    folders = sorted([f for f in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, f))])
    
    # Extract unique words (remove the _number suffix)
    unique_words = sorted(list(set([folder.rsplit('_', 1)[0] for folder in folders])))
    label_map = {word: idx for idx, word in enumerate(unique_words)}
    
    print(f"Found {len(folders)} folders containing {len(unique_words)} unique words")
    print(f"Words: {unique_words}")
    
    for folder in folders:
        folder_path = os.path.join(DATA_DIR, folder)
        images = sorted([f for f in os.listdir(folder_path) if f.endswith('.png')])[:MAX_FRAMES]
        
        if len(images) == 0:
            continue
        
        # Extract the word from folder name (e.g., "cat_1" -> "cat")
        word = folder.rsplit('_', 1)[0]
        
        sequence = []
        for img_name in images:
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, IMG_SIZE)
                img = img / 255.0
                sequence.append(img)
        
        # Pad sequences to MAX_FRAMES
        while len(sequence) < MAX_FRAMES:
            sequence.append(np.zeros(IMG_SIZE))
        
        X.append(sequence[:MAX_FRAMES])
        y.append(label_map[word])
        labels.append(word)
    
    return np.array(X), np.array(y), label_map, unique_words

def build_model(num_classes):
    """Build CNN-LSTM model for video sequence classification"""
    model = Sequential([
        TimeDistributed(Conv2D(32, (3, 3), activation='relu'), input_shape=(MAX_FRAMES, IMG_SIZE[0], IMG_SIZE[1], 1)),
        TimeDistributed(MaxPooling2D((2, 2))),
        TimeDistributed(Conv2D(64, (3, 3), activation='relu')),
        TimeDistributed(MaxPooling2D((2, 2))),
        TimeDistributed(Flatten()),
        LSTM(128, return_sequences=False),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train():
    """Train the model"""
    print("Loading data...")
    X, y, label_map, class_names = load_data()
    
    # Reshape for CNN input
    X = X.reshape(X.shape[0], MAX_FRAMES, IMG_SIZE[0], IMG_SIZE[1], 1)
    
    # Convert labels to categorical
    y_cat = to_categorical(y, num_classes=len(class_names))
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, random_state=42)
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Build and train model
    print("Building model...")
    model = build_model(len(class_names))
    model.summary()
    
    print("Training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=20,
        batch_size=8,
        verbose=1
    )
    
    # Save model and labels
    model.save(MODEL_PATH)
    with open(LABELS_PATH, 'w') as f:
        json.dump({'labels': class_names, 'label_map': label_map}, f)
    
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Labels saved to {LABELS_PATH}")
    print(f"Final accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final val_accuracy: {history.history['val_accuracy'][-1]:.4f}")

if __name__ == '__main__':
    train()
