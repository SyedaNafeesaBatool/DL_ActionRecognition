import numpy as np
import pandas as pd
import os
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, GRU, Embedding, Dropout, Add, BatchNormalization
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import pickle


class ImageCaptionModelV2:
    def __init__(self, max_length=34, vocab_size=8000):
        self.max_length = max_length
        self.vocab_size = vocab_size
        self.tokenizer = None
        self.model = None
        self.feature_extractor = None

    def build_feature_extractor(self):
        """Build ResNet50 feature extractor"""
        resnet = ResNet50(weights='imagenet', include_top=False, pooling='avg')
        self.feature_extractor = Model(resnet.input, resnet.output)
        print("ResNet50 feature extractor loaded")

    def extract_features(self, image_path):
        """Extract features from a single image"""
        try:
            img = load_img(image_path, target_size=(224, 224))
            img = img_to_array(img)
            img = np.expand_dims(img, axis=0)
            img = tf.keras.applications.resnet50.preprocess_input(img)

            feature = self.feature_extractor.predict(img, verbose=0)
            return feature
        except Exception as e:
            print(f"Error extracting features from {image_path}: {e}")
            return None

    def load_captions(self, captions_file):
        """Load captions from file"""
        captions_dict = {}

        with open(captions_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()[1:]  # Skip header

        for line in lines:
            parts = line.strip().split(',', 1)
            if len(parts) == 2:
                image_name = parts[0]
                caption = parts[1]

                # Clean caption
                caption = caption.lower()
                caption = 'startseq ' + caption + ' endseq'

                if image_name not in captions_dict:
                    captions_dict[image_name] = []
                captions_dict[image_name].append(caption)

        print(f"Loaded {len(captions_dict)} images with captions")
        return captions_dict

    def create_tokenizer(self, captions_dict):
        """Create and fit tokenizer"""
        all_captions = []
        for captions in captions_dict.values():
            all_captions.extend(captions)

        self.tokenizer = Tokenizer(num_words=self.vocab_size, oov_token='<unk>')
        self.tokenizer.fit_on_texts(all_captions)

        print(f"Vocabulary size: {len(self.tokenizer.word_index)}")
        return self.tokenizer

    def build_model(self, embedding_dim=300, units=512):
        """Build the caption generation model (ResNet50 + GRU)"""
        # Image feature input (ResNet50 outputs 2048 features)
        image_input = Input(shape=(2048,))
        image_dense = Dense(units, activation='relu')(image_input)
        image_dense = BatchNormalization()(image_dense)
        image_dense = Dropout(0.5)(image_dense)

        # Caption sequence input
        caption_input = Input(shape=(self.max_length,))
        caption_embed = Embedding(self.vocab_size, embedding_dim, mask_zero=True)(caption_input)
        caption_dropout = Dropout(0.5)(caption_embed)

        # GRU layer
        caption_gru = GRU(units, return_sequences=False)(caption_dropout)
        caption_gru = BatchNormalization()(caption_gru)

        # Merge both inputs
        decoder = Add()([image_dense, caption_gru])
        decoder = Dense(units, activation='relu')(decoder)
        decoder = BatchNormalization()(decoder)
        decoder = Dropout(0.5)(decoder)

        # Additional hidden layer
        decoder = Dense(units // 2, activation='relu')(decoder)
        decoder = Dropout(0.3)(decoder)

        output = Dense(self.vocab_size, activation='softmax')(decoder)

        # Create model
        self.model = Model(inputs=[image_input, caption_input], outputs=output)

        # Compile
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        self.model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

        print("Model built successfully (ResNet50 + GRU)")
        return self.model

    def generate_caption(self, image_path):
        """Generate caption for an image"""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded. Please load or train the model first.")

        # Extract features
        feature = self.extract_features(image_path)
        if feature is None:
            return "Error: Could not process image"

        # Generate caption word by word
        caption = 'startseq'

        for _ in range(self.max_length):
            # Encode caption
            sequence = self.tokenizer.texts_to_sequences([caption])[0]
            sequence = pad_sequences([sequence], maxlen=self.max_length)

            # Predict next word
            prediction = self.model.predict([feature, sequence], verbose=0)
            predicted_id = np.argmax(prediction)

            # Get word from index
            word = None
            for w, idx in self.tokenizer.word_index.items():
                if idx == predicted_id:
                    word = w
                    break

            if word is None or word == 'endseq':
                break

            caption += ' ' + word

        # Remove startseq and clean
        caption = caption.replace('startseq', '').strip()
        return caption

    def save_model(self, model_dir='models/saved_models',
                   tokenizer_path='models/saved_models/tokenizer_v2.pkl'):
        """Save model and tokenizer"""
        os.makedirs(model_dir, exist_ok=True)

        # Save in both formats for compatibility
        model_path_saved = os.path.join(model_dir, 'caption_model_v2')
        model_path_h5 = os.path.join(model_dir, 'caption_model_v2.h5')

        # SavedModel format (preferred)
        try:
            self.model.save(model_path_saved, save_format='tf')
            print(f"Model saved to {model_path_saved} (SavedModel format)")
        except Exception as e:
            print(f"Warning: Could not save in SavedModel format: {e}")

        # H5 format (backup)
        try:
            self.model.save(model_path_h5, save_format='h5')
            print(f"Model saved to {model_path_h5} (H5 format)")
        except Exception as e:
            print(f"Warning: Could not save in H5 format: {e}")

        # Save tokenizer
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"Tokenizer saved to {tokenizer_path}")

    def load_pretrained_model(self, model_dir='models/saved_models',
                              tokenizer_path='models/saved_models/tokenizer_v2.pkl'):
        """Load pretrained model and tokenizer"""

        model_path_saved = os.path.join(model_dir, 'caption_model_v2')
        model_path_h5 = os.path.join(model_dir, 'caption_model_v2.h5')

        # Try SavedModel format first
        if os.path.exists(model_path_saved):
            try:
                print(f"Loading model from {model_path_saved}...")
                self.model = tf.keras.models.load_model(model_path_saved)

                with open(tokenizer_path, 'rb') as f:
                    self.tokenizer = pickle.load(f)

                self.build_feature_extractor()
                print("✓ Model loaded successfully (SavedModel format)")
                return True
            except Exception as e:
                print(f"SavedModel loading failed: {e}")

        # Try H5 format as fallback
        if os.path.exists(model_path_h5):
            try:
                print(f"Loading model from {model_path_h5}...")
                self.model = load_model(model_path_h5, compile=False)

                # Recompile
                optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
                self.model.compile(loss='categorical_crossentropy',
                                   optimizer=optimizer, metrics=['accuracy'])

                with open(tokenizer_path, 'rb') as f:
                    self.tokenizer = pickle.load(f)

                self.build_feature_extractor()
                print("✓ Model loaded successfully (H5 format)")
                return True
            except Exception as e:
                print(f"H5 loading failed: {e}")

        # If both fail
        print("✗ No pretrained model found")
        print("  Please train the model with: python train_caption_model_v2.py")
        self.build_feature_extractor()
        return False