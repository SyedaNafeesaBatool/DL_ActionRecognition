import tensorflow as tf
from models.action_recognition_model_v2 import ActionRecognitionModelV2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
import os

def train_action_model_v2():
    """Train action recognition model V2"""

    data_path = 'datasets/stanford40'

    # Verify dataset path
    if not os.path.exists(data_path):
        print(f"Error: Dataset path '{data_path}' not found!")
        print("Please ensure the Stanford 40 dataset is in the correct location.")
        return

    print("="*70)
    print("TRAINING ACTION RECOGNITION MODEL V2")
    print("Architecture: EfficientNetB0 + Deep Dense Layers")
    print("="*70)

    # Initialize model
    action_model = ActionRecognitionModelV2()

    # Build feature extractor
    print("\n[1/7] Building EfficientNetB0 feature extractor...")
    action_model.build_feature_extractor()

    # Load dataset
    print("\n[2/7] Loading Stanford 40 Actions dataset...")
    try:
        images, labels = action_model.load_stanford40_data(data_path)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return

    print(f"\nDataset loaded: {len(images)} images")
    print(f"Image shape: {images[0].shape}")

    # Encode labels
    print("\n[3/7] Encoding labels...")
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    action_model.label_encoder = label_encoder
    action_model.num_classes = len(label_encoder.classes_)

    print(f"Number of classes: {action_model.num_classes}")
    print(f"Classes: {list(label_encoder.classes_)[:10]}...")

    # Check class distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\nClass distribution (first 5):")
    for cls, count in list(zip(unique, counts))[:5]:
        print(f"  {cls}: {count} images")
    print(f"  ... and {len(unique) - 5} more classes")

    # Preprocess images
    print("\n[4/7] Preprocessing images...")
    images = tf.keras.applications.efficientnet.preprocess_input(images.astype('float32'))

    # Extract features
    print("\n[5/7] Extracting features with EfficientNetB0...")
    print("This may take 5-10 minutes...")
    features = action_model.feature_extractor.predict(images, batch_size=32, verbose=1)

    print(f"Features shape: {features.shape}")

    # Split data
    print("\n[6/7] Splitting dataset (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        features, encoded_labels,
        test_size=0.2,
        random_state=42,
        stratify=encoded_labels
    )

    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    # Build classification model
    print("\n[7/7] Building and training classification model...")
    action_model.build_model()

    print("\nModel Summary:")
    action_model.model.summary()

    # Prepare callbacks
    callbacks = [
        ModelCheckpoint(
            'models/saved_models/action_model_v2_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=7,
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-8,
            verbose=1
        )
    ]

    # Train model
    print("\n" + "="*70)
    print("TRAINING STARTED")
    print("="*70)
    print("This will take approximately 20-40 minutes...")
    print("You can monitor the progress below:")
    print("="*70 + "\n")

    history = action_model.model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=40,
        batch_size=32,
        verbose=1,
        callbacks=callbacks
    )

    # Evaluate on test set
    print("\n" + "="*70)
    print("EVALUATING MODEL")
    print("="*70)

    test_loss, test_acc = action_model.model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    # Calculate top-k accuracy
    print("\nCalculating Top-K accuracy...")
    y_pred_prob = action_model.model.predict(X_test, verbose=0)

    # Top-3 accuracy
    top3_pred = np.argsort(y_pred_prob, axis=1)[:, -3:]
    top3_acc = sum([y_test[i] in top3_pred[i] for i in range(len(y_test))]) / len(y_test)
    print(f"Top-3 Accuracy: {top3_acc:.4f} ({top3_acc*100:.2f}%)")

    # Top-5 accuracy
    top5_pred = np.argsort(y_pred_prob, axis=1)[:, -5:]
    top5_acc = sum([y_test[i] in top5_pred[i] for i in range(len(y_test))]) / len(y_test)
    print(f"Top-5 Accuracy: {top5_acc:.4f} ({top5_acc*100:.2f}%)")

    # Save model
    print("\n" + "="*70)
    print("SAVING MODEL")
    print("="*70)
    action_model.save_model()

    # Save training history
    import json
    history_dict = {
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']]
    }

    os.makedirs('models/saved_models', exist_ok=True)
    with open('models/saved_models/training_history_v2_action.json', 'w') as f:
        json.dump(history_dict, f, indent=4)

    print("Training history saved to: models/saved_models/training_history_v2_action.json")

    # Final summary
    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE!")
    print("="*70)
    print(f"Final Test Accuracy: {test_acc*100:.2f}%")
    print(f"Top-3 Accuracy: {top3_acc*100:.2f}%")
    print(f"Top-5 Accuracy: {top5_acc*100:.2f}%")
    print(f"\nModel saved to: models/saved_models/action_model_v2.h5")
    print(f"Label encoder saved to: models/saved_models/label_encoder_v2.pkl")
    print("="*70)

    # Show best and worst performing classes
    print("\n" + "="*70)
    print("PER-CLASS PERFORMANCE")
    print("="*70)

    from sklearn.metrics import classification_report
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Get per-class accuracy
    class_accuracies = {}
    for i in range(action_model.num_classes):
        mask = y_test == i
        if mask.sum() > 0:
            class_acc = (y_pred[mask] == y_test[mask]).sum() / mask.sum()
            class_name = label_encoder.inverse_transform([i])[0]
            class_accuracies[class_name] = class_acc

    # Sort by accuracy
    sorted_classes = sorted(class_accuracies.items(), key=lambda x: x[1], reverse=True)

    print("\nTop 5 Best Performing Classes:")
    for i, (cls, acc) in enumerate(sorted_classes[:5], 1):
        print(f"  {i}. {cls}: {acc*100:.2f}%")

    print("\nTop 5 Worst Performing Classes:")
    for i, (cls, acc) in enumerate(sorted_classes[-5:], 1):
        print(f"  {i}. {cls}: {acc*100:.2f}%")

    print("\n" + "="*70)

if __name__ == "__main__":
    try:
        train_action_model_v2()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()