import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from scikeras.wrappers import KerasClassifier

def build_ann_architecture(meta: dict, learning_rate: float = 0.001) -> Sequential:
    """Defines and builds the Artificial Neural Network layer architecture."""
    input_dimension = meta["n_features_in_"]
    
    model = Sequential([
        tf.keras.layers.Input(shape=(input_dimension,)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),

        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),

        Dense(32, activation='relu'),
        Dropout(0.2),

        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Define training callbacks locally to protect code modularity
early_stopping_guard = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

lr_scheduler = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

# Create the pipeline-compliant estimator wrapper with embedded execution parameters
ann_estimator = KerasClassifier(
    model=build_ann_architecture,
    epochs=50,
    batch_size=256,
    learning_rate=0.001,
    validation_split=0.15,          # Handled securely inside the estimator wrapper
    callbacks=[early_stopping_guard, lr_scheduler],
    verbose=1
)