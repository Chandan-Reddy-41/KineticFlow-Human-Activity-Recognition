import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

class Trainer:
    """
    Decoupled Orchestration Layer.
    Responsible for executing deep learning optimizations, managing training runs,
    and encapsulating convergence metric history parameters securely.
    """

    def __init__(self, epochs: int = 50, batch_size: int = 256, validation_size: float = 0.15):
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_size = validation_size
        self.raw_history = None
        self.metrics_summary = {}

    def get_callbacks(self) -> list:
        """Configures optimization guardrails to stabilize gradient descent convergence."""
        
        early_stop = EarlyStopping(
            monitor='val_loss',         # Monitor loss to track actual generalization error
            patience=10,                # Wait 10 epochs before shutting down training
            restore_best_weights=True,  # Roll back to the absolute lowest validation point
            verbose=1
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,                 # Cut learning rate in half when performance plateaus
            patience=5,                 # Wait 5 epochs before shifting step dimensions
            min_lr=1e-6,
            verbose=1
        )

        return [early_stop, reduce_lr]

    def train(self, model, X_train, y_train, validation_data=None):
        """
        Executes model optimization across feature spaces safely.
        
        Parameters:
        -----------
        model : tf.keras.Model
            The compiled neural network architecture template.
        X_train, y_train : np.ndarray
            The isolated training arrays.
        validation_data : tuple (X_val, y_val), optional
            An explicitly separated validation boundary to prevent leakage.
        """
        print(f"🚀 Starting optimization pipeline: Epochs={self.epochs} | Batch Size={self.batch_size}")
        callbacks = self.get_callbacks()

        # Handle training loop depending on how validation splits are provided
        if validation_data is not None:
            # Use explicit, pre-split validation boundaries (Production Best Practice)
            self.raw_history = model.fit(
                X_train, y_train,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_data=validation_data,
                callbacks=callbacks,
                verbose=1
            )
        else:
            # Fallback to internal slicing if no validation data is passed explicitly
            self.raw_history = model.fit(
                X_train, y_train,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=self.validation_size,
                callbacks=callbacks,
                verbose=1
            )

        # Securely parse state metrics to prevent loss of volatile tracking data
        history_dict = self.raw_history.history
        self.metrics_summary = {
            'final_train_loss': history_dict['loss'][-1],
            'final_val_loss': history_dict['val_loss'][-1],
            'best_val_accuracy': max(history_dict['val_accuracy'])
        }
        
        print(f"✅ Training Complete. Peak Validation Accuracy: {self.metrics_summary['best_val_accuracy'] * 100:.2f}%")
        return model, self.raw_history

    def run(self, model, X_train, y_train, validation_data=None):
        """Main execution entrypoint for your core orchestration layer."""
        return self.train(model, X_train, y_train, validation_data=validation_data)