


import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class KNNClassifier:
    """K-Nearest Neighbors Classifier implementation"""
    
    def __init__(self, k=5):
        """
        Initialize KNN classifier
        
        Args:
            k (int): Number of nearest neighbors to consider
        """
        self.k = k
        self.X_train = None
        self.y_train = None
    
    def fit(self, X_train, y_train):
        """
        Fit the model with training data
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        self.X_train = X_train
        self.y_train = y_train
    
    def euclidean_distance(self, x1, x2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def predict(self, X_test):
        """
        Predict class labels for samples in X_test
        
        Args:
            X_test: Test features
            
        Returns:
            Predicted labels
        """
        predictions = []
        
        for x in X_test:
            # Calculate distances to all training points
            distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
            
            # Get indices of k nearest neighbors
            k_indices = np.argsort(distances)[:self.k]
            
            # Get labels of k nearest neighbors
            k_nearest_labels = [self.y_train[i] for i in k_indices]
            
            # Get most common label
            most_common = max(set(k_nearest_labels), key=k_nearest_labels.count)
            predictions.append(most_common)
        
        return np.array(predictions)

def main():
    """Main function to demonstrate KNN on iris dataset"""
    
    # Load iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    print("=" * 50)
    print("KNN Classifier - Iris Dataset")
    print("=" * 50)
    print(f"\nDataset shape: {X.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Feature names: {iris.feature_names}")
    print(f"Target names: {iris.target_names}\n")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set size: {X_train_scaled.shape[0]}")
    print(f"Test set size: {X_test_scaled.shape[0]}\n")
    
    # Train and evaluate for different k values
    k_values = [3, 5, 7, 9]
    results = {}
    
    for k in k_values:
        print(f"Testing KNN with k={k}")
        print("-" * 50)
        
        # Create and train classifier
        knn = KNNClassifier(k=k)
        knn.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = knn.predict(X_test_scaled)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        results[k] = accuracy
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=iris.target_names))
        print("\n")
    
    # Plot results
    plt.figure(figsize=(10, 6))
    k_vals = list(results.keys())
    accuracies = list(results.values())
    
    plt.plot(k_vals, accuracies, marker='o', linewidth=2, markersize=8, color='blue')
    plt.xlabel('K Value', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('KNN Classifier Performance on Iris Dataset', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xticks(k_vals)
    plt.ylim([0.9, 1.0])
    
    for k, acc in zip(k_vals, accuracies):
        plt.text(k, acc + 0.003, f'{acc:.4f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('knn_performance.png', dpi=300, bbox_inches='tight')
    print("Performance plot saved as 'knn_performance.png'")
    
    # Confusion matrix for best k
    best_k = max(results, key=results.get)
    print(f"\nBest k value: {best_k} with accuracy: {results[best_k]:.4f}")
    
    knn_best = KNNClassifier(k=best_k)
    knn_best.fit(X_train_scaled, y_train)
    y_pred_best = knn_best.predict(X_test_scaled)
    
    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=iris.target_names, 
                yticklabels=iris.target_names)
    plt.title(f'Confusion Matrix - KNN (k={best_k})', fontsize=14)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("Confusion matrix saved as 'confusion_matrix.png'")
    
    print("\n" + "=" * 50)
    print("Analysis Complete!")
    print("=" * 50)

if __name__ == "__main__":
    main()
