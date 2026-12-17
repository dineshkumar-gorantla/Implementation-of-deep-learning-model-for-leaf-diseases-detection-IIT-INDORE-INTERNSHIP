import torch
import torch.nn as nn
import torch.nn.init as init

class VGG16(nn.Module):
    def __init__(self, num_classes=1000):
        """
        VGG16 model architecture
        
        Args:
            num_classes (int): Number of output classes (default: 1000 for ImageNet)
        """
        super(VGG16, self).__init__()
        
        # Feature extraction layers (convolutional blocks)
        self.features = nn.Sequential(
            # Block 1: 2 conv layers with 64 filters
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 224x224 -> 112x112

            # Block 2: 2 conv layers with 128 filters
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 112x112 -> 56x56

            # Block 3: 3 conv layers with 256 filters
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 56x56 -> 28x28

            # Block 4: 3 conv layers with 512 filters
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28 -> 14x14

            # Block 5: 3 conv layers with 512 filters
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14x14 -> 7x7
        )
        
        # Classifier layers (fully connected)
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        
        # Initialize weights
        self._initialize_weights()

    def forward(self, x):
        """
        Forward pass of the network
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        x = self.features(x)  # Pass through feature extractor
        x = self.avgpool(x)   # Global average pooling
        x = torch.flatten(x, 1)  # Flatten all dimensions except batch
        x = self.classifier(x)  # Pass through classifier
        return x
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization for ReLU activations"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, 0, 0.01)
                init.constant_(m.bias, 0)

# Example usage
if __name__ == "__main__":
    # Create a VGG16 model
    model = VGG16(num_classes=1000)
    
    # Print model architecture
    print(model)
    
    # Create a random input tensor (batch_size=1, channels=3, height=224, width=224)
    input_tensor = torch.randn(1, 3, 224, 224)
    
    # Forward pass
    output = model(input_tensor)
    print(f"Input shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")  # Should be [1, 1000] for ImageNet
    print("VGG16 model created successfully!")