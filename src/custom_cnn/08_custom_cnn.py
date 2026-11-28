
import torch
import torch.nn as nn


class CustomCNN(nn.Module):

    def __init__(self, num_classes=101):

        super(CustomCNN, self).__init__()

        # First convolution block
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Second convolution block
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Third convolution block
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Fully connected layers
        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(128 * 16 * 16, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        self.fc2 = nn.Linear(256, num_classes)

    def extract_features(self, x):

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu(x)

        return x

    def forward(self, x):

        features = self.extract_features(x)

        x = self.dropout(features)

        x = self.fc2(x)

        return x


# Test the model
if __name__ == "__main__":

    model = CustomCNN(num_classes=101)

    sample_input = torch.randn(16, 3, 128, 128)

    # Classification output
    output = model(sample_input)

    # Feature extraction output
    features = model.extract_features(sample_input)

    print("Custom CNN created successfully")
    print("--------------------------------")
    print("Input shape:", sample_input.shape)
    print("Classification output shape:", output.shape)
    print("Feature vector shape:", features.shape)

    total_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("Total parameters:", total_parameters)
