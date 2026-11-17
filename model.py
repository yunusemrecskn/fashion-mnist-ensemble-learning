"""The small convolutional neural network used by every ensemble member."""
import torch
import torch.nn as nn

from experiment_config import (CONVOLUTION_KERNEL_SIZE, DENSE_HIDDEN_UNITS, DROPOUT_PROBABILITY,
                               FIRST_CONVOLUTION_FILTERS, NUMBER_OF_CLASSES, SECOND_CONVOLUTION_FILTERS)


class SmallCNN(nn.Module):
    """Two convolution blocks followed by a dropout-regularised dense classifier.

    input 1x28x28
      -> Conv 3x3 (32 filters) + ReLU -> MaxPool 2x2       = 32x14x14
      -> Conv 3x3 (64 filters) + ReLU -> MaxPool 2x2       = 64x7x7
      -> Flatten (3,136 values) -> Dense 128 + ReLU -> Dropout 0.5
      -> Dense 10 (one score per class; softmax gives probabilities)
    """

    def __init__(self, dense_hidden_units=DENSE_HIDDEN_UNITS, dropout_probability=DROPOUT_PROBABILITY):
        super().__init__()
        padding = CONVOLUTION_KERNEL_SIZE // 2           # "same" padding keeps 28x28 before pooling
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, FIRST_CONVOLUTION_FILTERS, kernel_size=CONVOLUTION_KERNEL_SIZE, padding=padding),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),                                                     # 28 -> 14
            nn.Conv2d(FIRST_CONVOLUTION_FILTERS, SECOND_CONVOLUTION_FILTERS,
                      kernel_size=CONVOLUTION_KERNEL_SIZE, padding=padding),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),                                                     # 14 -> 7
        )
        flattened_feature_size = SECOND_CONVOLUTION_FILTERS * 7 * 7                          # 3,136
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_feature_size, dense_hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout_probability),
            nn.Linear(dense_hidden_units, NUMBER_OF_CLASSES),
        )

    def forward(self, images):
        """Return raw class scores (logits); softmax is applied outside the model."""
        return self.classifier(self.feature_extractor(images))


def count_trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def count_multiply_accumulate_operations(model):
    """Multiply-accumulate operations (MACs) needed to classify ONE image."""
    total_operations = []

    def convolution_hook(layer, inputs, output):
        operations_per_output_value = (layer.in_channels // layer.groups) * layer.kernel_size[0] * layer.kernel_size[1]
        total_operations.append(output.numel() * operations_per_output_value)

    def dense_hook(layer, inputs, output):
        total_operations.append(layer.in_features * layer.out_features)

    hooks = [layer.register_forward_hook(convolution_hook) for layer in model.modules() if isinstance(layer, nn.Conv2d)]
    hooks += [layer.register_forward_hook(dense_hook) for layer in model.modules() if isinstance(layer, nn.Linear)]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28, device=next(model.parameters()).device))
    model.train(was_training)
    for hook in hooks:
        hook.remove()
    return int(sum(total_operations))
