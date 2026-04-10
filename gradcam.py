import torch
import torch.nn.functional as F

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        def save_activation(module, input, output):
            self.activations = output.detach()

        def save_gradient(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        # Use forward hook for activations, backward hook for gradients
        target_layer.register_forward_hook(save_activation)
        target_layer.register_full_backward_hook(save_gradient)

    def __call__(self, x, class_idx=None):
        self.model.eval()
        logit = self.model(x)

        if class_idx is None:
            score = logit[:, logit.max(1)[-1]].squeeze()
        else:
            score = logit[:, class_idx].squeeze()

        self.model.zero_grad()
        score.backward()

        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            print("Hooks failed - no gradients or activations captured")
            return None

        # Ensure gradients and activations are 4D [B, C, H, W]
        if gradients.dim() == 3:
            gradients = gradients.unsqueeze(0)  # add batch dim if missing
        if activations.dim() == 3:
            activations = activations.unsqueeze(0)

        print(f"Gradients shape: {gradients.shape}")
        print(f"Activations shape: {activations.shape}")

        # Global average pooling over spatial dims (last two: H and W)
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]

        # Weighted sum over channels
        cam = torch.sum(weights * activations, dim=1).squeeze(0)  # [H, W]

        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.cpu().numpy()