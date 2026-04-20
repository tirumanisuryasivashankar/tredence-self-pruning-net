import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import math

# ==========================================
# PART 1: The "Prunable" Linear Layer
# ==========================================
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # 1. Standard weight and bias parameters
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # 2. Our custom gate_scores parameter, exact same shape as weights
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        # Standard PyTorch initialization for linear layers (Kaiming Uniform)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)
        
        # Initialize gate scores to 0.5. 
        # When passed through a sigmoid, this ensures gates start partially open (around 0.62)
        # so gradients can flow properly at the beginning of training.
        nn.init.constant_(self.gate_scores, 0.5)

    def forward(self, x):
        # 3. Pass gate_scores through a sigmoid to get values strictly between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        
        # 4. Multiply the standard weights by our gates
        pruned_weights = self.weight * gates
        
        # 5. Perform the standard mathematical operation of a linear layer (y = xA^T + b)
        return F.linear(x, pruned_weights, self.bias)
    
# ==========================================
# PART 2: The Network and Sparsity Loss
# ==========================================
class SelfPruningNet(nn.Module):
    def __init__(self):
        super(SelfPruningNet, self).__init__()
        # Flattened CIFAR-10 image: 3 channels * 32 * 32 = 3072
        self.flatten = nn.Flatten()
        
        # We use our custom PrunableLinear layers instead of standard nn.Linear
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10) # 10 output classes for CIFAR-10

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def calculate_sparsity_loss(model):
    """Calculates the L1 norm of all gate values across PrunableLinear layers."""
    sparsity_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            # We must apply the sigmoid here again to get the actual gate values between 0 and 1
            gates = torch.sigmoid(module.gate_scores)
            # L1 Norm is just the sum of the absolute values. 
            # Since sigmoid outputs are always positive, torch.sum() is sufficient.
            sparsity_loss += torch.sum(gates)
    return sparsity_loss

def calculate_sparsity_level(model, threshold=1e-2):
    """Calculates the percentage of weights whose gate value is below the threshold."""
    total_weights = 0
    pruned_weights = 0
    gate_values = []
    
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                gate_values.extend(gates.view(-1).cpu().numpy())
                
                total_weights += gates.numel()
                # Count how many gates fell below our tiny threshold (essentially zero)
                pruned_weights += torch.sum(gates < threshold).item()
                
    sparsity_percentage = (pruned_weights / total_weights) * 100
    return sparsity_percentage, gate_values

# ==========================================
# PART 3: Training and Evaluation Loop
# ==========================================
def train_and_evaluate(lambda_val, trainloader, testloader, device, epochs=5):
    print(f"\n--- Training with Lambda (λ) = {lambda_val} ---")
    model = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            
            # 1. Standard Classification Loss (how wrong was the prediction?)
            class_loss = criterion(outputs, labels)
            
            # 2. Custom Sparsity Loss (how many gates are open?)
            spars_loss = calculate_sparsity_loss(model)
            
            # 3. Total Loss Equation: The core of the case study
            total_loss = class_loss + (lambda_val * spars_loss)
            
            # Backward pass and optimize
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Average Total Loss: {running_loss/len(trainloader):.4f}")
        
    # Evaluation Phase
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    sparsity_level, final_gate_values = calculate_sparsity_level(model)
    
    print(f"Test Accuracy: {accuracy:.2f}% | Sparsity Level: {sparsity_level:.2f}%")
    return accuracy, sparsity_level, final_gate_values

def main():
    # Automatically use GPU (MPS for Mac) if available, otherwise CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    print(f"Using device: {device}")
    
    # Load CIFAR-10 Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    print("Loading CIFAR-10 dataset (this might take a moment if downloading)...")
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False)

    # We test three different lambda values as requested by the case study
    lambda_values = [0.0, 0.0001, 0.001]
    results = []
    best_gates = None
    best_lambda = 0.001

    for l_val in lambda_values:
        acc, spars, gates = train_and_evaluate(l_val, trainloader, testloader, device, epochs=5)
        results.append((l_val, acc, spars))
        # We save the gate values of our highest lambda run to plot later
        if l_val == best_lambda:
            best_gates = gates

    # Generate the Histogram Plot
    plt.figure(figsize=(10, 6))
    plt.hist(best_gates, bins=50, color='blue', alpha=0.7)
    plt.title(f'Distribution of Final Gate Values (λ={best_lambda})')
    plt.xlabel('Gate Value (Sigmoid Output)')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig('gate_distribution.png')
    print("\nSaved gate distribution plot to 'gate_distribution.png'")
    
    # Print the final table needed for the README
    print("\n--- Final Results Summary (COPY THESE INTO YOUR README) ---")
    print("Lambda\tTest Accuracy\tSparsity Level (%)")
    for l_val, acc, spars in results:
        print(f"{l_val}\t{acc:.2f}%\t\t{spars:.2f}%")

if __name__ == '__main__':
    main()