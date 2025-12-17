import torch.nn as nn

class Decoder(nn.Module):
    """
    Simple MLP decoder for forecasting year 5 from encoder embeddings.
    """
    
    def __init__(self, input_dim=128, hidden_dim=128, output_dim=11, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        
        n_params = sum(p.numel() for p in self.parameters())
        print(f"Decoder parameters: {n_params/1e6:.2f}M")
    
    def forward(self, embeddings):
        """
        Args:
            embeddings: (batch_size, input_dim) - from encoder
        
        Returns:
            predictions: (batch_size, output_dim) - predicted year 5 values
        """
        x = self.fc1(embeddings)
        x = self.activation(x)
        x = self.dropout(x)
        predictions = self.fc2(x)
        return predictions