import math
import torch
import torch.nn as nn



class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=300):
        super(PositionalEncoding, self).__init__()

        # Crea matrice di zeri (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # Calcola le frequenze per seno e coseno
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # Applica seno agli indici pari, coseno ai dispari
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Aggiunge la dimensione del batch: (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # register_buffer salva 'pe' nello state_dict ma non lo rende addestrabile (non aggiorna i pesi)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (Batch, Seq_Len, d_model)
        # Somma il Positional Encoding ai dati
        x = x + self.pe[:, :x.size(1), :]
        return x

class RoadSafetyPredictor(nn.Module):
    def __init__(self, input_dim, seq_len=197, d_model=32, nhead=2, num_layers=1, dropout=0.1):
        super(RoadSafetyPredictor, self).__init__()

        # 1. Proiezione Input (es. 3 feature -> 32)
        self.embedding = nn.Linear(input_dim, d_model)

        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model)

        self.auto_encoder = nn.Sequential(
            nn.Linear((d_model * seq_len),      (d_model * seq_len) // 2),
            nn.ReLU(),
            nn.Linear((d_model * seq_len) // 2, (d_model * seq_len) // 4),
            nn.ReLU(),
            nn.Linear((d_model * seq_len) // 4, (d_model * seq_len) // 8),
            nn.ReLU(),
            nn.Linear((d_model * seq_len) // 8, (d_model * seq_len) // 4),
            nn.ReLU(),
            nn.Linear((d_model * seq_len) // 4, (d_model * seq_len) // 2),
            nn.ReLU(),
            nn.Linear((d_model * seq_len) // 2, (d_model * seq_len)),
        )

        # 3. Solo l'Encoder del Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True  # Fondamentale
        )
        self.road_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.traj_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4. Testa di Classificazione (MLP finale)
        self.classifier = nn.Sequential(
            nn.Linear(d_model*seq_len*2,      d_model*seq_len*2 // 2),
            nn.ReLU(),
            nn.Linear(d_model*seq_len*2 // 2, d_model*seq_len*2 // 4),
            nn.ReLU(),
            nn.Linear(d_model*seq_len*2 // 4, d_model*seq_len*2 // 8),
            nn.ReLU(),
        )
        self.failure_classifier = nn.Sequential(
            nn.Linear(d_model*seq_len*2 // 8,  d_model*seq_len*2 // 16),
            nn.ReLU(),
            nn.Linear(d_model*seq_len*2 // 16, d_model*seq_len*2 // 32),
            nn.ReLU(),
            nn.Linear(d_model*seq_len*2 // 32, 1),
            nn.Sigmoid(),
        )
        self.risk_predictor = nn.Sequential(
            nn.Linear(d_model * seq_len * 2 // 8,  d_model * seq_len * 2 // 16),
            nn.ReLU(),
            nn.Linear(d_model * seq_len * 2 // 16, d_model * seq_len * 2 // 32),
            nn.ReLU(),
            nn.Linear(d_model * seq_len * 2 // 32, seq_len),
            nn.Softmax(dim=1),
        )

    def forward(self, src_road):
        # src_road shape: (Batch, seq_len, input_dim)
        # Embedding + Positional Encoding
        x = self.embedding(src_road)   # x shape: (Batch, seq_len, d_model)
        x = self.pos_encoder(x)        # Same

        # Passaggio nell'AutoEncoder e nel transformer per la traiettoria
        #                    shape: (Batch, seq_len*d_model)  (Batch, seq_len, d_model)
        #                           ^^^^^^^^^^^^^^^^^^^^^^^^  ^^^^^^^^^^^^^^^^
        decoded = self.auto_encoder(x.reshape(x.shape[0],-1)).reshape(x.shape)
        traj = self.traj_transformer(decoded)

        # Passaggio nel transformer per la strada
        # road shape: (Batch, seq_len, d_model)
        road = self.road_transformer(x)

        # Sommiamo il risultato dei transformer ai loro rispettivi input
        road = road + x
        traj = traj + decoded

        # flattened shape: (Batch, seq_len*d_model*2)
        flattened = torch.cat((road.reshape(road.shape[0], -1), traj.reshape(traj.shape[0], -1)), dim=1)
        #
        partial_prediction = self.classifier(flattened)
        failure_prediction = self.failure_classifier(partial_prediction).reshape(-1, 1) # shape: (Batch, 1)
        risk_prediction = self.risk_predictor(partial_prediction)                       # shape: (Batch, seq_len)

        return torch.cat((failure_prediction, risk_prediction), dim=1)    # shape: (Batch, seq_len + 1)

class CustomLoss(nn.Module):
    def __init__(self):
        super(CustomLoss, self).__init__()
    def forward(self, predictions, labels):
        F = labels[:, 0]
        F_prime = predictions[:, 0]
        q = labels[:, 1:]
        q_prime = predictions[:, 1:]
        return -(1-F)*torch.log(F_prime) + F*nn.functional.binary_cross_entropy(q_prime, q)