"""
MentalLLM: A Transformer-Based Framework for Depression Detection
Implementation based on the paper methodology
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel, RobertaTokenizer, RobertaConfig
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Dict, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score


# ==================== DATASET ====================
class MentalHealthDataset(Dataset):
    """Dataset for mental health social media posts"""
    
    def __init__(self, texts: List[str], labels: Dict[str, List], 
                 tokenizer, max_length: int = 512):
        self.texts = texts
        self.depression_labels = labels['depression']  # Binary: 0 or 1
        self.severity_labels = labels['severity']      # Multi-class: 0,1,2,3
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'depression_label': torch.tensor(self.depression_labels[idx], dtype=torch.long),
            'severity_label': torch.tensor(self.severity_labels[idx], dtype=torch.long)
        }


# ==================== EMOTIONAL ATTENTION MECHANISM ====================
class EmotionalAttention(nn.Module):
    """
    Emotional Attention Layer as described in the paper
    Integrates emotion embeddings with hidden states
    """
    
    def __init__(self, hidden_size: int, emotion_dim: int = 64):
        super(EmotionalAttention, self).__init__()
        self.hidden_size = hidden_size
        self.emotion_dim = emotion_dim
        
        # Emotion embedding layer
        self.emotion_embedding = nn.Linear(hidden_size, emotion_dim)
        
        # Query, Key, Value projection matrices
        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.W_k = nn.Linear(hidden_size + emotion_dim, hidden_size)
        self.W_v = nn.Linear(hidden_size + emotion_dim, hidden_size)
        
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, hidden_states, attention_mask=None):
        """
        Args:
            hidden_states: (batch_size, seq_len, hidden_size)
            attention_mask: (batch_size, seq_len)
        Returns:
            context: (batch_size, seq_len, hidden_size)
        """
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Generate emotion embeddings
        emotion_embeds = torch.tanh(self.emotion_embedding(hidden_states))  # (B, L, E)
        
        # Concatenate hidden states with emotion embeddings
        h_with_emotion = torch.cat([hidden_states, emotion_embeds], dim=-1)  # (B, L, H+E)
        
        # Compute queries, keys, values
        queries = self.W_q(hidden_states)  # (B, L, H)
        keys = self.W_k(h_with_emotion)    # (B, L, H)
        values = self.W_v(h_with_emotion)  # (B, L, H)
        
        # Compute attention scores: α_ij^emo
        attention_scores = torch.matmul(queries, keys.transpose(-2, -1))  # (B, L, L)
        attention_scores = attention_scores / np.sqrt(self.hidden_size)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1)  # (B, 1, L)
            attention_scores = attention_scores.masked_fill(
                attention_mask == 0, float('-inf')
            )
        
        # Softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)  # (B, L, L)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, values)  # (B, L, H)
        
        return context, attention_weights


# ==================== HIERARCHICAL POST AGGREGATION ====================
class HierarchicalPostAggregation(nn.Module):
    """
    Aggregates multiple posts per user using hierarchical attention
    β_k = softmax(w^T * tanh(W_s * s_k))
    """
    
    def __init__(self, hidden_size: int):
        super(HierarchicalPostAggregation, self).__init__()
        self.W_s = nn.Linear(hidden_size, hidden_size)
        self.w = nn.Linear(hidden_size, 1, bias=False)
        self.tanh = nn.Tanh()
        
    def forward(self, post_representations):
        """
        Args:
            post_representations: (batch_size, num_posts, hidden_size)
        Returns:
            user_representation: (batch_size, hidden_size)
        """
        # Compute attention scores
        u = self.tanh(self.W_s(post_representations))  # (B, N, H)
        attention_scores = self.w(u).squeeze(-1)        # (B, N)
        
        # Softmax to get attention weights β_k
        attention_weights = F.softmax(attention_scores, dim=-1)  # (B, N)
        
        # Weighted sum
        user_representation = torch.bmm(
            attention_weights.unsqueeze(1),  # (B, 1, N)
            post_representations              # (B, N, H)
        ).squeeze(1)  # (B, H)
        
        return user_representation, attention_weights


# ==================== MAIN MENTALLLM MODEL ====================
class MentalLLM(nn.Module):
    """
    Complete MentalLLM Framework
    - Domain-specific pre-training (RoBERTa-base)
    - Emotional Attention Mechanism
    - Multi-task Learning (Depression + Severity + Emotion)
    - Hierarchical Post Aggregation
    """
    
    def __init__(self, model_name: str = 'roberta-base', 
                 num_severity_classes: int = 4,
                 emotion_dim: int = 64,
                 dropout_rate: float = 0.1):
        super(MentalLLM, self).__init__()
        
        # Load pre-trained RoBERTa
        self.roberta = RobertaModel.from_pretrained(model_name)
        self.hidden_size = self.roberta.config.hidden_size
        
        # Emotional Attention Layer
        self.emotional_attention = EmotionalAttention(
            self.hidden_size, emotion_dim
        )
        
        # Hierarchical Post Aggregation
        self.post_aggregation = HierarchicalPostAggregation(self.hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Multi-task heads
        # 1. Depression Classification (binary)
        self.depression_classifier = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.hidden_size // 2, 2)
        )
        
        # 2. Severity Assessment (multi-class: minimal, mild, moderate, severe)
        self.severity_classifier = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.hidden_size // 2, num_severity_classes)
        )
        
        # 3. Emotion Extraction (regression)
        self.emotion_regressor = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.hidden_size // 2, emotion_dim)
        )
        
    def forward(self, input_ids, attention_mask, return_attention=False):
        """
        Forward pass through MentalLLM
        
        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)
            return_attention: whether to return attention weights
            
        Returns:
            depression_logits, severity_logits, emotion_embeddings
        """
        # Get RoBERTa outputs
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        sequence_output = outputs.last_hidden_state  # (B, L, H)
        
        # Apply Emotional Attention
        emotional_context, emotional_attention_weights = self.emotional_attention(
            sequence_output, attention_mask
        )
        
        # Pool the sequence (use [CLS] token representation)
        pooled_output = emotional_context[:, 0, :]  # (B, H)
        pooled_output = self.dropout(pooled_output)
        
        # Multi-task predictions
        depression_logits = self.depression_classifier(pooled_output)  # (B, 2)
        severity_logits = self.severity_classifier(pooled_output)      # (B, 4)
        emotion_embeddings = self.emotion_regressor(pooled_output)     # (B, E)
        
        if return_attention:
            return (depression_logits, severity_logits, emotion_embeddings, 
                    emotional_attention_weights)
        
        return depression_logits, severity_logits, emotion_embeddings
    
    def forward_multiple_posts(self, input_ids_list, attention_mask_list):
        """
        Process multiple posts per user and aggregate
        
        Args:
            input_ids_list: List of (batch_size, seq_len) tensors
            attention_mask_list: List of (batch_size, seq_len) tensors
        """
        post_representations = []
        
        # Process each post
        for input_ids, attention_mask in zip(input_ids_list, attention_mask_list):
            outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
            sequence_output = outputs.last_hidden_state
            
            # Apply emotional attention
            emotional_context, _ = self.emotional_attention(
                sequence_output, attention_mask
            )
            
            # Get [CLS] representation
            post_repr = emotional_context[:, 0, :]  # (B, H)
            post_representations.append(post_repr)
        
        # Stack: (batch_size, num_posts, hidden_size)
        post_representations = torch.stack(post_representations, dim=1)
        
        # Hierarchical aggregation
        user_representation, post_attention = self.post_aggregation(
            post_representations
        )
        
        # Multi-task predictions
        user_representation = self.dropout(user_representation)
        depression_logits = self.depression_classifier(user_representation)
        severity_logits = self.severity_classifier(user_representation)
        emotion_embeddings = self.emotion_regressor(user_representation)
        
        return depression_logits, severity_logits, emotion_embeddings, post_attention


# ==================== TRAINING FUNCTIONS ====================
class CurriculumScheduler:
    """
    Curriculum Learning Scheduler
    w_i(t) = exp(-γ * difficulty(x_i) * (1 - t/T))
    """
    
    def __init__(self, gamma: float = 1.0):
        self.gamma = gamma
    
    def get_sample_weights(self, difficulties, current_step, total_steps):
        """
        Args:
            difficulties: (batch_size,) difficulty scores for each sample
            current_step: current training step
            total_steps: total training steps
        Returns:
            weights: (batch_size,) sample weights
        """
        progress = current_step / total_steps
        weights = torch.exp(
            -self.gamma * difficulties * (1 - progress)
        )
        return weights


def train_epoch(model, dataloader, optimizer, device, 
                lambda_dep=1.0, lambda_sev=0.5, lambda_emo=0.3,
                curriculum_scheduler=None, current_step=0, total_steps=1000):
    """
    Train for one epoch with multi-task learning
    
    Loss = λ_dep * L_dep + λ_sev * L_sev + λ_emo * L_emo
    """
    model.train()
    total_loss = 0
    
    depression_criterion = nn.CrossEntropyLoss(reduction='none')
    severity_criterion = nn.CrossEntropyLoss(reduction='none')
    emotion_criterion = nn.MSELoss(reduction='none')
    
    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        depression_labels = batch['depression_label'].to(device)
        severity_labels = batch['severity_label'].to(device)
        
        # Forward pass
        depression_logits, severity_logits, emotion_embeddings = model(
            input_ids, attention_mask
        )
        
        # Compute losses
        loss_dep = depression_criterion(depression_logits, depression_labels)
        loss_sev = severity_criterion(severity_logits, severity_labels)
        
        # For emotion, we use a dummy target (in practice, you'd have emotion labels)
        emotion_target = torch.zeros_like(emotion_embeddings)
        loss_emo = emotion_criterion(emotion_embeddings, emotion_target).mean(dim=1)
        
        # Apply curriculum weighting if provided
        if curriculum_scheduler is not None:
            # Compute sample difficulties (e.g., based on prediction confidence)
            with torch.no_grad():
                difficulties = 1.0 - F.softmax(depression_logits, dim=1).max(dim=1)[0]
            
            step = current_step + batch_idx
            weights = curriculum_scheduler.get_sample_weights(
                difficulties, step, total_steps
            ).to(device)
            
            loss_dep = (loss_dep * weights).mean()
            loss_sev = (loss_sev * weights).mean()
            loss_emo = (loss_emo * weights).mean()
        else:
            loss_dep = loss_dep.mean()
            loss_sev = loss_sev.mean()
            loss_emo = loss_emo.mean()
        
        # Combined multi-task loss
        loss = lambda_dep * loss_dep + lambda_sev * loss_sev + lambda_emo * loss_emo
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """Evaluate model on validation/test set"""
    model.eval()
    
    all_depression_preds = []
    all_depression_labels = []
    all_severity_preds = []
    all_severity_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            depression_labels = batch['depression_label'].to(device)
            severity_labels = batch['severity_label'].to(device)
            
            # Forward pass
            depression_logits, severity_logits, _ = model(input_ids, attention_mask)
            
            # Get predictions
            depression_preds = torch.argmax(depression_logits, dim=1)
            severity_preds = torch.argmax(severity_logits, dim=1)
            
            all_depression_preds.extend(depression_preds.cpu().numpy())
            all_depression_labels.extend(depression_labels.cpu().numpy())
            all_severity_preds.extend(severity_preds.cpu().numpy())
            all_severity_labels.extend(severity_labels.cpu().numpy())
    
    # Calculate metrics for depression detection
    dep_accuracy = accuracy_score(all_depression_labels, all_depression_preds)
    dep_precision, dep_recall, dep_f1, _ = precision_recall_fscore_support(
        all_depression_labels, all_depression_preds, average='binary'
    )
    
    # Calculate metrics for severity assessment
    sev_accuracy = accuracy_score(all_severity_labels, all_severity_preds)
    sev_precision, sev_recall, sev_f1, _ = precision_recall_fscore_support(
        all_severity_labels, all_severity_preds, average='weighted'
    )
    
    return {
        'depression': {
            'accuracy': dep_accuracy,
            'precision': dep_precision,
            'recall': dep_recall,
            'f1': dep_f1
        },
        'severity': {
            'accuracy': sev_accuracy,
            'precision': sev_precision,
            'recall': sev_recall,
            'f1': sev_f1
        }
    }


# ==================== MAIN TRAINING PIPELINE ====================
def main():
    """Main training pipeline"""
    
    # Hyperparameters
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 10
    MAX_LENGTH = 512
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {DEVICE}")
    
    # Load tokenizer
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    
    # Example: Load your data (replace with actual data loading)
    # For demonstration, creating dummy data
    texts = ["I feel hopeless and empty every day..."] * 100
    labels = {
        'depression': [1] * 50 + [0] * 50,  # Binary labels
        'severity': [2] * 50 + [0] * 50     # Severity levels
    }
    
    # Split data
    train_texts, val_texts = train_test_split(texts, test_size=0.2, random_state=42)
    train_labels = {
        'depression': labels['depression'][:80],
        'severity': labels['severity'][:80]
    }
    val_labels = {
        'depression': labels['depression'][80:],
        'severity': labels['severity'][80:]
    }
    
    # Create datasets
    train_dataset = MentalHealthDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    val_dataset = MentalHealthDataset(val_texts, val_labels, tokenizer, MAX_LENGTH)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model
    model = MentalLLM(
        model_name='roberta-base',
        num_severity_classes=4,
        emotion_dim=64,
        dropout_rate=0.1
    ).to(DEVICE)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    
    # Curriculum scheduler
    total_steps = len(train_loader) * NUM_EPOCHS
    curriculum_scheduler = CurriculumScheduler(gamma=1.0)
    
    # Training loop
    print("\n" + "="*50)
    print("Starting Training...")
    print("="*50 + "\n")
    
    best_f1 = 0.0
    
    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 50)
        
        # Train
        current_step = epoch * len(train_loader)
        train_loss = train_epoch(
            model, train_loader, optimizer, DEVICE,
            lambda_dep=1.0, lambda_sev=0.5, lambda_emo=0.3,
            curriculum_scheduler=curriculum_scheduler,
            current_step=current_step,
            total_steps=total_steps
        )
        
        # Evaluate
        metrics = evaluate(model, val_loader, DEVICE)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Depression Detection - Acc: {metrics['depression']['accuracy']:.4f}, "
              f"Prec: {metrics['depression']['precision']:.4f}, "
              f"Rec: {metrics['depression']['recall']:.4f}, "
              f"F1: {metrics['depression']['f1']:.4f}")
        print(f"Severity Assessment - Acc: {metrics['severity']['accuracy']:.4f}, "
              f"F1: {metrics['severity']['f1']:.4f}")
        print()
        
        # Save best model
        if metrics['depression']['f1'] > best_f1:
            best_f1 = metrics['depression']['f1']
            torch.save(model.state_dict(), 'mentalllm_best.pt')
            print(f"✓ Saved best model with F1: {best_f1:.4f}\n")
    
    print("="*50)
    print("Training Complete!")
    print(f"Best F1-Score: {best_f1:.4f}")
    print("="*50)


if __name__ == "__main__":
    main()
