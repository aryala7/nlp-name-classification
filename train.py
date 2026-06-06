import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from torch.utils.data import DataLoader
from utils import label_from_output

def train(
        rnn,
        train_dataset,
        n_epochs=10,
        learning_rate=0.01,
        report_every=1,
        criterion=nn.NLLLoss(),
        device='cpu'
):
    rnn.to(device)
    optimizer = optim.SGD(rnn.parameters(), lr=learning_rate)
    
    # Since names have different lengths, we use batch_size=1
    # For larger batches, we would need padding and pack_padded_sequence
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    
    all_losses = []
    rnn.train()
    
    print(f"Training on dataset with n={len(train_dataset)} on {device}")
    
    for epoch in range(1, n_epochs + 1):
        total_loss = 0
        for i, (name_tensor, label_tensor, name, label) in enumerate(train_loader):
            # name_tensor shape: (1, length, 1, n_letters) -> (length, 1, n_letters)
            name_tensor = name_tensor.squeeze(0).to(device)
            label_tensor = label_tensor.to(device)
            
            optimizer.zero_grad()
            output = rnn(name_tensor)
            loss = criterion(output, label_tensor)
            loss.backward()
            
            nn.utils.clip_grad_norm_(rnn.parameters(), 3)
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_dataset)
        all_losses.append(avg_loss)
        
        if epoch % report_every == 0:
            print(f"Epoch {epoch}/{n_epochs} ({epoch/n_epochs:.0%}) - Loss: {avg_loss:.4f}")
            
    return all_losses

def evaluate(rnn, test_dataset, classes, device='cpu'):
    confusion = torch.zeros(len(classes), len(classes))
    rnn.to(device)
    rnn.eval()
    
    test_loader = DataLoader(test_dataset, batch_size=1)
    
    with torch.no_grad():
        for name_tensor, label_tensor, name, label in test_loader:
            name_tensor = name_tensor.squeeze(0).to(device)
            output = rnn(name_tensor)
            guess, guess_i = label_from_output(output, classes)
            
            label_i = label_tensor.item()
            confusion[label_i][guess_i] += 1

    # Normalize by dividing every row by its sum
    for i in range(len(classes)):
        if confusion[i].sum() > 0:
            confusion[i] = confusion[i] / confusion[i].sum()

    # Set up plot
    fig = plt.figure()
    ax = fig.add_subplot(111)
    cax = ax.matshow(confusion.cpu().numpy())
    fig.colorbar(cax)

    # Set up axes
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=90)
    ax.set_yticklabels(classes)

    # Force label at every tick
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))

    plt.show()
    return confusion