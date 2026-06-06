import torch
import torch.utils.data
import time
from CharRNN import CharRNN
from NamesDataset import NamesDataset
from train import train, evaluate
from utils import N_LETTERS, plot_loss

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def main():
    device = get_device()
    print(f"Using device: {device}")

    # Hyperparameters
    n_hidden = 128
    n_epochs = 10
    learning_rate = 0.005
    report_every = 1
    
    # Load data
    dataset = NamesDataset("data/names")
    train_size = int(0.85 * len(dataset))
    test_size = len(dataset) - train_size
    
    train_set, test_set = torch.utils.data.random_split(
        dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Initialize model
    n_categories = len(dataset.labels_uniq)
    rnn = CharRNN(N_LETTERS, n_hidden, n_categories).to(device)
    
    # Training
    start_time = time.time()
    all_losses = train(
        rnn, 
        train_set, 
        n_epochs=n_epochs, 
        learning_rate=learning_rate, 
        report_every=report_every,
        device=device
    )
    end_time = time.time()
    
    print(f"Training took {end_time - start_time:.2f}s")
    
    # Visualization and Evaluation
    plot_loss(all_losses)
    evaluate(rnn, test_set, dataset.labels_uniq, device=device)

if __name__ == '__main__':
    main()
