import torch
import matplotlib.pyplot as plt
import string

ALLOWED_CHARACTERS = string.ascii_letters + " .,;'" + "_"
N_LETTERS = len(ALLOWED_CHARACTERS)

def label_from_output(output, output_labels):
    top_n, top_i = output.topk(1)
    label_i = top_i[0].item()
    return output_labels[label_i], label_i

def plot_loss(all_losses):
    plt.figure()
    plt.plot(all_losses)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.show()