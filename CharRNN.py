import torch.nn as nn

class CharRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(CharRNN, self).__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, line_tensor):
        # line_tensor shape: (line_length, batch_size, input_size)
        # For this specific task, batch_size is usually 1 since names have different lengths
        rnn_out, hidden = self.rnn(line_tensor)
        # hidden shape: (num_layers * num_directions, batch_size, hidden_size)
        output = self.h2o(hidden[0])
        output = self.softmax(output)
        return output