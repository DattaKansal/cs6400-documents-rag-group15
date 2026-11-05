# MMR gold-drop analysis

Gold is the union of all annotator evidence sets; comparisons use the top 5.

| subset | n | questions dropped | questions gained | paragraphs dropped | paragraphs gained |
|---|---:|---:|---:|---:|---:|
| overall | 923 | 37 | 50 | 37 | 52 |
| single | 699 | 20 | 28 | 20 | 29 |
| multi | 224 | 17 | 22 | 17 | 23 |

## Three drop examples

### 1. fa527becb8e2551f4fd2ae840dbd4a68971349e0

What architecture does the encoder have?

Dropped gold IDs: 1809.01541::2::3

> The system is an encoder-decoder on character sequences. It takes a lemma as input and generates a word form. The process is conditioned on the context of the lemma [...] The baseline treats the lemma, word form and MSD of the previous and following word as context in track 1. In track 2, the baseline only considers the word forms of the previous and next word. [...] The baseline system concatenates embeddings for context word forms, lemmas and MSDs into a context vector. The baseline then computes character embeddings for each character in the input lemma. Each of these is concatenated with a copy of the context vector. The resulting sequence of vectors is encoded using an LSTM encoder. Subsequently, an LSTM decoder generates the characters in the output word form using encoder states and

### 2. 9176d2ba1c638cdec334971c4c7f1bb959495a8e

What are the source and target domains?

Dropped gold IDs: 1809.00530::6::2

> In all our experiments on the small-scale datasets, we use set 1 of the source domain as the only source with sentiment label information during training, and we evaluate the trained model on set 1 of the target domain. Since we cannot control the label distribution of unlabeled data during training, we consider two different settings:

### 3. b8d7d055ddb94f5826a9aad7479b4a92a9c8a2f0

Which model do they use for end-to-end speech recognition?

Dropped gold IDs: 1612.03226::5::0

> We empirically validate EGL on speech recognition tasks. In our experiments, the RNN takes in spectrograms of utterances, passing them through two 2D-convolutional layers, followed by seven bi-directional recurrent layers and a fully-connected layer with softmax activation. All recurrent layers are batch normalized. At each timestep, the softmax activations give a probability distribution over the characters. CTC loss BIBREF8 is then computed from the timestep-wise probabilities.
