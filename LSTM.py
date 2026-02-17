import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import random
import math
from collections import Counter
from tqdm import tqdm


class Config:
    seed = 42
    batch_size = 32
    embedding_dim = 300
    hidden_dim = 256
    lr = 0.001
    epochs = 5
    vocab_limit = 10000
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    filename = 'wikisimple.txt'


options = Config()

if options.seed < 0:
    seed = random.randint(0, 1000000)
    print('random seed: ', seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
else:
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)

print(f"Using device: {options.device}")


# ==========================================
# Section 1 & 2: Data Loading & Preprocessing
# ==========================================


def text_to_word_sequence(text):
    filters = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
    translate_dict = {c: " " for c in filters}
    translation_map = str.maketrans(translate_dict)
    text = text.lower().translate(translation_map)
    return text.split()


def load_and_process_data(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Please put '{filename}' in the project directory.")

    print(f"Loading {filename}...")
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    tokens = []
    all_sentences = []
    for line in lines:
        words = text_to_word_sequence(line)
        if words:
            tokens.extend(words)
            all_sentences.append(words)

    counts = Counter(tokens)
    most_common = counts.most_common(options.vocab_limit - 4)
    unique_tokens = [w for w, c in most_common]

    w2i = {w: i + 4 for i, w in enumerate(unique_tokens)}
    w2i['<PAD>'] = 0
    w2i['<START>'] = 1
    w2i['<EOS>'] = 2
    w2i['<UNK>'] = 3
    i2w = {i: w for w, i in w2i.items()}

    x_raw = []
    for sent in all_sentences:
        seq = [w2i.get(w, w2i['<UNK>']) for w in sent]
        x_raw.append(seq)

    total = len(x_raw)
    train_end = int(total * 0.8)
    val_end = int(total * 0.9)

    data_splits = {
        'train': x_raw[:train_end],
        'val': x_raw[train_end:val_end],
        'test': x_raw[val_end:]
    }

    print(f"Data Split: Train={len(data_splits['train'])},"
          f" Val={len(data_splits['val'])}, Test={len(data_splits['test'])}")
    return data_splits, w2i, i2w


def get_batches(data_list, batch_size, reverse=False):
    """
    Creates padded batches.
    """
    data = [list(seq) for seq in data_list]

    if reverse:
        for seq in data:
            seq.reverse()

    data.sort(key=len)
    batches = []

    for i in range(0, len(data), batch_size):
        chunk = data[i: i + batch_size]
        if not chunk: continue

        chunk = [seq + [2] for seq in chunk]

        max_len = max(len(s) for s in chunk)
        batch_data = np.zeros((len(chunk), max_len), dtype=np.int64)
        for j, seq in enumerate(chunk):
            batch_data[j, :len(seq)] = seq

        batches.append(batch_data)
    return batches


# ==========================================
# Section 2: LSTM Model Definition
# ==========================================

class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers):
        super(LSTMLanguageModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

    def forward(self, x, hidden=None):
        embeds = self.embedding(x)
        output, hidden = self.lstm(embeds, hidden)
        logits = self.fc(output)
        return logits, hidden


# ==========================================
# Section 3 & 4: Training Engine
# ==========================================

def calculate_perplexity(loss):
    return math.exp(loss)


def evaluate(model, batches, criterion):
    model.eval()
    total_loss = 0
    total_count = 0

    with torch.no_grad():
        for batch in batches:
            n, _ = batch.shape
            batch_tensor = torch.from_numpy(batch).to(options.device)

            inputs_np = np.concatenate([np.ones((n, 1)), batch], axis=1).astype(np.int64)
            targets_np = np.concatenate([batch, np.zeros((n, 1))], axis=1).astype(np.int64)

            inputs = torch.from_numpy(inputs_np).to(options.device)
            targets = torch.from_numpy(targets_np).to(options.device)

            logits, _ = model(inputs)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))

            total_loss += loss.item() * n
            total_count += n

    avg_loss = total_loss / total_count
    return calculate_perplexity(avg_loss)


def train_engine(model_name, num_layers, reverse, data_splits, w2i):
    print(f"\nTraining Model: {model_name} (Layers={num_layers}, Reverse={reverse})")

    train_batches = get_batches(data_splits['train'], options.batch_size, reverse)
    val_batches = get_batches(data_splits['val'], options.batch_size, reverse)

    model = LSTMLanguageModel(len(w2i), options.embedding_dim, options.hidden_dim, num_layers).to(options.device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=options.lr)

    for epoch in range(options.epochs):
        model.train()
        total_loss = 0
        count = 0

        pbar = tqdm(train_batches, desc=f"Epoch {epoch + 1}/{options.epochs}", leave=False)
        for batch in pbar:
            n, _ = batch.shape

            inputs_np = np.concatenate([np.ones((n, 1)), batch], axis=1).astype(np.int64)
            targets_np = np.concatenate([batch, np.zeros((n, 1))], axis=1).astype(np.int64)

            inputs = torch.from_numpy(inputs_np).to(options.device)
            targets = torch.from_numpy(targets_np).to(options.device)

            optimizer.zero_grad()
            logits, _ = model(inputs)
            loss = criterion(logits.view(-1, len(w2i)), targets.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * n
            count += n
            pbar.set_postfix({'loss': loss.item()})

        val_ppl = evaluate(model, val_batches, criterion)
        print(f"Epoch {epoch + 1} - Train Loss: {total_loss / count:.4f}, Val Perplexity: {val_ppl:.2f}")

    return model


# ==========================================
# Section 5 & 6 & 9: Analysis Functions
# ==========================================

def get_sentence_probability(model, sentence, w2i, reverse=False):
    model.eval()
    words = text_to_word_sequence(sentence)

    if reverse:
        words.reverse()

    indices = [w2i.get(w, w2i['<UNK>']) for w in words]
    inputs = [1] + indices

    input_tensor = torch.LongTensor(inputs[:-1]).unsqueeze(0).to(options.device)

    with torch.no_grad():
        logits, _ = model(input_tensor)
        probs = torch.softmax(logits, dim=-1)

    target_indices = indices

    sentence_prob = 0.0

    for t, target_idx in enumerate(target_indices):
        p = probs[0, t, target_idx].item()
        sentence_prob += np.log(p + 1e-9)
    return np.exp(sentence_prob)


def generate_text(model, start_text, length, temperature, w2i, i2w, reverse=False):
    model.eval()
    words = text_to_word_sequence(start_text)
    if reverse:
        words.reverse()

    current_ids = [w2i.get(w, w2i['<UNK>']) for w in words]
    current_ids = [1] + current_ids

    generated_ids = []

    with torch.no_grad():
        for _ in range(length):
            input_tensor = torch.LongTensor(current_ids).unsqueeze(0).to(options.device)
            logits, _ = model(input_tensor)
            next_word_logits = logits[0, -1, :]

            if temperature == 0:
                next_id = torch.argmax(next_word_logits).item()
            else:
                probs = torch.softmax(next_word_logits / temperature, dim=0)
                next_id = torch.multinomial(probs, 1).item()

            generated_ids.append(next_id)
            current_ids.append(next_id)

    gen_words = [i2w.get(idx, '') for idx in generated_ids]
    if reverse:
        gen_words.reverse()

    return start_text + " " + " ".join(gen_words)


def run_ui(models, w2i, i2w):
    print("\n" + "=" * 40)
    print("      INTERACTIVE PREDICTION UI      ")
    print("=" * 40)

    while True:
        print("\nChoose a model to test:")
        model_names = list(models.keys())

        for i, name in enumerate(model_names):
            print(f"[{i + 1}] {name}")
        print("[q] Quit UI")

        choice = input("Enter number: ").strip().lower()

        if choice == 'q':
            print("Exiting UI. Goodbye!")
            break

        if not choice.isdigit() or int(choice) < 1 or int(choice) > len(model_names):
            print("Invalid selection. Please try again.")
            continue

        selected_name = model_names[int(choice) - 1]
        selected_model = models[selected_name]

        print(f"\n>> Loaded Model: {selected_name}")
        print(">> Type a word to see the prediction.")
        print(">> Type 'menu' to switch models, or 'exit' to quit program.")

        selected_model.eval()

        while True:
            user_input = input(f"[{selected_name}] Input: ").strip()

            if user_input.lower() == 'menu':
                break

            if user_input.lower() == 'exit':
                return

            if not user_input:
                continue

            try:
                token_id = w2i.get(user_input.lower(), w2i['<UNK>'])

                inp = torch.LongTensor([1, token_id]).unsqueeze(0).to(options.device)

                with torch.no_grad():
                    logits, _ = selected_model(inp)
                    pred_id = torch.argmax(logits[0, -1, :]).item()
                    pred_word = i2w.get(pred_id, '<UNK>')

                    print(f"   Prediction -> {pred_word}")

            except Exception as e:
                print(f"   Error: {e}")

# ==========================================
# Main Execution
# ==========================================

if __name__ == "__main__":
    data_splits, w2i, i2w = load_and_process_data(options.filename)

    configs = [
        ("1L_Normal", 1, False),
        ("1L_Reverse", 1, True),
        ("2L_Normal", 2, False),
        ("2L_Reverse", 2, True)
    ]

    results = {}
    models = {}

    print("\nStarting Training of 4 Models...")
    for name, layers, rev in configs:
        model = train_engine(name, layers, rev, data_splits, w2i)
        models[name] = model

        train_batches = get_batches(data_splits['train'], options.batch_size, rev)
        val_batches = get_batches(data_splits['val'], options.batch_size, rev)
        test_batches = get_batches(data_splits['test'], options.batch_size, rev)

        crit = nn.CrossEntropyLoss(ignore_index=0)

        train_ppl = evaluate(model, train_batches, crit)
        val_ppl = evaluate(model, val_batches, crit)
        test_ppl = evaluate(model, test_batches, crit)

        results[name] = {'Train': train_ppl, 'Val': val_ppl, 'Test': test_ppl}

        # Req #9: Calc probability for "i love cupcakes"
        prob = get_sentence_probability(model, "i love cupcakes", w2i, reverse=rev)
        results[name]['Cupcakes_Prob'] = prob

    print("\n" + "=" * 60)
    print(f"{'Model':<15} | {'Train PPL':<10} | {'Val PPL':<10} | {'Test PPL':<10} | {'Cupcakes Prob'}")
    print("-" * 75)
    for name, res in results.items():
        print(
            f"{name:<15} | {res['Train']:<10.2f} | {res['Val']:<10.2f} | {res['Test']:<10.2f} | {res['Cupcakes_Prob']:.2e}")
    print("=" * 60)

    print("\nGeneration Demo (Model: 1L_Normal, Prompt: 'i love')")
    best_model = models["1L_Normal"]
    for temp in [0.1, 1.0, 10.0]:
        text = generate_text(best_model, "i love", 7, temp, w2i, i2w, reverse=False)
        print(f"Temp {temp}: {text}")

    run_ui(models, w2i, i2w)

